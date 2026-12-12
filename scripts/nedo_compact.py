"""Run the native NeDO recurrence with replaceable neural optimizer weights."""

from dataclasses import replace
from math import exp, log
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from run_nedo_fold import as_array, make_fold_problem


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "nedo-compact"
GRASP_TOLERANCE_M = 0.00002
PROJECTION_ROUNDOFF_M = 8 * np.finfo(np.float32).eps
LEARNED_REFINEMENTS = 5


def load_optimizer(checkpoint, device="cuda"):
    from nedo.nn.network import LearnedOptimizer

    # Read runtime metadata before creating CUDA tensors or cuBLAS handles.
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state.get("deterministic_energy", False):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
    if state.get("contact_features"):
        from line_robot_optimizer import JointContactOptimizer, RobotContactOptimizer

        optimizer = JointContactOptimizer if state["contact_features"] in (
            "joint", "joint-gated", "joint-local") else RobotContactOptimizer
        network = optimizer(**state["config"])
        network.gated_contact = state["contact_features"] in ("joint-gated", "joint-local")
        network.local_contact = state["contact_features"] == "joint-local"
    else:
        network = LearnedOptimizer(**state["config"])
    network = network.to(device).eval()
    network.load_state_dict(state["network"])
    minimum = float(state.get("minimum_step_m", 0.0))
    if not 0 <= minimum <= .0015:
        raise ValueError("The step floor must be within the compact solver's 1.5 mm budget")
    network.initialization = state.get("initialization", "inertial")
    if network.initialization not in ("inertial", "adaptive", "gravity"):
        raise ValueError("Unsupported LiNE candidate initialization")
    network.minimum_step_m = minimum
    network.physical_iterations = state.get("physical_iterations")
    network.inertial_blend = float(state.get("inertial_blend", 0.))
    network.gravity_seed = bool(state.get("gravity_seed", False))
    network.deterministic_energy = bool(state.get("deterministic_energy", False))
    if not 0. <= network.inertial_blend <= 1.:
        raise ValueError("The inertial blend must be within [0, 1]")
    network.robot_contact_response = state.get("robot_contact_response", "committed")
    if network.robot_contact_response not in ("committed", "candidate", "candidate-midpoint"):
        raise ValueError("Unknown learned optimizer robot contact response")
    return network


def lift_step_scale(update, history, minimum_log_scale):
    from nedo.state import History

    scale = history.log_scale.clamp_min(minimum_log_scale)
    update = update * (scale - history.log_scale).exp()
    return update, History(history.last_gradient, update, scale)


class CapturedUpdate:
    """Capture fixed-mesh neural operations while leaving the solver state dynamic."""

    def __init__(self, optimizer, minimum_log_scale=None):
        self.optimizer = optimizer
        self.minimum_log_scale = minimum_log_scale
        self.graph = None

    def evaluate(self, inputs):
        update, history = self.optimizer(**inputs)
        if self.minimum_log_scale is not None:
            return lift_step_scale(update, history, self.minimum_log_scale)
        return update, history

    def __call__(self, inputs):
        from nedo.state import History

        history = inputs["history"]
        values = (inputs["gradient"], history.last_gradient, history.last_update, history.log_scale, inputs["pinned"])
        if "robot_features" in inputs:
            values += (inputs["robot_features"],)
        if self.graph is None:
            self.buffers = [value.clone() for value in values]
            gradient, last_grad, last_update, log_scale, pinned = self.buffers[:5]
            fixed = dict(gradient=gradient, history=History(last_grad, last_update, log_scale),
                         pinned=pinned, graph=inputs["graph"])
            if len(self.buffers) == 6:
                fixed["robot_features"] = self.buffers[5]
            stream = torch.cuda.current_stream()
            warmup = torch.cuda.Stream()
            warmup.wait_stream(stream)
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    self.evaluate(fixed)
            stream.wait_stream(warmup)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.result = self.evaluate(fixed)
        else:
            for dst, value in zip(self.buffers, values):
                dst.copy_(value)
        self.graph.replay()
        return self.result


class IterativeCloth:
    def __init__(self, rest, faces, targets, masks, *, initial_network=None, commit_frames=None, active_grasps=None,
                 settle_frames=None, enable_dat=True, body_motion=None, body_surface_contacts=False,
                 material_overrides=None, physics_overrides=None):
        from nedo.state import Control

        rest = torch.as_tensor(rest, dtype=torch.float32)
        faces = torch.as_tensor(faces, dtype=torch.long)
        masks = np.broadcast_to(masks, targets.shape[:2])
        initial_mask = torch.as_tensor(masks[0].copy(), dtype=torch.bool)
        body_positions, body_faces = (None, None) if body_motion is None else body_motion
        if body_motion is not None and (body_positions.ndim != 3 or body_positions.shape[0] != len(targets)
                                        or body_positions.shape[-1] != 3 or body_positions.shape[1] == 0
                                        or body_faces.ndim != 2 or body_faces.shape[1] != 3 or not body_faces.size
                                        or body_faces.min() < 0 or body_faces.max() >= body_positions.shape[1]
                                        or not np.isfinite(body_positions).all()):
            raise ValueError("Collider vertices and faces must match the cloth control timeline")
        settings = SimpleNamespace(device="cuda", iterations=10, max_scale=0.0015, dat=enable_dat)
        self.solver, *_ = make_fold_problem(settings, surface=(rest, faces, initial_mask), network=initial_network,
                                            body_faces=body_faces, body_surface_contacts=body_surface_contacts,
                                            material_overrides=material_overrides, physics_overrides=physics_overrides)
        self.initial_network = self.solver.network
        self.native_update = self.solver.network_update
        self.native_detect = self.solver.detect
        self.captured = {}
        self.dat = self.solver.dat
        self.rest, self.faces, self.masks = rest.numpy(), faces.numpy(), masks
        self.edges = as_array(self.solver.model.edges)
        self.targets = np.asarray(targets)
        self.commit_frames = (np.ones(len(targets), dtype=bool) if commit_frames is None
                              else np.asarray(commit_frames, dtype=bool))
        if self.commit_frames.shape != (len(targets),):
            raise ValueError("Commit frame mask must match the trajectory")
        self.settle_frames = (np.zeros(len(targets), dtype=bool) if settle_frames is None
                              else np.asarray(settle_frames, dtype=bool))
        if self.settle_frames.shape != self.commit_frames.shape:
            raise ValueError("Settle frame mask must match the trajectory")
        gpu_targets = torch.as_tensor(targets, dtype=torch.float32, device="cuda")
        gpu_body = (gpu_targets.new_empty((len(targets), 0, 3)) if body_positions is None
                    else torch.as_tensor(body_positions, dtype=torch.float32, device="cuda"))
        self.controls = []
        self.grasps = {}
        self.frame_contacts = None
        self.recovery_radius = None
        fixed_by_mask = {}
        for frame, mask in enumerate(masks[1:], 1):
            key = mask.tobytes()
            if key not in fixed_by_mask:
                fixed = torch.as_tensor(mask.copy(), dtype=torch.bool, device="cuda")
                fixed_by_mask[key] = fixed, fixed.nonzero().flatten()
            fixed, indices = fixed_by_mask[key]
            self.controls.append((fixed, indices, Control(gpu_body[frame - 1], gpu_body[frame],
                                                          gpu_targets[frame, indices])))
        if active_grasps is not None:
            grasps = np.asarray(active_grasps, dtype=bool)
            if grasps.shape != masks.shape or np.any(grasps & ~masks):
                raise ValueError("Active grasps must be a subset of the boundary conditions")
            for frame in np.flatnonzero(grasps[1:].any(axis=1)) + 1:
                ids = torch.as_tensor(np.flatnonzero(grasps[frame]), device="cuda")
                self.grasps[frame] = ids, gpu_targets[frame, ids]

    def screen_commit(self, start, proposed, snapshot, adaptive):
        """Keep clear moves verbatim and use a CCD-checked prefix if native DAT is insufficient."""
        from nedo_contact_student import ipc

        contacts = self.frame_contacts
        projected = None
        if adaptive:
            projection = self.dat.project(snapshot, proposed, start)
            change = (projection.positions - proposed).abs().amax()
            needs_review = (projection.needs_refresh[0] != 0) | (change > PROJECTION_ROUNDOFF_M)
            if not bool(needs_review):
                self.recovery["native_clear_frames"] += 1
                return proposed, None
            projected = projection.positions
        self.recovery["screened_frames"] += 1
        a, b = (np.asfortranarray(as_array(x), dtype=np.float64) for x in (start, proposed))
        if contacts.is_safe(a, b):
            return proposed, None
        if projected is None:
            projected = self.dat.project(snapshot, proposed, start).positions
        if contacts.is_safe(a, as_array(projected)):
            return projected, "dat"
        fraction = ipc.compute_collision_free_stepsize(contacts.mesh, a, b, 0.0, contacts.broad_phase, contacts.ccd)
        # Leave slack for the float32 positions actually committed by the solver.
        for _ in range(3):
            fraction *= .5
            if not fraction > 0:
                break
            prefix = torch.lerp(start, proposed, fraction)
            if contacts.is_safe(a, as_array(prefix)):
                return prefix, "prefix"
        return start, "held"

    def transport_contact(self, start, current, pinned, ids, targets, max_move):
        """Carry nearby free cloth with the blocked attachment, subject to both swept checks."""
        a, x, pins, target = (as_array(value) for value in (start, current, ids, targets))
        delta = target - x[pins]
        length = np.linalg.norm(delta, axis=-1)
        missed = length > GRASP_TOLERANCE_M
        pins, delta, length = pins[missed], delta[missed], length[missed]
        delta *= np.minimum(1, max_move / length)[:, None]
        distances = np.linalg.norm(x[:, None, :] - x[None, pins, :], axis=-1)
        contacts = self.frame_contacts
        for radius in self.recovery_radius:
            w = np.clip(2 - 2 * distances / radius, 0, 1)
            w = w * w * (3 - 2 * w)
            move = (w @ delta) / np.maximum(1, w.sum(axis=1, keepdims=True))
            proposal = x.copy()
            proposal[~pinned] += move[~pinned]
            proposal[pins] += delta
            if contacts.is_safe(x, proposal) and contacts.is_safe(a, proposal):
                return torch.as_tensor(proposal, device=current.device)
        return None

    @torch.no_grad()
    def run(self, network, iterations, *, dat=True, trace=False, capture=None, capture_update=False,
            guard_commit=False, screened_commit=False, grip_retries=0, local_recovery=False, adaptive_screen=False):
        from nedo.state import History, State

        if iterations < 1:
            raise ValueError("A physical step requires at least one optimizer iteration")
        solver = self.solver
        solver.network = self.initial_network if network is None else network
        solver.network_update = self.native_update
        solver.detect = self.native_detect
        minimum = getattr(solver.network, "minimum_step_m", 0.0)
        minimum_log_scale = log(minimum) if minimum else None
        if capture_update:
            model = solver.network
            key = (model, minimum_log_scale)
            if key not in self.captured:
                self.captured[key] = CapturedUpdate(solver.inference_network(), minimum_log_scale)
            solver.network_update = self.captured[key]
            if solver.start_from_committed and solver.network_update.graph is None:
                initial = solver.model.rest[None]
                example = {"gradient": torch.zeros_like(initial), "history": model.initial_history(initial),
                           "pinned": solver.model.pinned, "graph": solver.graph}
                if hasattr(model, "contact_encoder"):
                    example["robot_features"] = initial.new_zeros((initial.shape[1], model.contact_encoder.in_features))
                solver.network_update(example)
        elif minimum_log_scale is not None:
            def update_with_floor(inputs):
                return lift_step_scale(*self.native_update(inputs), minimum_log_scale)

            solver.network_update = update_with_floor
        solver.dat = self.dat if dat else None
        solver.trace_enabled = trace
        solver.observe_projection = False
        solver.trace.clear()
        if guard_commit and not dat:
            raise ValueError("A guarded frame commit requires NeDO DAT")
        if screened_commit and not guard_commit:
            raise ValueError("Screened commits require a commit schedule")
        if adaptive_screen and not screened_commit:
            raise ValueError("Adaptive screening requires screened commits")
        if grip_retries < 0:
            raise ValueError("Grasp retries must be nonnegative")
        if (grip_retries or local_recovery) and not dat:
            raise ValueError("Attachment recovery requires NeDO DAT")
        local_active = local_recovery and (bool(self.grasps) or self.settle_frames.any())
        if ((screened_commit and self.commit_frames.any()) or local_active) and self.frame_contacts is None:
            from nedo_contact_student import ClothContacts, ipc

            self.frame_contacts = ClothContacts(self.rest, self.edges, self.faces, self.masks[0])
            self.frame_contacts.broad_phase = ipc.LBVH()
        if local_active and self.recovery_radius is None:
            edge_scale = np.median(np.linalg.norm(self.rest[self.edges[:, 0]] - self.rest[self.edges[:, 1]], axis=1))
            self.recovery_radius = edge_scale * np.array([1.5, 2.5, 4.0])
        self.recovery = {"screened_frames": 0, "native_clear_frames": 0,
                         "dat_frames": [], "prefix_frames": [], "held_frames": [],
                         "grasp_retry_iterations": 0, "grasp_retry_frames": [], "transport_frames": [],
                         "transport_misses": []}

        def accept_recovery(state, committed, trace_start, frame, iteration):
            proposed, old = state.candidate, state.history
            correction = (committed - proposed)[None]
            reset = correction.abs().amax(dim=-1, keepdim=True) > exp(solver.max_log_scale)
            state.history = History(old.last_gradient.masked_fill(reset, 0),
                                    (old.last_update + correction).masked_fill(reset, 0), old.log_scale)
            state.candidate = committed
            if trace:
                a, b, c = (as_array(x) for x in (trace_start, proposed, committed))
                solver.trace.append((frame, iteration, a, b, b, c))
        start_snapshot = None
        guarded_step = False

        def detect_with_start(reference):
            nonlocal start_snapshot
            snapshot = self.native_detect(reference)
            if guarded_step and start_snapshot is None:
                start_snapshot = snapshot
            return snapshot

        if guard_commit and self.commit_frames.any():
            solver.detect = detect_with_start
        rest = solver.model.rest
        state = State(rest.clone(), torch.zeros_like(rest))
        previous_layout = None
        poses = [as_array(rest)] if trace else []
        timings = []
        torch.cuda.synchronize()
        for frame, (fixed, indices, control) in enumerate(self.controls, 1):
            begin = perf_counter()
            if previous_layout is not fixed:
                solver.model.pinned.copy_(fixed)
                solver.pin_indices = indices
                solver.has_pins = bool(indices.numel())
                previous_layout = fixed
            solver.frame_index, solver.iteration_index = frame, -1
            start_snapshot = None
            guarded_step = guard_commit and self.commit_frames[frame]
            solver.prepare(state, control)
            if trace and not dat:
                start = as_array(state.positions)
                first = as_array(state.candidate)
                solver.trace.append((frame, -1, start, first, first, first))
            for k in range(iterations):
                solver.iteration_index = k
                if capture is not None and capture.collects(frame, k):
                    result = capture.iteration(solver, state, control, fixed)
                else:
                    result = solver.iterate(state, control, compute_energy=False)
                solver.accept(state, result)
            used = iterations
            grasp = self.grasps.get(frame) if grip_retries or local_active else None
            if grip_retries and grasp is not None:
                grip_ids, target = grasp
                for k in range(iterations, iterations + grip_retries):
                    error = state.candidate[grip_ids] - target
                    if not bool((error.square().sum(dim=-1) > GRASP_TOLERANCE_M ** 2).any()):
                        break
                    solver.iteration_index = k
                    solver.accept(state, solver.iterate(state, control, compute_energy=False))
                    used += 1
                if used > iterations:
                    self.recovery["grasp_retry_frames"].append(frame)
                    self.recovery["grasp_retry_iterations"] += used - iterations
            if guarded_step:
                proposed = state.candidate
                if start_snapshot is None:
                    raise RuntimeError("The initial NeDO contact snapshot was not recorded")
                if screened_commit:
                    committed, route = self.screen_commit(state.positions, proposed, start_snapshot, adaptive_screen)
                else:
                    committed = self.dat.project(start_snapshot, proposed, state.positions).positions
                    route = "dat"
                if route is not None:
                    self.recovery[f"{route}_frames"].append(frame)
                    accept_recovery(state, committed, state.positions, frame, used)
                    used += 1
            if local_active and (grasp is not None or self.settle_frames[frame]):
                ids, target = grasp if grasp is not None else (indices, control.pin_targets)
                error = state.candidate[ids] - target
                if bool((error.square().sum(dim=-1) > GRASP_TOLERANCE_M ** 2).any()):
                    max_move = exp(solver.max_log_scale) * (2 if grasp is not None else 1)
                    corrected = self.transport_contact(state.positions, state.candidate, self.masks[frame],
                                                       ids, target, max_move)
                    if corrected is None:
                        self.recovery["transport_misses"].append(frame)
                    else:
                        self.recovery["transport_frames"].append(frame)
                        accept_recovery(state, corrected, state.candidate, frame, used)
            solver.finish(state)
            if capture is None and not trace:
                torch.cuda.synchronize()
                timings.append((perf_counter() - begin) * 1000)
            if trace:
                poses.append(as_array(state.positions))
        if not bool(state.positions.isfinite().all()):
            raise RuntimeError("NeDO-compatible rollout produced a nonfinite state")
        if not trace:
            return np.asarray(timings), None
        trace_data = list(solver.trace)
        solver.trace.clear()
        return np.asarray(timings), (np.asarray(poses), trace_data)


class FiveUpdateCloth(IterativeCloth):
    """Use five shared learned updates on each committed state."""

    def __init__(self, rest, faces, targets, masks, network, *, body_motion=None, body_surface_contacts=False, body_parts=None,
                 material_overrides=None, physics_overrides=None):
        if getattr(network, "physical_iterations", None) != LEARNED_REFINEMENTS:
            raise ValueError("The student must have a five-update checkpoint")
        super().__init__(rest, faces, targets, masks, initial_network=network, enable_dat=False,
                         body_motion=body_motion, body_surface_contacts=body_surface_contacts,
                         material_overrides=material_overrides, physics_overrides=physics_overrides)
        self.solver.start_from_committed = True
        self.solver.config = replace(self.solver.config, initialization=getattr(network, "initialization", "inertial"))
        if getattr(network, "deterministic_energy", False):
            from line_deterministic_energy import DeterministicClothEnergy

            self.solver.energy = DeterministicClothEnergy(self.solver.model, self.solver.config)
        self.solver.inertial_blend = network.inertial_blend
        self.solver.robot_contact_response = getattr(network, "robot_contact_response", "committed")
        if hasattr(network, "contact_encoder"):
            from line_robot_optimizer import classify_components

            classify_components(self.solver, body_parts)

    def run(self, network=None, iterations=LEARNED_REFINEMENTS, *, dat=False, trace=False, capture_update=False):
        if (network is not None and network is not self.initial_network) or iterations != LEARNED_REFINEMENTS or dat:
            raise ValueError("Five-update inference uses only the supplied weights and has no DAT")
        return super().run(self.initial_network, LEARNED_REFINEMENTS, dat=False, trace=trace,
                           capture_update=capture_update)
