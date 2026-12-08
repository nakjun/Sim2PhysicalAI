"""Run the native NeDO recurrence with replaceable neural optimizer weights."""

from math import exp
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from run_nedo_fold import as_array, make_fold_problem


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "nedo-compact"


def load_optimizer(checkpoint, device="cuda"):
    from nedo.nn.network import LearnedOptimizer

    state = torch.load(checkpoint, weights_only=True, map_location=device)
    network = LearnedOptimizer(**state["config"]).to(device).eval()
    network.load_state_dict(state["network"])
    return network


class CapturedUpdate:
    """Capture fixed-mesh neural operations while leaving the solver state dynamic."""

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.graph = None

    def __call__(self, inputs):
        from nedo.state import History

        history = inputs["history"]
        values = (inputs["gradient"], history.last_gradient, history.last_update, history.log_scale, inputs["pinned"])
        if self.graph is None:
            self.buffers = [value.clone() for value in values]
            gradient, last_grad, last_update, log_scale, pinned = self.buffers
            fixed = dict(gradient=gradient, history=History(last_grad, last_update, log_scale),
                         pinned=pinned, graph=inputs["graph"])
            stream = torch.cuda.current_stream()
            warmup = torch.cuda.Stream()
            warmup.wait_stream(stream)
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    self.optimizer(**fixed)
            stream.wait_stream(warmup)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.result = self.optimizer(**fixed)
        else:
            for dst, value in zip(self.buffers, values):
                dst.copy_(value)
        self.graph.replay()
        return self.result


class IterativeCloth:
    def __init__(self, rest, faces, targets, masks, *, initial_network=None, commit_frames=None):
        from nedo.state import Control

        rest = torch.as_tensor(rest, dtype=torch.float32)
        faces = torch.as_tensor(faces, dtype=torch.long)
        masks = np.broadcast_to(masks, targets.shape[:2])
        initial_mask = torch.as_tensor(masks[0].copy(), dtype=torch.bool)
        settings = SimpleNamespace(device="cuda", iterations=10, max_scale=0.0015)
        self.solver, *_ = make_fold_problem(settings, surface=(rest, faces, initial_mask), network=initial_network)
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
        gpu_targets = torch.as_tensor(targets, dtype=torch.float32, device="cuda")
        empty = self.solver.model.rest.new_empty((0, 3))
        self.controls = []
        fixed_by_mask = {}
        for frame, mask in enumerate(masks[1:], 1):
            key = mask.tobytes()
            if key not in fixed_by_mask:
                fixed = torch.as_tensor(mask.copy(), dtype=torch.bool, device="cuda")
                fixed_by_mask[key] = fixed, fixed.nonzero().flatten()
            fixed, indices = fixed_by_mask[key]
            self.controls.append((fixed, indices, Control(empty, empty, gpu_targets[frame, indices])))

    @torch.no_grad()
    def run(self, network, iterations, *, dat=True, trace=False, capture=None, capture_update=False, guard_commit=False):
        from nedo.state import History, State

        if iterations < 1:
            raise ValueError("A physical step requires at least one optimizer iteration")
        solver = self.solver
        solver.network = self.initial_network if network is None else network
        solver.network_update = self.native_update
        solver.detect = self.native_detect
        if capture_update:
            model = solver.network
            if model not in self.captured:
                self.captured[model] = CapturedUpdate(solver.inference_network())
            solver.network_update = self.captured[model]
        solver.dat = self.dat if dat else None
        solver.trace_enabled = trace
        solver.observe_projection = False
        solver.trace.clear()
        if guard_commit and not dat:
            raise ValueError("A guarded frame commit requires NeDO DAT")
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
            if guarded_step:
                proposed = state.candidate
                if start_snapshot is None:
                    raise RuntimeError("The initial NeDO contact snapshot was not recorded")
                committed = self.dat.project(start_snapshot, proposed, state.positions).positions
                old = state.history
                correction = (committed - proposed)[None]
                # A frame-level truncation can move farther than one optimizer update.
                # Clear those vertices' stale local history before continuing the recurrence.
                reset = correction.abs().amax(dim=-1, keepdim=True) > exp(solver.max_log_scale)
                state.history = History(old.last_gradient.masked_fill(reset, 0),
                                        (old.last_update + correction).masked_fill(reset, 0), old.log_scale)
                state.candidate = committed
                if trace:
                    a, b, c = (as_array(x) for x in (state.positions, proposed, committed))
                    solver.trace.append((frame, iterations, a, b, b, c))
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
