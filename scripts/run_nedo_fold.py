"""Manipulate one cloth patch with the released NeDO model."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "nedo"
SOURCE = UPSTREAM / "nedo"
DEFAULT_OUTPUT = ROOT / "outputs" / "nedo-fold"
WEIGHTS = UPSTREAM / "checkpoints" / "2026-12-05.pt"
sys.path.insert(0, str(UPSTREAM))
if sys.platform == "win32":
    sys.path.insert(0, str(DEFAULT_OUTPUT / "deps"))

import numpy as np
import torch
import warp as wp


def configure_cpu():
    # Bypass package initializers that import the CUDA/Triton paths.
    for relative in ("", "collision", "nn", "solver"):
        name = "nedo" + (f".{relative}" if relative else "")
        package = ModuleType(name)
        package.__path__ = [str(SOURCE / relative)]
        sys.modules[name] = package

    from nedo import collision, warp_utils
    from nedo.collision.dat import DAT

    collision.DAT = DAT
    collision.Detector = CpuContactDetector
    collision.SurfaceDetector = None
    collision.BodyContactQuery = None
    fused_module = ModuleType("nedo.nn.fused")
    fused_module.FusedOptimizer = UnfusedOptimizer
    sys.modules[fused_module.__name__] = fused_module
    warp_utils.KernelLauncher = CpuLauncher
    # DAT imported the original launcher before the adapter was installed.
    sys.modules[DAT.__module__].KernelLauncher = CpuLauncher


class CpuLauncher:
    def __init__(self, *, max_blocks=0):
        self.max_blocks = max_blocks

    def launch(self, kernel, count, inputs, *, device=None):
        if count:
            from nedo import warp_utils
            wp.launch(kernel, count, inputs=[warp_utils._to_warp_arg(arg) for arg in inputs], device="cpu")


class CpuContactDetector:
    """Conservative IPC AABB candidates for the upstream NeDO contact and DAT kernels."""

    def __init__(self, model, config):
        import ipctk as ipc
        self.ipc = ipc
        self.mesh = ipc.CollisionMesh(as_double(model.rest), model.edges.int().numpy(), model.faces.int().numpy())
        self.broad_phase = ipc.SweepAndPrune()

    def detect(self, positions, radius, *, capture=False):
        from nedo.state import ContactPairs
        pairs = self.ipc.Candidates()
        pairs.build(self.mesh, as_double(positions), radius / 2, self.broad_phase)
        vt = [(pair.vertex_id, pair.face_id) for pair in pairs.fv_candidates]
        ee = [(pair.edge0_id, pair.edge1_id) for pair in pairs.ee_candidates]
        # IPC excludes primitive pairs with shared vertices, corresponding to filter_rings=1.
        tensors = [torch.tensor(ids, dtype=torch.int32).reshape(-1, 2).T.contiguous() for ids in (vt, ee)]
        return ContactPairs(*tensors[0].unbind(), *tensors[1].unbind())


class UnfusedOptimizer:
    @staticmethod
    def supports(network):
        return False


def as_double(points):
    return np.asarray(points, dtype=np.float64)


def as_array(tensor):
    return tensor.detach().cpu().numpy().copy()


class FoldTrace:
    def __init__(self, model, network, config, max_scale, *, body_faces=None, prescribe_pins=False):
        if body_faces is None:
            body_faces = torch.empty((0, 3), dtype=torch.long, device=model.rest.device)
        super().__init__(model, network, body_faces, config=config, prescribe_pins=prescribe_pins)
        if model.rest.device.type == "cpu":
            # The upstream contact kernel derives its launch cap from CUDA SM count.
            self.energy.contact_launch_size = 16384
        self.trace = []
        self.frame_index = 0
        self.iteration_index = -1
        self.max_log_scale = math.log(max_scale)
        self.raw_trial = None
        self.limited_steps = 0
        self.proposal_projector = None
        self.trace_enabled = True
        self.observe_projection = False
        self.last_projection = None
        self.start_from_committed = False
        self.inertial_blend = 0.

    def initial_candidate(self, positions, inertial, control):
        return self.constrain(positions.lerp(inertial, self.inertial_blend), control)

    def prepare(self, state, control):
        if not self.start_from_committed:
            return super().prepare(state, control)
        if self.dat is not None:
            raise ValueError("Committed initialization expects DAT to be disabled")
        if self.prescribe_pins and self.has_pins:
            state.positions = self.constrain(state.positions, control)
        if self.body_query is not None:
            state.body_contact = self.body_query.query(state.positions, control.body_next, control.body_current)
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        state.inertial, _ = self.predict(state, control)
        state.candidate = self.initial_candidate(state.positions, state.inertial, control).detach()
        state.collision_snapshot = self.detect(state.positions)
        state.iteration = 0
        if state.history is None:
            state.history = self.network.initial_history(state.positions[None])

    def iterate(self, state, control, *, compute_energy=False):
        from nedo.state import History
        inputs = self.network_inputs(state, state.candidate)
        update, history = self.network_update(inputs)
        if self.trace_enabled:
            self.raw_trial = self.constrain(state.candidate + update[0], control)
        scale = history.log_scale.clamp_max(self.max_log_scale)
        if self.trace_enabled:
            self.limited_steps += int(torch.any(scale != history.log_scale))
        limited_update = update * (scale - history.log_scale).exp()
        adjusted = History(history.last_gradient, limited_update, scale)
        result = self.evaluate_update(state, control, limited_update, adjusted, compute_energy=compute_energy)
        self.raw_trial = None
        return result

    def _truncate(self, state, proposed):
        current = state.positions if state.candidate is None else state.candidate
        snapshot = state.collision_snapshot
        if self.proposal_projector is None:
            accepted = super()._truncate(state, proposed)
        else:
            teacher_truncate = super()._truncate
            accepted, route = self.proposal_projector(current, proposed, lambda: teacher_truncate(state, proposed))
            if route != "teacher":
                state.collision_snapshot = self.detect(accepted)
        if self.observe_projection:
            self.last_projection = (current, proposed, accepted, snapshot is not state.collision_snapshot)
        if self.trace_enabled:
            raw = proposed if self.raw_trial is None else self.raw_trial
            self.trace.append((self.frame_index, self.iteration_index, as_array(current),
                               as_array(raw), as_array(proposed), as_array(accepted)))
        return accepted


def sheet(resolution, side):
    axis = torch.linspace(-side / 2, side / 2, resolution)
    axis[resolution // 2] = 0
    x, z = torch.meshgrid(axis, axis, indexing="ij")
    rest = torch.stack((x.flatten(), torch.zeros(x.numel()), z.flatten()), dim=-1)
    ids = torch.arange(len(rest)).reshape(resolution, resolution)
    a, b = ids[:-1, :-1].flatten(), ids[1:, :-1].flatten()
    c, d = ids[:-1, 1:].flatten(), ids[1:, 1:].flatten()
    faces = torch.stack((torch.stack((a, c, d), 1), torch.stack((a, d, b), 1)), 1).reshape(-1, 3)
    grip = torch.zeros(len(rest), dtype=torch.bool)
    grip[ids[-1]] = True
    return rest, faces, grip


def gripper_targets(rest, grip, pinned, time, duration, final_gap):
    u = min(time / duration, 1.0)
    blend = u**3 * (10 + u * (-15 + 6 * u))
    radius = float(rest[grip][0, 0])
    angle = (math.pi - math.asin(final_gap / radius)) * blend
    targets = rest[pinned].clone()
    targets[grip[pinned], 0] = radius * math.cos(angle)
    targets[grip[pinned], 1] = radius * math.sin(angle)
    return targets, angle


def make_fold_problem(args, grip_vertex=None, *, surface=None, network=None):
    if args.device == "cpu" and "nedo" not in sys.modules:
        configure_cpu()
    elif args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the Windows NVIDIA driver and WSL GPU access.")

    from nedo.config import Material, PhysicsConfig, SolverConfig
    from nedo.model import ModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver

    class FoldSolver(FoldTrace, Solver):
        pass

    device = torch.device(args.device)
    torch.set_num_threads(1)
    wp.init()
    if network is None:
        weights = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        network = LearnedOptimizer(**weights["config"]["network"])
        network.load_state_dict(weights["network"])
    network = network.to(device).eval()
    if surface is None:
        rest, faces, grip = sheet(args.resolution, side=0.6)
        if grip_vertex is not None:
            grip.zero_()
            grip[grip_vertex] = True
        pinned = (rest[:, 0] <= 0) | grip
    else:
        rest, faces, pinned = surface
        grip = pinned.clone()
    model_rest, model_faces, model_pins = rest.to(device), faces.to(device), pinned.to(device)
    config = SolverConfig(iterations=args.iterations, dat=getattr(args, "dat", True), cuda_graph=False, filter_rings=1,
                          initialization="inertial", query_radius=0.025, reuse_contacts=False)
    physics = PhysicsConfig(cloth_contact_radius=0.003, damping_rate=4.0)
    material = Material(tri_ke=20, tri_ka=40, edge_ke=0.002, friction=0.45)
    model = ModelBuilder(model_rest, model_faces, pinned=model_pins).build(material, physics, filter_rings=1)
    solver = FoldSolver(model, network, config, args.max_scale)
    return solver, rest, faces, grip, pinned, physics


@torch.no_grad()
def run(args, output, grip_vertex=None, case_number=None, projector_factory=None, target_fn=gripper_targets):
    solver, rest, faces, grip, pinned, physics = make_fold_problem(args, grip_vertex)
    from nedo.state import Control, State

    base = rest[:, 0] <= 0
    model_rest, device = solver.model.rest, solver.model.rest.device
    model = solver.model
    print(f"{output.name}: grip vertices {grip.nonzero().flatten().tolist()}", flush=True)
    if projector_factory is not None:
        solver.proposal_projector = projector_factory(model)
    state = State(model_rest.clone(), torch.zeros_like(model_rest))
    empty_body = torch.empty((0, 3), device=device)
    positions = [as_array(state.positions)]
    velocities = [as_array(state.velocity)]
    commands = [rest[pinned].numpy().copy()]
    angles = [0.0]
    timings = []
    steps = round((args.duration + args.hold) / physics.dt)
    for frame in range(1, steps + 1):
        target, angle = target_fn(rest, grip, pinned, frame * physics.dt, args.duration, 0.002)
        control = Control(empty_body, empty_body, pin_targets=target.to(device))
        t0 = perf_counter()
        solver.frame_index, solver.iteration_index = frame, -1
        solver.prepare(state, control)
        for iteration in range(args.iterations):
            solver.iteration_index = iteration
            result = solver.iterate(state, control, compute_energy=False)
            solver.accept(state, result)
        solver.finish(state)
        timings.append(1000 * (perf_counter() - t0))
        if not state.positions.isfinite().all():
            raise RuntimeError(f"Cloth diverged at step {frame}")
        positions.append(as_array(state.positions))
        velocities.append(as_array(state.velocity))
        commands.append(target.numpy().copy())
        angles.append(angle)
        if frame == 1 or frame % 60 == 0 or frame == steps:
            flap_height = float(positions[-1][(~base).numpy(), 1].max()) * 1000
            print(f"step {frame}/{steps}, angle {math.degrees(angle):.1f} deg, max flap height {flap_height:.1f} mm", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "fold_trajectory.npz", positions=positions, velocities=velocities,
                        faces=faces.numpy(), edges=as_array(model.edges), rest=rest.numpy(),
                        pinned=pinned.numpy(), base=base.numpy(), grip=grip.numpy(), pin_targets=commands,
                        angle_rad=angles, time_s=np.arange(steps + 1) * physics.dt)
    frame, iteration, current, raw, proposed, accepted = zip(*solver.trace)
    np.savez_compressed(output / "fold_dat_trace.npz", frame=np.asarray(frame, dtype=np.int32),
                        iteration=np.asarray(iteration, dtype=np.int16), current=np.stack(current),
                        raw_proposal=np.stack(raw), proposed=np.stack(proposed), accepted=np.stack(accepted))
    final = positions[-1]
    free_flap = (~base & ~grip).numpy()
    fixed_xz = rest[base][:, [0, 2]].numpy()
    free_xz = final[free_flap][:, [0, 2]]
    projected_over_base = ((free_xz >= fixed_xz.min(axis=0) - 1e-6)
                           & (free_xz <= fixed_xz.max(axis=0) + 1e-6)).all(axis=1)
    mirror_xz = rest.numpy()[free_flap][:, [0, 2]] * [-1, 1]
    mirror_rms_mm = 1000 * np.sqrt(np.square(free_xz - mirror_xz).sum(axis=1).mean())
    late_data = np.asarray(positions)[-max(1, round(args.hold / physics.dt)):]
    summary = {
        "upstream_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip(),
        "checkpoint_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "backend": ("NeDO FP32 PyTorch + upstream Warp CPU energy/DAT + IPC broad phase" if args.device == "cpu"
                    else "NeDO CUDA solver (Triton detector and network, Warp energy and DAT), CUDA Graph disabled"),
        "warp_version": wp.__version__, "torch_version": str(torch.__version__),
        "resolution": args.resolution, "vertices": len(rest), "triangles": len(faces),
        "solver_iterations": args.iterations, "physical_steps": steps, "dt_s": physics.dt,
        "duration_s": steps * physics.dt, "fold_command_s": args.duration, "hold_s": args.hold,
        "side_m": 0.6, "contact_activation_m": physics.cloth_contact_radius, "final_grip_target_gap_m": 0.002,
        "max_neural_axis_scale_m": args.max_scale, "scale_limited_iterations": solver.limited_steps,
        "pin_setup": ("fixed lower half plus moving outer edge; no external collider" if grip_vertex is None
                      else f"fixed lower half plus {int(grip.sum())} moving grip vertices; no external collider"),
        "contact_projection": "NeDO DAT" if projector_factory is None else "student with independent CCD and DAT fallback",
        "grip_vertex_ids": grip.nonzero().flatten().tolist(),
        "grip_initial_xyz_m": rest[grip].tolist(),
        "random_grip_seed": args.seed if case_number is not None else None,
        "case_number": case_number,
        "dat_trials": len(frame),
        "final_gripper_angle_deg": math.degrees(angles[-1]),
        "final_free_flap_fraction_over_base": float(projected_over_base.mean()),
        "final_free_flap_mirror_xz_rms_mm": float(mirror_rms_mm),
        "final_free_flap_median_height_mm": float(1000 * np.median(final[free_flap, 1])),
        "final_max_pin_error_mm": float(1000 * np.linalg.norm(final[pinned.numpy()] - commands[-1], axis=1).max()),
        "hold_free_flap_rms_motion_mm": float(1000 * np.sqrt(np.square(late_data[-1, free_flap] -
                                                                        late_data[0, free_flap]).sum(1).mean())),
        "instrumented_loop_p95_ms_excluding_first_step": float(np.percentile(timings[1:] or timings, 95)),
    }
    (output / "fold_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resolution", type=int, default=13)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--duration", type=float, default=0.9)
    parser.add_argument("--hold", type=float, default=0.25)
    parser.add_argument("--max-scale", type=float, default=0.0015)
    grip_options = parser.add_mutually_exclusive_group()
    grip_options.add_argument("--grip-vertex", type=int, help="Drive only this vertex of the moving half")
    grip_options.add_argument("--random-single-grips", type=int, help="Run this many random one-point folds")
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    if args.output is None:
        args.output = DEFAULT_OUTPUT if args.device == "cpu" else ROOT / "outputs" / "nedo-fold-gpu"
    if (args.resolution < 5 or args.resolution % 2 == 0 or args.iterations < 1
            or args.duration <= 0 or args.hold < 0 or args.max_scale <= 0):
        parser.error("Use an odd resolution >= 5, positive iterations and duration, and a nonnegative hold")
    moving_vertices = np.arange((args.resolution // 2 + 1) * args.resolution, args.resolution**2)
    if args.grip_vertex is not None and args.grip_vertex not in moving_vertices:
        parser.error("--grip-vertex must belong to the moving half, away from the shared fold line")
    if args.random_single_grips is None:
        run(args, args.output, grip_vertex=args.grip_vertex)
        return
    if not 1 <= args.random_single_grips <= len(moving_vertices) or args.seed < 0:
        parser.error("Choose a positive number of grips within the moving-half vertex count, and a nonnegative seed")
    chosen = np.random.default_rng(args.seed).choice(moving_vertices, args.random_single_grips, replace=False)
    args.output.mkdir(parents=True, exist_ok=True)
    for number, vertex in enumerate(chosen, 1):
        run(args, args.output / f"fold_{number:02d}", grip_vertex=int(vertex), case_number=number)


if __name__ == "__main__":
    main()
