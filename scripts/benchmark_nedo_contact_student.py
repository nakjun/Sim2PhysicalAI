"""Measure learned forwards and contact projection on fixed held-out NeDO states."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from build_nedo_contact_dataset import read_json, write_json
from nedo_contact_student import ClothContacts, load_student
from run_nedo_fold import WEIGHTS, as_array
from run_nedo_student_fold import projector_for
from train_nedo_contact_student import OUTPUT


def quantiles(values):
    return {"p50_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95)), "samples": len(values)}


def measurement(call, *, cuda_events=False):
    torch.cuda.synchronize()
    if cuda_events:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        call()
        b.record()
        b.synchronize()
        return a.elapsed_time(b)
    start = perf_counter()
    call()
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000


def compare(a, b, repeats, *, cuda_events=False):
    call = (a, b)
    for _ in range(16):
        a()
        b()
    values = [[], []]
    for i in range(repeats):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            values[j].append(measurement(call[j], cuda_events=cuda_events))
    return values


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT / "swept-features" / "contact_student.pt")
    parser.add_argument("--trajectory", type=Path, default=OUTPUT / "hard-tests" / "ground-truth" / "delayed_twist")
    parser.add_argument("--output", type=Path, default=OUTPUT / "speed_benchmark.json")
    args = parser.parse_args()
    from nedo.config import Material, PhysicsConfig, SolverConfig
    from nedo.model import ModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, State

    torch.set_num_threads(1)
    device = torch.device("cuda")
    archive = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    teacher = LearnedOptimizer(**archive["config"]["network"]).to(device).eval()
    teacher.load_state_dict(archive["network"])
    students = load_student(args.checkpoint, device)
    with np.load(args.trajectory / "fold_trajectory.npz") as data:
        rest, faces, pinned = (torch.from_numpy(data[key]).to(device) for key in ("rest", "faces", "pinned"))
        positions, velocities, pins = (data[key] for key in ("positions", "velocities", "pin_targets"))
    config = SolverConfig(iterations=10, dat=True, cuda_graph=False, filter_rings=1, initialization="inertial",
                          query_radius=0.025, reuse_contacts=False)
    material = Material(tri_ke=20, tri_ka=40, edge_ke=0.002, friction=0.45)
    physics = PhysicsConfig(cloth_contact_radius=0.003, damping_rate=4.0)
    model = ModelBuilder(rest, faces, pinned=pinned).build(material, physics, filter_rings=1)
    solver = Solver(model, teacher, faces.new_empty((0, 3)), config=config)
    with np.load(args.trajectory / "fold_dat_trace.npz") as data:
        current, proposed, frames = (data[key] for key in ("current", "proposed", "frame"))
    audit = read_json(args.trajectory / "fold_ccd_summary.json")
    unsafe = np.asarray(audit["unsafe_scale_limited_proposal_traces"], dtype=int)
    if not len(unsafe):
        raise ValueError("A trajectory with independently verified unsafe proposals is required")
    # A fixed group of safe controls from the same region as the unsafe proposals.
    safe = np.setdiff1d(np.flatnonzero((frames >= frames[unsafe].min()) & (frames <= frames[unsafe].max())), unsafe)
    safe = safe[np.linspace(0, len(safe) - 1, min(12, len(safe)), dtype=int)]
    contacts = ClothContacts(as_array(model.rest), as_array(model.edges), as_array(model.faces), as_array(pinned))

    representative = int(unsafe[0])
    frame = int(frames[representative])
    empty = rest.new_empty((0, 3))
    state = State(torch.tensor(positions[frame - 1], device=device), torch.tensor(velocities[frame - 1], device=device))
    solver.prepare(state, Control(empty, empty, pin_targets=torch.tensor(pins[frame], device=device)))
    network_inputs = solver.network_inputs(state, state.candidate)

    rank_inputs = []
    hook = students["ranker"].register_forward_pre_hook(lambda _, data: rank_inputs.append(data[0]))
    vertex_input = contacts.vertex_inputs(current[representative], proposed[representative], students["ranker"])
    hook.remove()
    vertex_input = torch.as_tensor(vertex_input, device=device)

    def student_forward():
        for values in rank_inputs:
            students["ranker"](values).sigmoid()
        students["corrector"](vertex_input).sigmoid()

    teacher_times, students_times = compare(lambda: solver.network_update(network_inputs), student_forward, 160,
                                            cuda_events=True)
    decisions = []
    project_student = projector_for(students, decisions)(model)
    projection = {}
    for kind, selected in (("safe", safe), ("unsafe", unsafe)):
        teacher_times_s, student_times_s = [], []
        for i in selected:
            a, b = (torch.as_tensor(values[i], device=device) for values in (current, proposed))
            snapshot = solver.detect(a)
            context = SimpleNamespace(positions=a, candidate=a, collision_snapshot=snapshot)

            def project_teacher():
                context.collision_snapshot = snapshot
                return solver._truncate(context, b)

            def project_guarded():
                value, route = project_student(a, b, project_teacher)
                if route != "teacher":
                    solver.detect(value)

            x, y = compare(project_teacher, project_guarded, 24)
            teacher_times_s.extend(x)
            student_times_s.extend(y)
        projection[kind] = {"geometries": len(selected), "teacher_dat": quantiles(teacher_times_s),
                            "student_with_ccd": quantiles(student_times_s)}

    counts = {"teacher_gnn": parameter_count(teacher), **{key: parameter_count(model) for key, model in students.items()}}
    counts["student_contact_total"] = counts["ranker"] + counts["corrector"]
    counts["combined_solver_total"] = counts["teacher_gnn"] + counts["student_contact_total"]
    report = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "resolution": int(np.sqrt(len(rest))),
              "vertices": len(rest), "checkpoint": str(args.checkpoint), "parameters": counts,
              "neural_forward": {"teacher_backend": type(solver.inference_network()).__name__, "frame": frame,
                                 "representative_trace": representative,
                                 "pair_batches": [len(chunk) for chunk in rank_inputs],
                                 "teacher": quantiles(teacher_times), "student": quantiles(students_times)},
              "projection_wall_clock": projection}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
