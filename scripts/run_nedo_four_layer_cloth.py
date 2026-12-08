"""Compare NeDO, a distilled warm start, and Student-only for a two-stage robot fold."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nedo_acceleration import FoldExperiment, load_policy
from run_nedo_fold import as_array
from run_nedo_robot_demo import to_cloth
from run_nedo_robot_four_layer import METHODS, OUTPUT, SCHEDULE, blend, stack_summary, write_json


UPDATES = {"fixed10": (False, 10), "warm6": (True, 5), "warm1": (True, 0)}


def fixture_layout(rest, grip, stride, t):
    """Hold the stationary half and constrain sparse points on the folding guides."""
    resolution = round(len(rest)**0.5)
    index = np.arange(resolution)
    guide_line = (index % stride == 0) | (index == resolution - 1) | (index == resolution // 2)
    guide = (guide_line[:, None] & guide_line[None, :]).ravel()
    guide[grip] = False
    stationary = rest[:, 0 if t < SCHEDULE.a_released else 2] <= 0
    clamp = np.zeros(len(rest), dtype=bool)
    if t < SCHEDULE.a_released:
        clamp[grip[0]] = True
    if SCHEDULE.b_start <= t < SCHEDULE.b_released:
        clamp[grip[1:]] = True
    return stationary, guide & ~stationary, clamp


def robot_targets(data, motion):
    time, positions, grip = (data[key] for key in ("time_s", "positions", "grip_ids"))
    first_count = int(data.get("grip_a_count", 1))
    actual = to_cloth(motion["actual_tcp_world_m"])
    error = actual - to_cloth(motion["desired_tcp_world_m"])
    targets = positions.copy()
    for arm, material in enumerate((grip[:first_count], grip[first_count:])):
        active = motion["active_arm"] == arm + 1
        # Translate all cloth nodes at a grasp site by the same measured TCP offset.
        first = np.flatnonzero(active)[0]
        start, stop = time[active][[0, -1]]
        fade = blend(time, start, start + 0.16) * (1 - blend(time, stop - 0.15, stop))
        if first == 0:
            fade = 1 - blend(time, stop - 0.15, stop)
        targets[:, material] += (error * fade[:, None, None])[:, arm:arm + 1]
    return targets, actual


def save_trace(path, trace):
    frame, iteration, current, raw, planned, accepted = zip(*trace)
    np.savez(path, frame=np.asarray(frame, np.int32), iteration=np.asarray(iteration, np.int16),
             current=np.stack(current), raw_proposal=np.stack(raw), proposed=np.stack(planned), accepted=np.stack(accepted))


@torch.no_grad()
def rollout(method, policy, data, motion, output, stride, trace):
    from nedo.state import Control, State

    rest, time, faces, grip = (data[key] for key in ("rest", "time_s", "faces", "grip_ids"))
    experiment = FoldExperiment(round(len(rest)**0.5), grip)
    solver, device = experiment.solver, experiment.device
    if not np.array_equal(faces, experiment.faces.numpy()):
        raise ValueError("Robot and cloth mesh face ordering differs")
    policy = policy["warm"] if policy else None
    student, iterations = UPDATES[method]
    solver.trace_enabled = trace
    state = State(solver.model.rest.clone(), torch.zeros_like(solver.model.rest))
    empty = torch.empty((0, 3), device=device)
    target_points, actual_tcp = robot_targets(data, motion)
    targets = torch.as_tensor(target_points, device=device, dtype=state.positions.dtype)
    previous = None
    results = [as_array(state.positions)]
    counts, timing = [], []
    fade_start = time[0]
    offset = torch.zeros_like(state.positions)
    output.mkdir(parents=True, exist_ok=True)
    for trace_path in output.glob("trace-*.npz"):
        if trace:
            trace_path.unlink()
    for i, t in enumerate(time[1:], 1):
        support, guide, clamp = fixture_layout(rest, grip, stride, t)
        mask = support | guide | clamp
        if not np.array_equal(previous, mask):
            previous = mask
            experiment.pin_layout(torch.from_numpy(mask), torch.from_numpy(clamp))
            # Engage the new fixture at the current pose. Settle to the guide during the handoff.
            offset = state.positions - targets[i - 1]
            fade_start = time[i - 1]
        pin_target = targets[i, experiment.pin] + offset[experiment.pin] * (1 - blend(t, fade_start, fade_start + 0.17))
        control = Control(empty, empty, pin_target)
        solver.frame_index, solver.iteration_index = i, -1
        start = perf_counter()
        solver.prepare(state, control)
        if student:
            solver.iteration_index = 0
            experiment.apply_warm(state, control, policy)
        for k in range(iterations):
            solver.iteration_index = k + int(student)
            solver.accept(state, solver.iterate(state, control, compute_energy=False))
        solver.finish(state)
        torch.cuda.synchronize()
        timing.append(1000 * (perf_counter() - start))
        results.append(as_array(state.positions))
        counts.append([int(support.sum()), int(guide.sum()), int(clamp.sum())])
        if trace and (i % 150 == 0 or i == len(time) - 1):
            save_trace(output / f"trace-{i:04d}.npz", solver.trace)
            solver.trace.clear()
        if i % 300 == 0 or i == len(time) - 1:
            print(f"{method} {i}/{len(time)-1}  p50 {np.median(timing[-300:]):.2f} ms", flush=True)
    positions = np.asarray(results)
    if not np.isfinite(positions).all():
        raise RuntimeError(f"{method} produced non-finite cloth positions")
    counts = np.asarray(counts)
    np.savez_compressed(output / "fold_trajectory.npz", positions=positions, time_s=time, rest=rest, faces=faces,
                        edges=data["edges"], grip_ids=grip, active_arm=motion["active_arm"],
                        constraint_counts=counts, solve_ms=timing)
    a_frame = np.searchsorted(time, SCHEDULE.a_folded)
    b_frame = np.searchsorted(time, SCHEDULE.b_folded)
    a_track = np.linalg.norm(positions[:, grip[0]] - actual_tcp[:, 0], axis=1)[motion["active_arm"] == 1]
    b_track = np.linalg.norm(positions[:, grip[1]] - actual_tcp[:, 1], axis=1)[motion["active_arm"] == 2]
    report = {"method": METHODS[method], "student_updates_each_step": int(student), "nedo_updates_each_step": iterations,
              "dt_s": 1 / 300, "guide_stride": stride, "max_guide_nodes": int(counts[:, 1].max()),
              "after_first": stack_summary(positions[a_frame], faces, True),
              "after_second": stack_summary(positions[b_frame], faces, False),
              "final": stack_summary(positions[-1], faces, False),
              "active_cloth_to_tool_peak_mm": (1000 * np.array([a_track.max(), b_track.max()])).tolist(),
              "rollout_solve_p50_ms": float(np.median(timing)), "rollout_solve_p95_ms": float(np.quantile(timing, 0.95)),
              "timed_with_trace": trace}
    write_json(output / "cloth_metrics.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--student", type=Path, default=OUTPUT.parent.parent / "nedo-acceleration" / "student.pt")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--guide-stride", type=int, default=4)
    parser.add_argument("--skip-trace", action="store_true")
    args = parser.parse_args()
    if args.guide_stride < 2:
        parser.error("guide stride must be at least 2")
    policy = load_policy(args.student) if any(UPDATES[method][0] for method in args.methods) else None
    with np.load(args.output / "fold_reference.npz") as reference, np.load(args.output / "robot_motion.npz") as robot:
        data = {key: reference[key] for key in reference.files}
        motion = {key: robot[key] for key in robot.files}
    if not np.array_equal(data["time_s"], motion["time_s"]):
        raise ValueError("Robot and cloth clocks must agree")
    for method in args.methods:
        rollout(method, policy, data, motion, args.output / method, args.guide_stride, not args.skip_trace)


if __name__ == "__main__":
    main()
