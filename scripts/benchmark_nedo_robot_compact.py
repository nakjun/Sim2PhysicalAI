"""Compare NeDO and compact solvers on the same recorded Panda hand motion."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_nedo_speed_jitter import PIN_MARGIN_S, evaluation_windows, motion_metrics, spatial_rms, stable_free_area
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import archive
from nedo_compact import IterativeCloth, OUTPUT as COMPACT, load_optimizer
from run_nedo_four_layer_cloth import fixture_layout, robot_targets
from run_nedo_robot_demo import CLOTH_Z, support_clearance, to_cloth
from run_nedo_robot_four_layer import OUTPUT as ROBOT, SCHEDULE, audit_reference, blend, stack_summary, write_json
from train_nedo_startup import capture_rollout


OUTPUT = COMPACT / "startup-stability" / "robot-square-fold"


def shared_controls(scene, stride):
    pickup = scene / "neck_reference.npz"
    if pickup.is_file():
        reference = archive(pickup)
        robot = archive(scene / "robot_motion.npz")
        np.testing.assert_array_equal(robot["time_s"], reference["time_s"])
        return reference, robot, to_cloth(robot["actual_tcp_world_m"]), reference["targets"], reference["masks"], reference["masks"]
    suspended = next((scene / filename for filename in ("skirt_reference.npz", "suspension_reference.npz")
                      if (scene / filename).is_file()), None)
    if suspended is not None:
        reference = archive(suspended)
        robot = archive(scene / "robot_motion.npz")
        np.testing.assert_array_equal(robot["time_s"], reference["time_s"])
        actual = to_cloth(robot["actual_tcp_world_m"])
        targets = np.repeat(reference["rest"][None], len(actual), axis=0)
        pinned = np.zeros(targets.shape[:2], dtype=bool)
        groups = ([reference["grip_ids"]] if actual.shape[1] == 1 else
                  np.split(reference["grip_ids"], [int(reference["grip_a_count"])]))
        for arm, group in enumerate(groups):
            targets[:, group] += (actual[:, arm] - actual[0, arm])[:, None, :]
            pinned[:, group] = True
        return reference, robot, actual, targets, pinned, pinned

    reference = archive(scene / "fold_reference.npz")
    robot = archive(scene / "robot_motion.npz")
    time = reference["time_s"]
    np.testing.assert_array_equal(robot["time_s"], time)
    nominal, actual = robot_targets(reference, robot)
    if "pinned" in reference:
        active = np.zeros(nominal.shape[:2], dtype=bool)
        grasp = np.split(reference["grip_ids"], [int(reference["grip_a_count"])])
        for arm, ids in enumerate(grasp, 1):
            active[np.ix_(robot["active_arm"] == arm, ids)] = True
        return reference, robot, actual, nominal, reference["pinned"], active

    anchor = archive(scene / "fixed10" / "fold_trajectory.npz")
    np.testing.assert_array_equal(anchor["time_s"], time)
    for field in ("rest", "faces", "grip_ids"):
        np.testing.assert_array_equal(anchor[field], reference[field])
    targets = nominal.copy()
    masks = np.empty(targets.shape[:2], dtype=bool)
    active = np.empty_like(masks)
    previous = None
    for frame, tick in enumerate(time):
        support, guide, grip = fixture_layout(reference["rest"], reference["grip_ids"], stride, tick)
        active[frame] = grip
        masks[frame] = support | guide | grip
        if previous is None or not np.array_equal(masks[frame], previous):
            engage = max(0, frame - 1)
            offset = anchor["positions"][engage] - nominal[engage]
            previous = masks[frame]
        targets[frame] += offset * (1 - blend(tick, time[engage], time[engage] + .17))
    return reference, robot, actual, targets, masks, active


def summaries(samples, time, milestones):
    runs = [{"p50_ms": float(np.median(steps)), "p95_ms": float(np.quantile(steps, .95)),
             "total_ms": float(steps.sum())} for steps in samples]
    wall = np.r_[0., np.median(np.cumsum(samples, axis=1), axis=0) / 1000]
    timing = {key: float(np.median([r[key] for r in runs])) for key in runs[0]}
    timing["runs"] = runs
    for key, tick in milestones.items():
        timing[key] = float(wall[np.searchsorted(time, tick)])
    return timing, wall


def robot_jitter(rest, faces, time, masks, poses, lift=None):
    sample_hz = 1 / (time[1] - time[0])
    if lift is None:
        bounds, windows = evaluation_windows({"time_s": time, "spec": {"duration_s": SCHEDULE.b_released}})
    else:
        bounds, windows = evaluation_windows({"time_s": time, "spec": {"duration_s": lift["hold_start_s"]}},
                                             startup_end_s=lift["lift_start_s"])
    weights = stable_free_area(rest, faces, masks, round(PIN_MARGIN_S * sample_hz))
    result = {"sample_hz": float(sample_hz), "windows_s": bounds, "pin_margin_s": PIN_MARGIN_S,
              "methods": {label: motion_metrics(x, windows, weights, sample_hz) for label, x in poses.items()}}
    if lift is not None:
        start, end = bounds["settling"]
        tail_start = max(start, float(time[-1]) - .50)
        tail = (time >= tail_start - 1e-9) & (time < end - 1e-9)
        result["tail_hold_window_s"] = (tail_start, end)
        for label, positions in poses.items():
            mm = positions.astype(np.float64) * 1000
            speed = spatial_rms(np.diff(mm, axis=0)[tail[1:]] * sample_hz, weights[tail])
            drift = spatial_rms(mm[tail] - mm[-1], weights[tail])
            result["methods"][label]["tail_hold"] = {"speed_rms_mm_s": float(np.sqrt(np.mean(speed**2))),
                                                     "max_final_pose_deviation_mm": float(drift.max())}
    return result


def audit_solver_updates(rows, rest, faces, edges):
    mesh = ipc.CollisionMesh(rest, edges.astype(np.int32), faces.astype(np.int32))
    broad = ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(max_iterations=10_000, conservative_rescaling=1.0)
    unsafe = []
    truncated = 0
    for frame, iteration, start, _, proposed, accepted in rows:
        truncated += bool(np.max(np.linalg.norm(proposed - accepted, axis=1)) > 1e-5)
        if not np.array_equal(start, accepted) and not ipc.is_step_collision_free(
                mesh, np.asfortranarray(start, dtype=np.float64), np.asfortranarray(accepted, dtype=np.float64),
                0.0, broad, ccd):
            unsafe.append([int(frame), int(iteration)])
    return {"accepted_paths_checked": len(rows), "unsafe_accepted_paths": unsafe, "dat_truncations_over_0_01_mm": truncated}


def measure(scene, output, checkpoint, repeats, stride, audit_iterations=False, baseline=None, warmup_frames=None,
            audit_candidate_iterations=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    reference, robot, actual, targets, masks, active = shared_controls(scene, stride)
    fixture = json.loads((scene / "robot_metrics.json").read_text(encoding="utf-8"))
    rest, faces, edges, time, grip = (reference[key] for key in ("rest", "faces", "edges", "time_s", "grip_ids"))
    lifting = (scene / "skirt_reference.npz").is_file()
    garment = "top_grip" in reference and not lifting
    lift = None
    milestones = {"first_fold_wall_s": SCHEDULE.a_folded, "second_fold_wall_s": SCHEDULE.b_folded}
    if lifting:
        lift = json.loads((scene / "source_metrics.json").read_text(encoding="utf-8"))
        start = int(np.searchsorted(time, lift["lift_start_s"]))
        stop = int(np.searchsorted(time, lift["hold_start_s"]))
        milestones = {"lift_start_wall_s": lift["lift_start_s"], "hold_start_wall_s": lift["hold_start_s"]}
        hem = rest[:, 1] <= np.quantile(rest[:, 1], .10)
    elif garment:
        from build_public_double_folds import layer_check

        source = json.loads((scene / "source_metrics.json").read_text(encoding="utf-8"))
        guides = reference["positions"]

        def stack(positions, frame, first):
            row = layer_check(rest, faces, guides[frame], positions[frame], not first)
            return row | {"probes_with_expected_layers": row["matched_rays"], "probe_count": row["reference_overlap_rays"]}
    else:
        def stack(positions, frame, first):
            return stack_summary(positions[frame], faces, first)

    sim = IterativeCloth(rest, faces, targets, masks)
    compact = load_optimizer(checkpoint)
    if compact.physical_iterations != 5:
        raise ValueError("Expected a compact checkpoint trained for five updates")
    methods = {"teacher10": (None, 10)}
    if baseline is not None:
        previous = load_optimizer(baseline)
        if previous.physical_iterations != 5:
            raise ValueError("Expected a baseline trained for five updates")
        methods["baseline5"] = (previous, 5)
    methods["compact5"] = (compact, 5)
    controls = sim.controls
    try:
        if warmup_frames is not None:
            sim.controls = controls[:warmup_frames]
        for network, iterations in methods.values():
            sim.run(network, iterations, capture_update=True)
    finally:
        sim.controls = controls
    samples = {label: [] for label in methods}
    order = list(methods)
    for index in range(repeats):
        for label in (order if index % 2 == 0 else order[::-1]):
            network, iterations = methods[label]
            timings, _ = sim.run(network, iterations, capture_update=True)
            samples[label].append(timings)
            print(label, "robot time run", index + 1, round(float(timings.sum()) / 1000, 3), "s", flush=True)
    arrays = {"time_s": time, "rest": rest, "faces": faces, "qpos": robot["qpos"], "grip_ids": grip}
    if "active_arm" in robot:
        arrays["active_arm"] = robot["active_arm"]
    report = {"gpu": torch.cuda.get_device_name(), "vertices": len(rest), "physics_steps": len(time) - 1,
              "repeats": repeats, "warmup_frames": warmup_frames,
              "robot_motion_sha256": sha256((scene / "robot_motion.npz").read_bytes()).hexdigest(),
              "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
              "robot_tracking_peak_mm": fixture["tracking_peak_mm"],
              "methods": {}}
    if baseline is not None:
        report["baseline_checkpoint_sha256"] = sha256(baseline.read_bytes()).hexdigest()
    if lifting:
        actual_rise = (actual[-1, :, 1] - actual[start, :, 1]) * 1000
        stop_drift = 1000 * np.linalg.norm(actual[stop:] - actual[-1], axis=2).max(axis=0)
        report.update({"reference": "HOOD skirt lift and hold", "lift": lift, "robot_contacts": fixture["contacts"],
                       "measured_tcp_rise_mm": actual_rise.tolist(), "hold_tcp_drift_mm": stop_drift.tolist()})
    elif garment:
        report.update({"reference": "VTO T-shirt quarter fold", "garment": source, "robot_contacts": fixture["contacts"]})
    else:
        report.update({"guide_stride": stride, "reference": "Archived MuJoCo sequential workcell"})
    solver_traces = {}
    for label, (network, iterations) in methods.items():
        if audit_iterations or (audit_candidate_iterations and label == "compact5"):
            _, (positions, rows) = sim.run(network, iterations, trace=True, capture_update=True)
            solver_traces[label] = rows
        else:
            positions = capture_rollout(sim, network, iterations, capture_update=True)
        timing, wall = summaries(np.asarray(samples[label]), time, milestones)
        if label == "teacher10":
            goal = positions
        errors = np.linalg.norm(positions - goal, axis=-1) * 1000
        free = ~masks
        free_rmse = np.sqrt((errors**2 * free).sum(axis=1) / free.sum(axis=1))
        active_errors = np.linalg.norm(positions[active] - targets[active], axis=-1) * 1000
        grips = reference.get("top_grip", grip[:2])
        to_tool = np.linalg.norm(positions[:, grips] - actual, axis=-1) * 1000
        # Keep positions and measured progression available independently of CPU CCD.
        arrays[label + "_positions"] = positions
        arrays[label + "_wall_s"] = wall
        method = {"iterations": iterations, "timing": timing,
                  "free_shape_p95_rmse_mm": float(np.quantile(free_rmse, .95)),
                  "peak_grasp_command_error_mm": float(active_errors.max(initial=0))}
        if lifting:
            method.update({"cloth_to_tcp_peak_mm": to_tool.max(axis=0).tolist(),
                           "waist_lift_mm": ((positions[-1, grips, 1] - positions[start, grips, 1]) * 1000).tolist(),
                           "hem_median_lift_mm": float(np.median(positions[-1, hem, 1] - positions[start, hem, 1]) * 1000),
                           "min_floor_height_mm": float((positions[..., 1].min() + CLOTH_Z) * 1000)})
        else:
            method.update({"cloth_to_tcp_peak_mm": [float(to_tool[robot["active_arm"] == j + 1, j].max(initial=0))
                                                    for j in range(2)],
                           "table_clearance": support_clearance({"positions": positions}, fixture),
                           "first_stack": stack(positions, int(np.searchsorted(time, SCHEDULE.a_folded)), True),
                           "final_stack": stack(positions, -1, False)})
        report["methods"][label] = method
    ours_end = float(arrays["compact5_wall_s"][-1])
    frame = int(np.searchsorted(arrays["teacher10_wall_s"], ours_end, side="right") - 1)
    report["progress_when_compact_finishes"] = {"shared_solver_s": ours_end, "teacher10_simulated_s": float(time[frame]),
                                              "compact5_simulated_s": float(time[-1])}
    poses_by_method = {label: arrays[label + "_positions"] for label in methods}
    report["jitter"] = robot_jitter(rest, faces, time, masks, poses_by_method, lift=lift)
    np.savez_compressed(output / "robot_compact.npz", **arrays)
    write_json(output / "metrics.json", report)
    for label in methods:
        poses = arrays[label + "_positions"].astype(np.float64)
        ccd = audit_reference(poses, rest, faces, edges)
        method = report["methods"][label]
        method["ccd"] = ccd
        write_json(output / "metrics.json", report)
        scene_metric = ("hem_lift_mm", method["hem_median_lift_mm"]) if lifting else (
            "stack_probes", method["final_stack"]["probes_with_expected_layers"])
        print(label, {"p95_ms": method["timing"]["p95_ms"], "total_ms": method["timing"]["total_ms"],
                      scene_metric[0]: scene_metric[1], "unsafe_frames": len(ccd["unsafe_committed_frame_segments"])}, flush=True)
    for label, rows in solver_traces.items():
        audit = audit_solver_updates(rows, rest, faces, edges)
        report["methods"][label]["iteration_ccd"] = audit
        write_json(output / "metrics.json", report)
        print(label, len(audit["unsafe_accepted_paths"]), "unsafe accepted updates /", len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=ROBOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=COMPACT / "startup-stability" / "trained5" / "student.pt")
    parser.add_argument("--baseline", type=Path, help="Add a five-update baseline checkpoint to the report")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-frames", type=int)
    parser.add_argument("--guide-stride", type=int, default=4)
    audit_options = parser.add_mutually_exclusive_group()
    audit_options.add_argument("--audit-iterations", action="store_true")
    audit_options.add_argument("--audit-candidate-iterations", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.guide_stride < 2 or (args.warmup_frames is not None and args.warmup_frames < 1):
        parser.error("Use positive repeats and guide stride of at least two")
    args.output.mkdir(parents=True, exist_ok=True)
    measure(args.scene, args.output, args.checkpoint, args.repeats, args.guide_stride, args.audit_iterations,
            args.baseline, args.warmup_frames, args.audit_candidate_iterations)


if __name__ == "__main__":
    main()
