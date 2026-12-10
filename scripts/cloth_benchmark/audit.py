"""Audit five-method replay trajectories and export a comparison table."""

import csv
import json

import ipctk as ipc
import numpy as np

from runner import ARCHIVE, CASES, METHODS, OUT, scene
from benchmark_nedo_robot_compact import robot_jitter
from build_public_double_folds import layer_check
from run_nedo_robot_demo import support_clearance
from run_nedo_robot_dangle import SCENE as DANGLE, dangle_motion_metrics
from run_nedo_robot_four_layer import probe_columns, stack_summary
from robot_cloth_contact import audit_robot_contact


def audit_sample_steps(mesh, poses, sample):
    broad = ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(max_iterations=1_000_000, conservative_rescaling=1.)
    checked = np.unique(np.r_[sample, sample[1:] - 1])
    intersecting = {int(i): ipc.has_intersections(mesh, poses[i], broad) for i in checked}
    unsafe = [int(i) for i in sample[1:] if intersecting[i] or intersecting[i - 1] or (
        not np.array_equal(poses[i - 1], poses[i]) and
        not ipc.is_step_collision_free(mesh, poses[i - 1], poses[i], 0., broad, ccd))]
    return {"sampled_poses": len(sample), "sampled_paths": len(sample) - 1,
            "crossing_frames": [int(i) for i in sample if intersecting[i]], "unsafe_frames": unsafe}


def audit_ccd(data, poses):
    mesh = ipc.CollisionMesh(data["rest"], data["edges"].astype(np.int32), data["faces"].astype(np.int32))
    sample = np.unique(np.r_[np.arange(0, len(poses), 15), len(poses) - 1])
    return audit_sample_steps(mesh, poses, sample)


def quality(case, data, poses, reference, fixture):
    rest, faces, time, masks = [data[name] for name in ("rest", "faces", "time_s", "masks")]
    free = ~masks[-1]
    report = {"pin_peak_mm": float(1000 * np.linalg.norm((poses - data["targets"])[masks], axis=1).max())}
    if reference is not None:
        report["final_free_nedo_rmse_mm"] = float(1000 * np.sqrt(np.mean(np.sum((poses[-1] - reference)[free]**2, axis=1))))
    if case.startswith("square-"):
        report["fold_crossing_ratio"] = float(np.mean(poses[-1, rest[:, 0] > 0., 0] < 0.))
        columns = probe_columns(poses[-1], faces, (-.237, -.177), (-.061, .112))
        report["stack_matching_columns"] = sum(len(y) == 2 for y in columns)
        report["stack_checked_columns"] = len(columns)
    elif case == "robot-square":
        stack = stack_summary(poses[-1], faces, after_first=False)
        report["stack_matching_columns"] = stack["probes_with_expected_layers"]
        report["stack_checked_columns"] = stack["probe_count"]
        report.update(support_clearance({"positions": poses}, fixture["fixture"]))
    elif case == "robot-tshirt":
        with np.load(ARCHIVE / case / "rollout.npz") as archived:
            guide = archived["guide_reference"][-1]
        stack = layer_check(rest, faces, guide, poses[-1], True)
        report["stack_matching_columns"] = int(stack["matched_rays"])
        report["stack_checked_columns"] = int(stack["reference_overlap_rays"])
        report.update(support_clearance({"positions": poses}, fixture["fixture"]))
    elif case == "robot-dangle":
        report.update(dangle_motion_metrics(poses, rest, time, data["grip_ids"], fixture["lift"]["hold_start_s"]))
        motions = robot_jitter(rest, faces, time, masks, {"pose": poses}, lift=fixture["lift"])["methods"]["pose"]
        report["settling_jitter_rms_mm"] = motions["by_cutoff_hz"]["20"]["settling"]["rms_mm"]
    else:
        motions = robot_jitter(rest, faces, time, masks, {"pose": poses}, lift=fixture["lift"])["methods"]["pose"]
        report["settling_jitter_rms_mm"] = motions["by_cutoff_hz"]["20"]["settling"]["rms_mm"]
        report["tail_rms_mm_s"] = motions["tail_hold"]["speed_rms_mm_s"]
        hem = rest[:, 1] <= np.quantile(rest[:, 1], .10)
        start = np.searchsorted(time, fixture["lift"]["lift_start_s"])
        report["hem_lift_mm"] = float(1000 * np.median(poses[-1, hem, 1] - poses[start, hem, 1]))
    return report


def write_output(entries):
    (OUT / "summary.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = ("case", "method", "status", "vertices", "triangles", "substeps", "iterations_per_substep", "p95_ms",
              "rtf", "realtime_all_runs", "sampled_poses", "crossing_pose_count", "sampled_paths", "unsafe_path_count",
              "fold_crossing_ratio", "stack_matching_columns", "stack_checked_columns", "pin_peak_mm",
              "final_free_nedo_rmse_mm", "shape_reference_method", "frames_with_vertex_below_support_top", "settling_jitter_rms_mm",
              "tail_rms_mm_s", "hem_lift_mm", "robot_contact_shapes", "robot_penetrating_pose_count",
              "robot_unsafe_path_count", "robot_max_vertex_penetration_mm", "peak_swing_offset_mm", "tail_swing_rms_mm")
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for entry in entries:
            counts = {"crossing_pose_count": len(entry["crossing_frames"]),
                      "unsafe_path_count": len(entry["unsafe_frames"])} if "crossing_frames" in entry else {}
            writer.writerow(entry | counts)


def main():
    ipc.set_logger_level(ipc.LoggerLevel.error)
    entries = []
    for case in CASES:
        records = {method: OUT / f"{case}--{method}.json" for method in METHODS}
        available = [method for method, path in records.items() if path.exists()]
        if not available:
            continue
        data = scene(case)
        if case == "robot-dangle":
            fixture = {"lift": json.loads((DANGLE / "source_metrics.json").read_text())}
        else:
            fixture = {} if case.startswith("square-") else json.loads((ARCHIVE / case / "metrics.json").read_text())
        reference = None
        reference_method = next((name for name in ("nedo10", "nedo5", "nedo20")
                                 if (OUT / f"{case}--{name}.npz").exists()), None)
        if reference_method is not None:
            path = OUT / f"{case}--{reference_method}.npz"
            with np.load(path) as archived:
                reference = archived["positions"][-1].copy()
        for method in available:
            path = records[method]
            report = json.loads(path.read_text())
            if report["status"] == "completed":
                with np.load(path.with_suffix(".npz")) as data_file:
                    poses = data_file["positions"]
                report.update(audit_ccd(data, poses))
                report.update(quality(case, data, poses, reference, fixture))
                if "body_positions" in data:
                    robot = audit_robot_contact(poses, data["faces"], data["edges"], data, data["masks"])
                    report.update(robot_contact_ccd=robot, robot_penetrating_pose_count=len(robot["penetrating_frames"]),
                                  robot_unsafe_path_count=len(robot["unsafe_frame_paths"]),
                                  meets_robot_collision_goal=not (robot["penetrating_frames"] or robot["unsafe_frame_paths"]),
                                  robot_max_vertex_penetration_mm=robot["max_vertex_penetration_mm"])
                report["shape_reference_method"] = reference_method
            entries.append(report)
            write_output(entries)
            print(case, method, report["status"], report.get("p95_ms"), len(report.get("crossing_frames", ())), flush=True)
    if not entries:
        raise RuntimeError(f"No measured cases found in {OUT}")


if __name__ == "__main__":
    main()
