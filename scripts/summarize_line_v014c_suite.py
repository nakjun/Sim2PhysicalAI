"""Summarize the nine held-out LiNE replays without discarding unsafe trial paths."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STABILITY = ROOT / "outputs/line-v014c/stability"
CASES = ("robot-skirt", "robot-tshirt", "robot-square", "robot-dangle", "diagonal_slide",
         "delayed_twist", "reopen_refold", "diffcloth-flag-cross", "diffcloth-flag-offset")
PRIOR = ("robot-square", "robot-dangle")
METHODS = ("teacher10", "student")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def audit_prior_traces(prior, suite):
    from benchmark_nedo_robot_compact import audit_solver_updates
    from benchmark_nedo_speed_jitter import STARTUP_END_S, evaluation_windows
    from check_nedo_fold import ipc
    from evaluate_nedo_endtoend import archive
    from robot_cloth_contact import audit_robot_contact
    from run_nedo_robot_four_layer import SCHEDULE, audit_reference

    ipc.set_logger_level(ipc.LoggerLevel.error)
    for case in PRIOR:
        path = prior / case
        data = archive(path / "input.npz")
        traced = archive(path / "accepted-updates.npz")
        lift = read(path / "input.json").get("lift")
        end = lift["hold_start_s"] if lift else SCHEDULE.b_released
        start = lift["lift_start_s"] if lift else STARTUP_END_S
        phase_windows, _ = evaluation_windows({"time_s": data["time_s"], "spec": {"duration_s": end}}, startup_end_s=start)
        rest, faces, edges = (data[field] for field in ("rest", "faces", "edges"))
        poses = traced["positions"]
        updates = list(zip(traced["frames"], traced["iterations"], traced["start"], traced["accepted"],
                           traced["accepted"], traced["accepted"]))
        report = {"phase_windows_s": phase_windows, "ccd": audit_reference(poses, rest, faces, edges),
                  "robot_contact_ccd": audit_robot_contact(poses, faces, edges, data, data["masks"]),
                  "initialization": audit_solver_updates([row for row in updates if row[1] < 0], rest, faces, edges),
                  "updates": audit_solver_updates([row for row in updates if row[1] >= 0], rest, faces, edges)}
        save(suite / case / "prior-trace-audit.json", report)
        print(case, "traced committed paths", len(report["ccd"]["unsafe_committed_frame_segments"]),
              len(report["robot_contact_ccd"]["unsafe_frame_paths"]), flush=True)


def probe_tshirt_grasp(suite):
    import numpy as np

    from benchmark_nedo_mixed import DEFAULT_ROBOT_COLLIDERS
    from benchmark_nedo_robot_compact import shared_controls
    from robot_cloth_contact import load_colliders, refine_robot_controls
    from run_nedo_robot_tshirt import SCENE

    ref, motion, actual, targets, masks, active = shared_controls(SCENE, 4)
    colliders = load_colliders(DEFAULT_ROBOT_COLLIDERS / "robot-tshirt.npz", ref["time_s"], motion["qpos"])
    _, _, original = refine_robot_controls(targets, masks, active, colliders)
    tested = targets.copy()
    sites = ref["top_grip"].tolist()
    offsets = []
    for arm, site in enumerate(sites):
        frames = np.flatnonzero(active[:, site])
        tested[frames, site] = actual[frames, arm]
        offsets.append(float(1000 * np.linalg.norm(tested[frames[0], site] - targets[frames[0], site])))
    _, _, alternate = refine_robot_controls(tested, masks, active, colliders, grasp_sites=sites)
    report = {"original": original, "point_grasp_alternate": alternate, "selected_sites": sites,
              "prescribed_target_change_at_activation_mm": offsets}
    save(suite / "probe-tshirt-grasp.json", report)
    print(report, flush=True)


def summarize_track(label, row, hz, boundaries):
    own = row["ccd"]
    body = row.get("robot_contact_ccd")
    self_path = set(own["unsafe_committed_frame_segments"])
    body_path = set(body["unsafe_frame_paths"]) if body else set()
    self_pose = own["pose_intersections_frames"]
    body_pose = body["penetrating_frames"] if body else []
    paths = self_path | body_path
    times = {"self_pose": self_pose, "self_path": self_path,
             "robot_pose": body_pose, "robot_path": body_path}
    result = {"capture": label, "poses_checked": own["poses_checked"], "paths_checked": own["segments_checked"],
              "self_poses": len(self_pose), "self_paths": len(self_path),
              "robot_poses": len(body_pose) if body else None, "robot_paths": len(body_path) if body else None,
              "unsafe_union_paths": len(paths), "penetration_free_path_fraction": 1 - len(paths) / own["segments_checked"],
              "first_hit_s": {key: min(frames) / hz if frames else None for key, frames in times.items()},
              "phase_unsafe_paths": {}}
    for phase, (begin, end) in boundaries.items():
        result["phase_unsafe_paths"][phase] = {
            "self": sum(begin <= frame / hz < end for frame in self_path),
            "robot": sum(begin <= frame / hz < end for frame in body_path) if body else None,
        }
    if body:
        result.update(fixed_containment_poses=len(body["fixed_vertex_interior_frames"]),
                      free_containment_poses=len(body["free_vertex_interior_frames"]),
                      deepest_robot_mm=body["max_vertex_penetration_mm"], deepest_robot_vertex=body["deepest_vertex"])
    return result


def summarize_updates(row, hz):
    paths = row["unsafe_accepted_paths"]
    return {"paths_checked": row["accepted_paths_checked"], "unsafe_paths": len(paths),
            "first_hit_s": paths[0][0] / hz if paths else None,
            "first_hit_update": paths[0][1] + 1 if paths and paths[0][1] >= 0 else None}


def summarize(suite, prior):
    setup = read(suite / "setup.json")
    result = {"setup": setup, "cases": {}}
    probe = suite / "probe-tshirt-grasp.json"
    if probe.is_file():
        result["tshirt_prescribed_boundary_probe"] = read(probe)
    for case in CASES:
        old = case in PRIOR
        path = (prior if old else suite) / case
        metrics = read(path / "metrics.json")
        metadata = read(path / "input.json") if old else metrics
        acquired = read(path / "repeatability.json") if old else None
        if old:
            for method in METHODS:
                expected = setup["methods"][method]["checkpoint_sha256"]
                actual = metadata["checkpoint_sha256" if method == "student" else "nedo_sha256"]
                if expected != actual:
                    raise ValueError(f"{case}: {method} capture uses a different checkpoint")
        jitter = metrics["jitter"]
        hz = jitter.get("sample_hz", 300.)
        refinement = read(suite / case / "prior-trace-audit.json") if old else metrics["methods"]["student"]["refinement_ccd"]
        phase_windows = refinement["phase_windows_s"] if old else jitter["windows_s"]
        case_row = {"source": "previous_selected_checkpoint_replays" if old else "suite_replay",
                    "vertices": metadata["vertices"], "physics_steps": metadata["physics_steps"],
                    "sample_hz": hz, "mesh_sha256": metadata["mesh_sha256"],
                    "control_sha256": metadata["control_sha256"], "phase_windows_s": phase_windows,
                    "robot_contact": metadata.get("robot_contact"), "methods": {}}
        case_row["internal_self"] = {key: summarize_updates(refinement[key], hz) for key in ("initialization", "updates")}
        case_row["ordinary_to_traced_final_rmse_mm"] = (acquired["traced_student"]["final_delta_to_first_mm"] if old
                                                       else refinement["ordinary_to_traced_final_rmse_mm"])
        for method in METHODS:
            source = metrics["methods"][method]
            row = {"p95_ms": source["timing"]["p95_ms"], "captures": []}
            capture = row["captures"]
            at_cutoff = jitter["methods"][method].get("by_cutoff_hz", {}).get("20", {})
            row["settling_jitter_rms_mm"] = at_cutoff.get("settling", {}).get("rms_mm")
            for key in ("final_stack", "hem_median_lift_mm", "free_rollout_rmse_mm", "free_final_rmse_mm",
                        "peak_grasp_error_mm"):
                row[key] = source.get(key)
            if old:
                repeat = acquired["methods"][method]
                for i, run in enumerate(repeat["runs"]):
                    ordinary = read(path / f"audit-{method}-{i}.json")
                    capture.append(summarize_track(f"ordinary_{i + 1}", ordinary, hz, phase_windows) |
                                   {"final_stack": run.get("final_stack"), "peak_grasp_error_mm": run["grasp_error_mm"]})
                if method == "student":
                    capture.append(summarize_track("traced", refinement, hz, phase_windows))
                row["final_repetition_max_rmse_mm"] = repeat["final_rmse_pair_max_mm"]
                row["final_repetition_max_angle_deg"] = repeat["final_angle_pair_max_deg"]
                row["total_ms"] = sorted(run["total_ms"] for run in repeat["runs"])[len(repeat["runs"]) // 2]
                row["peak_grasp_error_mm"] = max(run["grasp_error_mm"] for run in repeat["runs"])
                row["final_stack"] = repeat["runs"][0].get("final_stack")
                row["free_final_rmse_mm"] = repeat["runs"][0]["final_rmse_to_nedo_first_mm"]
            else:
                row["total_ms"] = source["timing"]["total_ms"]
                capture.append(summarize_track("traced" if method == "student" else "ordinary_1", source, hz, phase_windows))
                if method == "student":
                    ordinary = {"ccd": refinement["ordinary_replay_ccd"],
                                "robot_contact_ccd": refinement.get("ordinary_replay_robot_ccd")}
                    capture.insert(0, summarize_track("ordinary_1", ordinary, hz, phase_windows))
            row["worst_path_fraction"] = min(item["penetration_free_path_fraction"] for item in capture)
            row["poses_and_paths_penetration_free"] = all(not (item["self_poses"] or item["robot_poses"]
                                                               or item["unsafe_union_paths"]) for item in capture)
            case_row["methods"][method] = row
        teacher = case_row["methods"]["teacher10"]
        student = case_row["methods"]["student"]
        case_row["line_p95_ratio_to_nedo"] = student["p95_ms"] / teacher["p95_ms"]
        case_row["line_penetration_free"] = (student["poses_and_paths_penetration_free"] and
                                             all(not value["unsafe_paths"] for value in case_row["internal_self"].values()))
        result["cases"][case] = case_row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit-prior", "probe-tshirt", "summary"))
    parser.add_argument("--suite", type=Path, default=STABILITY / "full-suite")
    parser.add_argument("--prior", type=Path, default=STABILITY / "multi/evaluation")
    parser.add_argument("--report", type=Path, default=STABILITY / "full-suite/summary.json")
    args = parser.parse_args()
    if args.phase == "audit-prior":
        audit_prior_traces(args.prior, args.suite)
    elif args.phase == "probe-tshirt":
        probe_tshirt_grasp(args.suite)
    else:
        save(args.report, summarize(args.suite, args.prior))


if __name__ == "__main__":
    main()
