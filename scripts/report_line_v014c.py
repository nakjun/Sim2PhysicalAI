"""Collect the active v0.14C evaluations and plot the two series in the README."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "docs/benchmarks"
STABILITY = ROOT / "outputs/line-v014c/stability"
REPORT = BENCHMARKS / "line-v0.14c-current.json"
NECK = "robot-tshirt-neck-lift"
REPEATED = ("robot-square", "robot-dangle")
CASES = {"diagonal_slide": "Diagonal\nslide", "delayed_twist": "Delayed\ntwist", "reopen_refold": "Reopen /\nrefold",
         "diffcloth-flag-cross": "Flag\ncross", "diffcloth-flag-offset": "Flag\noffset", "robot-dangle": "Single-point\nhold",
         "robot-skirt": "Skirt\nlift", "robot-square": "Dual-arm\nfold", NECK: "T-shirt\nneck lift"}
METHODS = ("teacher10", "student")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def track_counts(self_audit, robot=None, worktop=None):
    """Count cross-domain failures once per stored pose or frame transition."""
    poses = set(self_audit["pose_intersections_frames"])
    paths = set(self_audit["unsafe_committed_frame_segments"])
    domains = {"self": {"poses": len(poses), "paths": len(paths), "first_pose": min(poses, default=None),
                        "first_path_end_frame": min(paths, default=None)}}
    for domain, audit in (("robot", robot), ("worktop", worktop)):
        if audit is None:
            continue
        poses.update(audit["penetrating_frames"])
        paths.update(audit["unsafe_frame_paths"])
        domains[domain] = {"poses": len(audit["penetrating_frames"]), "paths": len(audit["unsafe_frame_paths"]),
                           "first_pose": min(audit["penetrating_frames"], default=None),
                           "first_path_end_frame": min(audit["unsafe_frame_paths"], default=None),
                           "fixed_vertex_interior_poses": len(audit["fixed_vertex_interior_frames"]),
                           "free_vertex_interior_poses": len(audit["free_vertex_interior_frames"]),
                           "max_vertex_penetration_mm": audit["max_vertex_penetration_mm"]}
    return {"poses_checked": self_audit["poses_checked"], "paths_checked": self_audit["segments_checked"],
            "unsafe_poses": len(poses), "unsafe_paths": len(paths), "domains": domains}


def refinement_capture(refinement, traced):
    if traced:
        return track_counts(traced["ccd"], traced.get("robot_contact_ccd"))
    return track_counts(refinement["ordinary_replay_ccd"], refinement.get("ordinary_replay_robot_ccd"),
                        refinement.get("ordinary_replay_worktop_ccd"))


def read_repeated_runs(folder, key, count):
    runs = []
    captures = {}
    for i in range(count):
        latency = np.load(folder / f"timing-{key}-{i}.npy")
        runs.append({"p50_ms": float(np.median(latency)), "p95_ms": float(np.quantile(latency, .95)),
                     "total_ms": float(latency.sum())})
        audit = read(folder / f"audit-{key}-{i}.json")
        captures[f"ordinary_{i + 1}"] = track_counts(audit["ccd"], audit["robot_contact_ccd"])
    return runs, captures


def motion_rows(folder, repeated, metrics):
    with np.load(folder / ("input.npz" if repeated else "rollout.npz")) as data:
        free = ~data["masks"]
    with np.load(folder / "rollout.npz") as data:
        teacher, student = (data[k + "_positions"] for k in METHODS)
        teacher_wall, student_wall = (data[k + "_wall_s"] for k in METHODS)
        frame = np.searchsorted(teacher_wall, student_wall[-1], side="right") - 1
        teacher_simulated_s = float(data["time_s"][frame])
    error = np.square(student.astype(np.float64) - teacher).sum(axis=-1)
    rows = {}
    for key in METHODS:
        source = metrics["methods"][key]
        row = {k: source[k] for k in ("table_clearance", "grip_lift_mm", "grip_pull_mm", "grasp_engagement_gap_mm",
                                      "center_lift_mm", "hem_median_lift_mm", "final_stack", "peak_swing_offset_mm",
                                      "tail_swing_rms_mm", "peak_grasp_error_mm") if k in source}
        row["jitter"] = metrics["jitter"]["methods"][key]
        row["rollout_rmse_to_nedo_mm"] = 0. if key == "teacher10" else float(1000 * np.sqrt(error[free].mean()))
        row["final_rmse_to_nedo_mm"] = 0. if key == "teacher10" else float(1000 * np.sqrt(error[-1, free[-1]].mean()))
        rows[key] = row
    return rows, teacher_simulated_s


def collect(stability):
    checkpoint = sha256((stability / "multi/selected.pt").read_bytes()).hexdigest()
    suite = stability / "full-suite"
    pickup = stability / "tshirt-neck-lift-final"
    setup = read(suite / "setup.json")
    if setup != read(pickup / "setup.json") or setup["methods"]["student"]["checkpoint_sha256"] != checkpoint:
        raise ValueError("The saved evaluations and selected model do not share the same setup")
    result = {"setup": setup, "scene_order": list(CASES), "cases": {}}
    for case in CASES:
        repeated = case in REPEATED
        folder = (stability / "multi/evaluation" if repeated else pickup if case == NECK else suite) / case
        metrics = read(folder / "metrics.json")
        repeatability = read(folder / "repeatability.json") if repeated else None
        input_record = read(folder / "input.json") if repeated else metrics
        trace = read(suite / case / "prior-trace-audit.json") if repeated else None
        refinement = trace if repeated else metrics["methods"]["student"]["refinement_ccd"]
        if repeated:
            if (input_record["checkpoint_sha256"] != checkpoint or
                    input_record["nedo_sha256"] != setup["methods"]["teacher10"]["checkpoint_sha256"] or
                    input_record["gpu"] != setup["gpu"]):
                raise ValueError(f"Captured setup differs for {case}")
        else:
            for key in METHODS:
                if metrics["methods"][key]["checkpoint_sha256"] != setup["methods"][key]["checkpoint_sha256"]:
                    raise ValueError(f"Captured checkpoint differs for {case} / {key}")
        case_row = {k: input_record[k] for k in ("vertices", "physics_steps", "mesh_sha256", "control_sha256")}
        case_row.update(motion_source="ordinary_1" if repeated else "student_traced_and_teacher_ordinary",
                        robot_contact=input_record.get("robot_contact"), lift=input_record.get("lift"), methods={})
        case_row["simulated_seconds"] = case_row["physics_steps"] / 300
        case_row["internal_self"] = {phase: {"checked": refinement[phase]["accepted_paths_checked"],
                                           "unsafe": len(refinement[phase]["unsafe_accepted_paths"])}
                                     for phase in ("initialization", "updates")}
        case_row["line_ordinary_to_traced_final_rmse_mm"] = (
            repeatability["traced_student"]["final_delta_to_first_mm"] if repeated
            else refinement["ordinary_to_traced_final_rmse_mm"])
        motions, case_row["nedo_simulated_s_at_line_finish"] = motion_rows(folder, repeated, metrics)
        case_row["jitter_windows_s"] = trace["phase_windows_s"] if repeated else metrics["jitter"]["windows_s"]
        for key in METHODS:
            source = metrics["methods"][key]
            motion = motions[key]
            if repeated:
                repeats = repeatability["methods"][key]
                runs, captures = read_repeated_runs(folder, key, len(repeats["runs"]))
                if key == "student":
                    captures["traced"] = refinement_capture(refinement, trace)
                motion.update({k: repeats[k] for k in ("final_rmse_pair_max_mm", "final_angle_pair_max_deg")})
                motion["peak_grasp_error_mm"] = max(r["grasp_error_mm"] for r in repeats["runs"])
                motion.update({k: repeats["runs"][0][k] for k in ("final_stack", "table_clearance", "peak_swing_offset_mm",
                                                                  "tail_swing_rms_mm") if k in repeats["runs"][0]})
            else:
                runs = source["timing"]["runs"]
                primary = track_counts(source["ccd"], source.get("robot_contact_ccd"), source.get("worktop_ccd"))
                captures = ({"ordinary_1": refinement_capture(refinement, None), "traced": primary} if key == "student"
                            else {"ordinary_1": primary})
            for capture in captures.values():
                if (capture["paths_checked"] != case_row["physics_steps"] or
                        capture["poses_checked"] != case_row["physics_steps"] + 1):
                    raise ValueError(f"Incomplete IPC result for {case} / {key}")
            timing = {metric: median(r[metric] for r in runs) for metric in ("p50_ms", "p95_ms", "total_ms")}
            timing.update(runs=runs, realtime_factor=case_row["simulated_seconds"] / (timing["total_ms"] / 1000))
            unsafe = max(capture["unsafe_paths"] for capture in captures.values())
            case_row["methods"][key] = {"timing": timing, "motion": motion, "ipc_captures": captures,
                                        "max_unsafe_paths": unsafe, "safe_path_fraction": 1 - unsafe / case_row["physics_steps"],
                                        "zero_committed_crossings": all(not (c["unsafe_poses"] or c["unsafe_paths"])
                                                                       for c in captures.values())}
        teacher, student = (case_row["methods"][key] for key in METHODS)
        case_row["line_p95_ratio"] = student["timing"]["p95_ms"] / teacher["timing"]["p95_ms"]
        case_row["line_zero_crossings"] = (student["zero_committed_crossings"] and
                                           all(not item["unsafe"] for item in case_row["internal_self"].values()))
        result["cases"][case] = case_row
    stability_report = read(BENCHMARKS / "line-v0.14c-stability.json")
    result["dangle_separate_process"] = stability_report["separate_process_dangle"]
    return result


def plot(report, output, *, unsafe=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.edgecolor": "#8591A0", "text.color": "#142132",
                         "axes.labelcolor": "#142132", "xtick.color": "#263748", "ytick.color": "#263748"})
    fig, axis = plt.subplots(figsize=(10.4, 3.85), layout="constrained")
    series = [("teacher10", "NeDO 10 + DAT", "#657386", "s", "--"),
              ("student", "LiNE 5", "#146A85" if not unsafe else "#B04226", "o", "-")]
    cases = report["cases"]
    for key, label, color, marker, line in series:
        if unsafe:
            values = [100 * (1 - cases[case]["methods"][key]["safe_path_fraction"]) for case in CASES]
        else:
            values = [cases[case]["methods"][key]["timing"]["p95_ms"] for case in CASES]
        axis.plot(range(len(CASES)), values, label=label, color=color, marker=marker, linestyle=line,
                  linewidth=2, markersize=6, markerfacecolor="white" if key == "teacher10" else color, zorder=3)
    axis.set_xticks(range(len(CASES)), CASES.values())
    axis.grid(axis="y", linewidth=.8, color="#DBE2E8")
    axis.set_axisbelow(True)
    axis.margins(x=.035)
    axis.tick_params(axis="x", length=0, pad=8)
    if unsafe:
        axis.set(ylim=(-5, 106), ylabel="Unsafe frame paths")
        axis.yaxis.set_major_formatter(PercentFormatter(100))
    else:
        axis.set(ylim=(0, 40), ylabel="Step latency p95 (ms)")
    axis.legend(loc="upper left", frameon=False, ncols=2)
    fig.savefig(output, dpi=185, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stability", type=Path, default=STABILITY)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate the graphs from the recorded JSON")
    args = parser.parse_args()
    if args.plot_only:
        report = read(args.report)
    else:
        report = collect(args.stability)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    assets = ROOT / "docs/assets"
    plot(report, assets / "v0.14c-step-p95.png")
    plot(report, assets / "v0.14c-unsafe-paths.png", unsafe=True)


if __name__ == "__main__":
    main()
