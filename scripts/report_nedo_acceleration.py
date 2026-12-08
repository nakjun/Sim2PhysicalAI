"""Summarize end-to-end NeDO acceleration experiments and render their rollouts."""

import argparse
from pathlib import Path
import statistics

import numpy as np

from benchmark_nedo_acceleration import SUITES, reference_trajectory
from build_nedo_contact_dataset import read_json, write_json
from nedo_acceleration import METHODS, OUTPUT


CCD_FIELDS = ("pose_intersections_frames", "unsafe_accepted_iteration_traces", "unsafe_committed_frame_segments")
HEADINGS = {"adaptive": "PRED / Learned early exit", "warm6": "PRED / Warm-start Student",
            "rule": "PRED / Rule-based early exit", "fixed4": "PRED / NeDO 4 iterations",
            "fixed6": "PRED / NeDO 6 iterations", "fixed8": "PRED / NeDO 8 iterations"}


def median_rows(rows):
    keys = ("p50_ms", "p95_ms", "total_ms", "mean_iterations")
    return {key: statistics.median(row[key] for row in rows) for key in keys} | {"runs": len(rows)}


def trajectory_error_mm(teacher, prediction):
    with np.load(teacher / "fold_trajectory.npz") as gt, np.load(prediction / "fold_trajectory.npz") as pred:
        for key in ("time_s", "pinned", "rest", "faces", "pin_targets"):
            np.testing.assert_array_equal(gt[key], pred[key])
        free = ~gt["pinned"]
        delta = (gt["positions"] - pred["positions"])[:, free].astype(np.float64)
        rmse = 1000 * np.sqrt(np.square(delta).sum(axis=2).mean(axis=1))
    return {"mean": float(rmse.mean()), "p95": float(np.percentile(rmse, 95)), "final": float(rmse[-1])}


def case_metrics(case, spec, method, output, timing, probe):
    teacher = reference_trajectory(output, case)
    prediction = output / "traces" / case / method
    rmse = trajectory_error_mm(teacher, prediction)
    paired = timing["runs"]
    baseline = median_rows(paired["fixed10"])
    result = median_rows(paired[method])
    speedup = 1 - result["p95_ms"] / baseline["p95_ms"]
    classical = read_json(teacher / "fold_ccd_summary.json")
    ccd = read_json(prediction / "fold_ccd_summary.json")
    rollout = read_json(prediction / "rollout.json")
    if timing.get("checkpoint_sha256") != rollout.get("checkpoint_sha256"):
        raise ValueError(f"Timing and CCD trace use different checkpoints for {case}/{method}")
    reference_record = teacher / "rollout.json"
    if reference_record.is_file():
        reference_rollout = read_json(reference_record)
        teacher_pin = reference_rollout["final_pin_error_mm"]
        teacher_max_pin = reference_rollout["max_pin_error_mm"]
    else:
        teacher_pin = read_json(teacher / "fold_summary.json")["final_max_pin_error_mm"]
        teacher_max_pin = None
    gt_ccd_counts = {key: len(classical[key]) for key in CCD_FIELDS}
    ccd_counts = {key: len(ccd[key]) for key in CCD_FIELDS}
    contact_equal = (probe["shared_dat_safe_on_hazardous"] >= probe["recorded_teacher_safe_on_hazardous"]
                     and probe["new_crossings_on_safe"] == 0
                     and all(ccd_counts[key] <= gt_ccd_counts[key] for key in CCD_FIELDS))
    pin_ok = rollout["final_pin_error_mm"] <= 0.02
    return {"spec": spec, "method": method, "gt_timing": baseline, "pred_timing": result,
            "checkpoint_sha256": timing.get("checkpoint_sha256"),
            "paired_fixed6_timing": median_rows(paired["fixed6"]) if "fixed6" in paired else None,
            "p95_reduction": speedup, "collision_equal": contact_equal, "pin_completed": pin_ok,
            "passes": speedup >= 0.20 and contact_equal and pin_ok and not any(ccd_counts.values()),
            "common_proposal_audit": probe, "gt_ccd": gt_ccd_counts, "pred_ccd": ccd_counts,
            "pred_unsafe_proposals": len(ccd["unsafe_scale_limited_proposal_traces"]),
            "gt_final_pin_error_mm": teacher_pin, "pred_final_pin_error_mm": rollout["final_pin_error_mm"],
            "gt_max_pin_error_mm": teacher_max_pin, "pred_max_pin_error_mm": rollout["max_pin_error_mm"],
            "free_vertex_rmse_mm": rmse,
            "iteration_counts": rollout["iterations"],
            "iteration_histogram": {int(k): rollout["iterations"].count(k) for k in set(rollout["iterations"])}}


def videos(output, report, methods):
    from render_nedo_student_comparisons import join_videos, render_case

    for method in methods:
        clips = []
        for case, result in report[method].items():
            gt = reference_trajectory(output, case)
            pred = output / "traces" / case / method
            root = output / "videos" / method
            destination = root / case
            clip = destination / "gt_pred.mp4"
            if not clip.is_file():
                overlay = result | {"prediction_title": HEADINGS[method],
                                    "timing": (result["gt_timing"]["p95_ms"], result["pred_timing"]["p95_ms"]),
                                    "pred_projection": {"decision_frames": {"student": [], "teacher": [], "held": []}}}
                render_case(gt, pred, overlay, output_dir=destination)
            clips.append(clip)
        join_videos(root, clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--suite", choices=SUITES, default="original")
    parser.add_argument("--render", nargs="*", choices=HEADINGS, default=[])
    parser.add_argument("--methods", nargs="+", choices=HEADINGS, default=[m for m in METHODS if m != "fixed10"])
    args = parser.parse_args()
    cases = SUITES[args.suite]
    probe = read_json(args.output / "shared_dat_probe.json")
    report = {method: {} for method in args.methods}
    for method in args.methods:
        group = "fixed" if method.startswith("fixed") else "learned"
        for case, spec in cases.items():
            timings = read_json(args.output / "timing" / group / f"{case}.json")
            result = case_metrics(case, spec, method, args.output, timings, probe[case])
            report[method][case] = result
            print(f"{method:9s} {case:15s} {result['gt_timing']['p95_ms']:6.2f} -> "
                  f"{result['pred_timing']['p95_ms']:6.2f} ms, {result['p95_reduction']:+.1%}, "
                  f"CCD {result['pred_ccd']}, final RMSE {result['free_vertex_rmse_mm']['final']:.2f} mm", flush=True)
    repeats = {}
    for case in cases:
        trace_root = args.output / "traces" / case
        repeat = trace_root / "fixed10"
        original = reference_trajectory(args.output, case)
        if original != repeat and (repeat / "rollout.json").is_file():
            repeats[case] = {"fixed10_repeat_vs_archived_mm": trajectory_error_mm(original, repeat)}
            if (trace_root / "warm6" / "rollout.json").is_file():
                repeats[case]["warm6_vs_fixed10_repeat_mm"] = trajectory_error_mm(repeat, trace_root / "warm6")
    write_json(args.output / "results.json", {"suite": args.suite, "p95_reduction_required": 0.20,
                                                "final_pin_tolerance_mm": 0.02,
                                                "reference_repeats": repeats,
                                                "cases": report,
                                                "passes_all": {name: all(e["passes"] for e in values.values())
                                                               for name, values in report.items()}})
    if args.render:
        videos(args.output, report, args.render)


if __name__ == "__main__":
    main()
