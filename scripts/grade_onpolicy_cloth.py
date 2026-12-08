"""Report whether collision, speed, and measured fold targets meet the NeDO baseline."""

import argparse
import json
from pathlib import Path

from mine_cloth_failures import DESTINATION
from run_nedo_robot_four_layer import write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verdict(before, after, shape, ratio, contact, pin):
    safe = contact[0] == 0 and contact[1] == 0
    speedy = ratio <= .80
    return {"unsafe_before": before, "unsafe_after": after, "intersecting_after": contact[0], "path_safe": safe,
            "shape_rmse_before_mm": shape[0], "shape_rmse_after_mm": shape[1], "p95_ratio_to_nedo10": ratio,
            "speed_target": speedy, "completion_checks": pin,
            "passes_measured_targets": safe and speedy and all(pin.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--guide-audit", type=Path)
    args = parser.parse_args()
    public = read_json(args.output / "comparison" / "metrics.json")
    legacy = {label: read_json(args.output / "regression" / label / "evaluation.json") for label in ("before", "after")}
    audit_path = args.guide_audit or args.output / "guide_audit.json"
    audited_guides = read_json(audit_path) if audit_path.is_file() else {}
    cases = {}
    for key, group in public["cases"].items():
        before, after = group["before"], group["after"]
        completion = {"exact_prescribed_pins": after["prescribed_pin_peak_error_mm"] == 0}
        if "final_stack" in after:
            stack = after["final_stack"]
            completion["final_four_layers"] = stack["reference_overlap_rays"] >= 20 and stack["match_ratio"] >= .86
        cases[key] = verdict(before["unsafe_frame_paths"], after["unsafe_frame_paths"],
                             (before["free_rmse_mm"], after["free_rmse_mm"]), after["p95_ratio_to_nedo10"],
                             (after["intersecting_poses"], after["unsafe_frame_paths"]), completion)
        if key in audited_guides:
            policy = "committed_guides" if public.get("virtual_guide_policy") == "teacher_committed" else "nominal"
            fixed = audited_guides[key][policy]
            cases[key]["impossible_exact_pin_poses"] = len(fixed["pose_hits"])
            cases[key]["impossible_fixed_endpoint_paths"] = len(fixed["paths_with_fixed_endpoints"])
    for key, after in legacy["after"].items():
        before = legacy["before"][key]
        completion = {}
        if "stack" in after:
            completion["robot_final_four_layers"] = (after["stack"]["probes_with_four_distinct_material_layers"]
                                                       == after["stack"]["probe_count"])
        cases[key] = verdict(before["unsafe_swept_steps"], after["unsafe_swept_steps"],
                             (before["free_vertex_rollout_rmse_mm"], after["free_vertex_rollout_rmse_mm"]),
                             after["p95_ratio_to_previously_measured_nedo10"],
                             (after["crossing_poses"], after["unsafe_swept_steps"]), completion)
    report = {"all_measured_targets_pass": all(case["passes_measured_targets"] for case in cases.values()),
              "zero_unsafe_path_cases": sum(case["path_safe"] for case in cases.values()), "cases": cases}
    write_json(args.output / "nedo_grade.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
