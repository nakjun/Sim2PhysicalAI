"""Audit fixed cloth primitives and distinguish grasps from virtual fold guides."""

import argparse
import json
from pathlib import Path

import numpy as np

from build_cloth_collision_probes import ipc, safe_segment
from build_nedo_endtoend import ROOT
from build_public_double_folds import OUTPUT
from run_nedo_robot_four_layer import write_json


def grasp_mask(data):
    phases = data["phase_names"][data["phase"]]
    grasp = np.zeros_like(data["pinned"], dtype=bool)
    first = np.isin(phases, ("first_fold", "first_hold"))
    second = np.isin(phases, ("second_fold", "second_hold"))
    grasp[first, data["grip_ids"][0]] = True
    grasp[np.ix_(second, data["grip_ids"][1:])] = True
    if np.any(grasp & ~data["pinned"]):
        raise ValueError("An active grasp is missing from the boundary mask")
    return grasp


def committed_guides(data):
    if "phase" not in data or "grip_ids" not in data:
        return data["pin_targets"]
    nominal = data["pin_targets"].copy()
    guides = data["pinned"] & ~grasp_mask(data)
    nominal[guides] = data["positions"][guides]
    return nominal


def fixed_geometry_audit(data, targets):
    edges, faces, rest, masks = (data[key] for key in ("edges", "faces", "rest", "pinned"))
    cache = {}
    broad = ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(max_iterations=10_000, conservative_rescaling=1.0)
    pose_hits, path_hits = [], []

    def submesh(mask):
        key = mask.tobytes()
        if key not in cache:
            keep = np.flatnonzero(mask)
            inverse = np.full(len(rest), -1, dtype=np.int32)
            inverse[keep] = np.arange(len(keep), dtype=np.int32)
            fixed_edges = edges[mask[edges].all(axis=1)]
            fixed_faces = faces[mask[faces].all(axis=1)]
            mesh = (ipc.CollisionMesh(rest[keep].astype(np.float64), inverse[fixed_edges], inverse[fixed_faces])
                    if len(fixed_edges) else None)
            cache[key] = keep, mesh
        return cache[key]

    for frame, mask in enumerate(masks):
        keep, mesh = submesh(mask)
        position = np.asfortranarray(targets[frame, keep], dtype=np.float64)
        if mesh is not None and ipc.has_intersections(mesh, position, broad):
            pose_hits.append(frame)
        if frame:
            keep, mesh = submesh(mask & masks[frame - 1])
            if mesh is not None and not safe_segment(mesh, targets[frame - 1, keep], targets[frame, keep], broad, ccd):
                path_hits.append(frame)
    return {"pose_hits": pose_hits, "paths_with_fixed_endpoints": path_hits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["diffcloth-flag-cross", "diffcloth-flag-offset",
                                                       "codim-sheet-cross", "codim-sheet-mesh-oblique"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ipc.set_logger_level(ipc.LoggerLevel.error)
    entries = json.loads((OUTPUT / "public-folds.json").read_text(encoding="utf-8"))["episodes"]
    index = {row["name"]: row for row in entries if row["eligible"]}
    report = {}
    for case in args.cases:
        with np.load(ROOT / index[case]["path"]) as raw:
            data = {key: raw[key] for key in raw.files}
        nominal, aligned = data["pin_targets"], committed_guides(data)
        grips = grasp_mask(data)
        np.testing.assert_array_equal(nominal[grips], aligned[grips])
        shift = np.linalg.norm(nominal - aligned, axis=-1)
        grip_error = np.linalg.norm(nominal[grips] - data["positions"][grips], axis=-1) * 1000
        row = {"nominal": fixed_geometry_audit(data, nominal), "committed_guides": fixed_geometry_audit(data, aligned),
               "changed_frames": int(np.count_nonzero(shift.max(1))),
               "peak_guide_shift_mm": float(shift.max() * 1000), "gt_actual_grip_error_mm": float(grip_error.max(initial=0))}
        report[case] = row
        print(case, "fixed poses before/after", len(row["nominal"]["pose_hits"]), len(row["committed_guides"]["pose_hits"]),
              "fixed-endpoint paths before/after", len(row["nominal"]["paths_with_fixed_endpoints"]),
              len(row["committed_guides"]["paths_with_fixed_endpoints"]), "grasp error mm", row["gt_actual_grip_error_mm"], flush=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
