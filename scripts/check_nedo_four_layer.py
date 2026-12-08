"""Audit static meshes, exported frame paths, and accepted solver updates with IPC."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_nedo_fold import ipc
from run_nedo_robot_demo import support_clearance
from run_nedo_robot_four_layer import CCD_LIMIT, METHODS, OUTPUT, audit_reference, write_json


def audit_updates(folder, mesh):
    broad = ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(max_iterations=CCD_LIMIT, conservative_rescaling=1.0)

    def unsafe(start, end):
        return not ipc.is_step_collision_free(mesh, start, end, 0.0, broad, ccd)

    checked, truncated = 0, 0
    accepted_hits, raw_hits, planned_hits = [], [], []
    files = sorted(folder.glob("trace-*.npz"))
    for file in files:
        with np.load(file) as data:
            fields = (data[key] for key in ("frame", "iteration", "current", "raw_proposal", "proposed", "accepted"))
            for frame, iteration, start, raw, planned, accepted in zip(*fields):
                hit_raw = unsafe(start, raw)
                hit_planned = hit_raw if np.array_equal(raw, planned) else unsafe(start, planned)
                hit_accepted = hit_planned if np.array_equal(planned, accepted) else unsafe(start, accepted)
                item = [int(frame), int(iteration)]
                if hit_raw:
                    raw_hits.append(item)
                if hit_planned:
                    planned_hits.append(item)
                if hit_accepted:
                    accepted_hits.append(item)
                truncated += int((np.square(planned - accepted).sum(axis=1) > 1e-10).any())
                checked += 1
        if int(file.stem.split("-")[1]) % 600 == 0:
            print(f"{folder.name}: {checked} IPC-checked solver updates", flush=True)
    if not files:
        return {"iterations_including_inertial_checked": 0}
    return {"iterations_including_inertial_checked": checked, "unsafe_raw_proposals": raw_hits,
            "unsafe_scale_limited_proposals": planned_hits, "unsafe_accepted_updates": accepted_hits,
            "dat_truncated_updates_over_0_01_mm": truncated}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    args = parser.parse_args()
    fixture = json.loads((args.output / "robot_metrics.json").read_text(encoding="utf-8"))
    audits = {}
    for method in args.methods:
        folder = args.output / method
        with np.load(folder / "fold_trajectory.npz") as data:
            positions, rest, faces, edges = (data[key] for key in ("positions", "rest", "faces", "edges"))
        result = audit_reference(positions, rest, faces, edges)
        result["checker"] = "IPC Toolkit 1.6.1, SweepAndPrune and TightInclusionCCD, min_distance=0 m"
        result["table_clearance"] = support_clearance({"positions": positions}, fixture)
        write_json(folder / "frame_audit.json", result)
        print(method, {k: len(v) if isinstance(v, list) else v for k, v in result.items()}, flush=True)
        audits[method] = result, ipc.CollisionMesh(rest, edges.astype(np.int32), faces.astype(np.int32))
    for method, (result, mesh) in audits.items():
        folder = args.output / method
        rollout = json.loads((folder / "cloth_metrics.json").read_text(encoding="utf-8"))
        updates = audit_updates(folder, mesh) if rollout["timed_with_trace"] else {"iterations_including_inertial_checked": 0}
        result.update(updates)
        write_json(folder / "ccd_metrics.json", result)
        print(method, {k: len(v) if isinstance(v, list) else v for k, v in updates.items()}, flush=True)


if __name__ == "__main__":
    main()
