"""Generate converged, contact-audited classical targets for v0.14C refinement."""

from hashlib import sha256
import json

import numpy as np
import torch

from build_line_v016_targets import EPISODES
from cloth_benchmark.newton_backend import replay
from evaluate_line_v015b import geometry
from robot_cloth_contact import audit_robot_contact
from run_nedo_robot_four_layer import audit_reference
from train_line_v014c import atomic_json
from train_line_v015a import DATA


OUTPUT = DATA.parents[2] / "line-v014c-refinement" / "references"


def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = (DATA / "dataset.json").read_bytes()
    rows = json.loads(manifest)["episodes"]
    selection = [next(r for r in rows if r["split"] == "validation" and r["stage"] == stage
                      and r["name"].endswith("00-01")) for stage in (1, 2, 3)]
    confirmation = [next(r for r in rows if r["split"] == "validation" and r["stage"] == stage
                         and r["name"].endswith("01-02")) for stage in (1, 2, 3)]
    train = [r for r in rows if r["name"] in EPISODES and r["split"] == "train"]
    config = {"dataset_sha256": sha256(manifest).hexdigest(), "solver": "Newton VBD",
              "iterations": 64, "substeps": 4, "check_iterations": 32, "check_substeps": 2,
              "convergence_mm": 1., "training": [r["name"] for r in train],
              "selection": [r["name"] for r in selection], "confirmation": [r["name"] for r in confirmation]}
    report_path = OUTPUT / "manifest.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {"config": config, "cases": {}}
    if report["config"] != config:
        raise ValueError("Reference protocol changed")
    initial = [next(row for row in train if row["stage"] == stage) for stage in (1, 2, 3)]
    remaining = [row for row in train if row not in initial]
    for row in initial + selection + remaining + confirmation:
        name = row["name"]
        if name in report["cases"] and (OUTPUT / f"{name}.npz").is_file():
            continue
        inputs, robot = geometry(DATA, row)
        steps = len(inputs["time_s"]) - 1
        _, positions = replay(inputs, "vbd", 64, 4, steps, capture=True)
        _, coarse = replay(inputs, "vbd", 32, 2, steps, capture=True)
        error = np.sqrt(np.square(positions.astype(np.float64) - coarse).sum(-1).mean(-1)) * 1000.
        valid = np.isfinite(error) & (error <= config["convergence_mm"])
        cloth = audit_reference(positions, inputs["rest"], inputs["faces"], inputs["edges"])
        body = audit_robot_contact(positions, inputs["faces"], inputs["edges"], robot, inputs["masks"])
        events = (cloth["pose_intersections_frames"] + cloth["unsafe_committed_frame_segments"] +
                  body["penetrating_frames"] + body["unsafe_frame_paths"])
        for frame in events:
            valid[max(0, frame - 1):min(len(valid), frame + 2)] = False
        pending = OUTPUT / f"{name}.tmp.npz"
        np.savez_compressed(pending, positions=positions, coarse=coarse, valid=valid)
        pending.replace(OUTPUT / f"{name}.npz")
        report["cases"][name] = {"split": row["split"], "stage": row["stage"], "steps": steps,
                                  "valid_frames": int(valid.sum()), "total_frames": len(valid),
                                  "convergence_p95_mm": float(np.quantile(error, .95)),
                                  "self_paths": len(cloth["unsafe_committed_frame_segments"]),
                                  "robot_paths": len(body["unsafe_frame_paths"])}
        atomic_json(report_path, report)
        print(name, report["cases"][name], flush=True)


if __name__ == "__main__":
    main()
