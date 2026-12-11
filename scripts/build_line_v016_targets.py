"""Generate audited classical-physics training targets from LiNE's training split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluate_line_v015b import geometry, SUBSTEPS
from cloth_benchmark.newton_backend import replay
from nedo_compact import ROOT
from robot_cloth_contact import audit_robot_contact
from run_nedo_robot_four_layer import audit_reference
from train_line_v014c import atomic_json
from train_line_v015a import DATA


OUTPUT = ROOT / "outputs/line-v016"
ITERATIONS = 24
EPISODES = ("hang-release-train-00-00", "handoff-train-00-00", "sequential-fold-train-00-02",
            "hang-release-train-03-06", "handoff-train-02-04", "sequential-fold-train-01-04",
            "hang-release-train-02-04", "handoff-train-03-06", "sequential-fold-train-03-06")


def generate(data, output, names=EPISODES):
    manifest = data / "dataset.json"
    episodes = json.loads(manifest.read_text(encoding="utf-8"))["episodes"]
    train = {row["name"]: row for row in episodes if row["split"] == "train"}
    output.mkdir(parents=True, exist_ok=True)
    config = {"solver": "Newton VBD", "iterations": ITERATIONS, "substeps": SUBSTEPS,
              "dataset_sha256": sha256(manifest.read_bytes()).hexdigest(), "episodes": list(names)}
    report = output / "manifest.json"
    if report.is_file():
        summary = json.loads(report.read_text(encoding="utf-8"))
        if summary["config"] != config:
            raise ValueError("Cached physical targets have a different dataset or solver configuration")
    else:
        summary = {"config": config, "results": {}}
    for name in names:
        target = output / f"{name}.npz"
        if target.is_file() and name in summary["results"]:
            continue
        started = perf_counter()
        inputs, robot = geometry(data, train[name])
        steps = len(inputs["time_s"]) - 1
        _, positions = replay(inputs, "vbd", ITERATIONS, SUBSTEPS, steps, capture=True)
        self_ccd = audit_reference(positions, inputs["rest"], inputs["faces"], inputs["edges"])
        robot_ccd = audit_robot_contact(positions, inputs["faces"], inputs["edges"], robot, inputs["masks"])
        self_events = self_ccd["unsafe_committed_frame_segments"] + self_ccd["pose_intersections_frames"]
        robot_events = robot_ccd["unsafe_frame_paths"] + robot_ccd["penetrating_frames"]
        clean_through = min(self_events + robot_events + [steps + 1]) - 1
        pending = target.with_suffix(".tmp.npz")
        np.savez_compressed(pending, positions=positions[:clean_through + 1])
        pending.replace(target)
        summary["results"][name] = {"clean_through": clean_through, "steps": steps,
                                    "self_first": min(self_events, default=None),
                                    "robot_first": min(robot_events, default=None)}
        atomic_json(report, summary)
        print(f"{name}: {clean_through}/{steps} clean steps ({perf_counter() - started:.0f} s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT / "physical-targets")
    parser.add_argument("--episodes", nargs="+", default=EPISODES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    generate(args.data, args.output, args.episodes)


if __name__ == "__main__":
    main()
