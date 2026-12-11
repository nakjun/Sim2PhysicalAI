"""Audit a saved LiNE checkpoint on held-out controls without collecting GPU timing."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_nedo_mixed import CASES, body_motion, grade_case
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import archive
from nedo_compact import FiveUpdateCloth, LEARNED_REFINEMENTS, load_optimizer
from train_line_v014c import atomic_json
from train_nedo_startup import capture_rollout


def replay_case(case, source, output, network):
    directory = output / case
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "metrics.json").is_file():
        return
    original = source / case
    inputs = archive(original / "rollout.npz")
    capture = json.loads((original / "timing.json").read_text(encoding="utf-8"))
    if (sha256(inputs["rest"].tobytes() + inputs["faces"].tobytes()).hexdigest() != capture["mesh_sha256"] or
            sha256(inputs["targets"].tobytes() + inputs["masks"].tobytes()).hexdigest() != capture["control_sha256"]):
        raise ValueError(f"Held-out replay inputs do not match the audited reference for {case}")
    data = {key: value for key, value in inputs.items()
            if not key.endswith(("_positions", "_wall_s")) or key in ("teacher10_positions", "body_positions")}
    solver = FiveUpdateCloth(*(data[key] for key in ("rest", "faces", "targets", "masks")), network,
                             body_motion=body_motion(data), body_parts=data.get("body_parts"),
                             body_surface_contacts=capture.get("robot_contact", {}).get("surface_samples", False))
    data["student_positions"] = capture_rollout(solver, network, LEARNED_REFINEMENTS, capture_update=True)
    temporary = directory / "rollout.tmp.npz"
    np.savez_compressed(temporary, **data)
    temporary.replace(directory / "rollout.npz")
    capture.pop("warmup_steps", None)
    capture.pop("teacher_simulated_s_at_student_finish", None)
    capture["methods"] = {"teacher10": {}, "student": {}}
    capture["timing_measured"] = False
    atomic_json(directory / "capture.json", capture)
    grade_case(case, output, network, compare_audit_replay=True, capture_report="capture.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="Existing held-out capture with NeDO reference poses")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-step", required=True, type=int)
    parser.add_argument("--cases", required=True, nargs="+", choices=CASES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    reference = json.loads((args.reference / "setup.json").read_text(encoding="utf-8"))
    network = load_optimizer(args.checkpoint)
    setup = {"checkpoint_step": args.checkpoint_step, "timing_measured": False, "methods": {
        "teacher10": reference["methods"]["teacher10"],
        "student": {"parameters": sum(p.numel() for p in network.parameters()), "passes": LEARNED_REFINEMENTS,
                    "dat": False, "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest()}}}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "setup.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != setup:
        raise ValueError("This output already contains a different checkpoint comparison")
    atomic_json(manifest, setup)
    for case in args.cases:
        replay_case(case, args.reference, args.output, network)


if __name__ == "__main__":
    main()
