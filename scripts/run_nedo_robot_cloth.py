"""Drive NeDO GT and Student with the same measured MuJoCo gripper trajectory."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_nedo_acceleration import timing, trace
from check_nedo_fold import check
from nedo_acceleration import OUTPUT as CHECKPOINT_ROOT, FoldExperiment, load_policy


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "nedo-robot-demo"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_ROOT / "student.pt")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    path = args.output / "robot_motion.npz"
    with np.load(path) as motion:
        time, commands = motion["time_s"], motion["cloth_pin_m"]
        resolution, grips = int(motion["resolution"]), motion["grip_ids"].tolist()
    if commands.shape != (len(time), 2, 3) or not np.allclose(np.diff(time), 1 / 300):
        raise ValueError("Expected two gripper XYZ streams sampled at 300 Hz")
    if not np.isfinite(commands).all() or grips != sorted(grips):
        raise ValueError("Invalid grip trajectories or ordering")
    robot = json.loads((args.output / "robot_metrics.json").read_text(encoding="utf-8"))
    hold = 0.30 * robot["playback_scale"]
    positions = torch.tensor(commands, dtype=torch.float32)

    def target(rest, grip, pinned, t, duration, gap):
        pins = rest[pinned].clone()
        pins[grip[pinned]] = positions[round(t * 300)]
        return pins, 0.0

    exp = FoldExperiment(resolution, grips, target, float(time[-1] - hold), hold)
    policy = load_policy(args.checkpoint)
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    methods = ["fixed10", "warm6"]
    timer = args.output / "cloth_timing.json"
    if not timer.is_file():
        timing(exp, methods, policy, args.repeats, timer, digest)
    else:
        previous = json.loads(timer.read_text(encoding="utf-8"))
        if previous.get("checkpoint_sha256") != digest or previous["completed_repeats"] != args.repeats:
            raise ValueError("Existing timing data belongs to another checkpoint or repeat count")
    destination = args.output / "cloth"
    trace(exp, methods, policy, destination, digest)
    for method in methods:
        p = destination / method
        if not (p / "fold_ccd_summary.json").is_file():
            check(p, label_candidates=False)


if __name__ == "__main__":
    main()
