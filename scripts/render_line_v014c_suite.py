"""Render NeDO and LiNE comparisons for the full v0.14C held-out suite."""

import argparse
import json
from pathlib import Path
from time import monotonic, sleep

from render_nedo_robot_compact import render as render_robot, write_gif
from render_public_cloth_comparison import render as render_cloth
from run_nedo_robot_skirt import SCENE as SKIRT
from run_nedo_robot_tshirt import SCENE as TSHIRT
from run_nedo_robot_tshirt_lift import CASE as TSHIRT_LIFT_CASE, SCENE as TSHIRT_LIFT


ROBOTS = {"robot-skirt": SKIRT, "robot-tshirt": TSHIRT}
CASES = tuple(ROBOTS) + ("diagonal_slide", "delayed_twist", "reopen_refold", "diffcloth-flag-cross", "diffcloth-flag-offset")
ROBOTS[TSHIRT_LIFT_CASE] = TSHIRT_LIFT


def wait_for_audit(path, seconds):
    deadline = monotonic() + seconds
    while True:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if "refinement_ccd" in record["methods"]["student"]:
                return
        except (OSError, ValueError, KeyError):
            pass
        if monotonic() >= deadline:
            raise RuntimeError(f"Timed out waiting for a five-update audit at {path}")
        sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES + (TSHIRT_LIFT_CASE,), default=CASES)
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait per case for persisted audit results")
    parser.add_argument("--label", default="LiNE v0.14C retrained / 5 updates")
    parser.add_argument("--simulation-only", action="store_true", help="Render synchronized physical time without GPU timing")
    args = parser.parse_args()
    for case in args.cases:
        folder = args.input / case
        output = folder / "gt_pred.mp4"
        gif = output.with_suffix(".gif")
        wait_for_audit(folder / "metrics.json", args.wait)
        if output.is_file() and gif.is_file():
            continue
        label = args.label
        if case in ROBOTS:
            render_robot(ROBOTS[case], folder, output, mixed=True, simulation_only=args.simulation_only,
                         labels_override={"teacher10": "NeDO / 10 + DAT", "student": label})
            temporary = folder / "gt_pred.tmp.gif"
            write_gif(output, temporary)
            temporary.replace(gif)
        else:
            render_cloth(folder, mixed=True, prediction_label=label)
        if not output.is_file() or not gif.is_file() or not output.stat().st_size or not gif.stat().st_size:
            raise RuntimeError(f"Expected comparison media for {case}")
        print(f"Rendered {case}", flush=True)


if __name__ == "__main__":
    main()
