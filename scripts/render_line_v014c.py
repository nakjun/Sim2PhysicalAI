"""Render the two LiNE v0.14C robot comparisons from stored audited replays."""

import argparse
import json
from pathlib import Path

import numpy as np

from build_line_v014c_robot import OUTPUT
from render_nedo_robot_compact import render, write_gif
from run_nedo_robot_dangle import SCENE as DANGLE
from run_nedo_robot_four_layer import OUTPUT as SQUARE
from train_line_v014c import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT / "evaluation")
    args = parser.parse_args()
    status_file = args.input.parent / "status.json"
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {}
    atomic_json(status_file, status | {"phase": "rendering", "activity": ["두 보류 조작의 비교 GIF 생성 중"]})
    label = "LiNE v0.14C retrained / 5 updates" if (args.input.parent / "search.json").is_file() else "LiNE v0.14C / 5 updates"
    for key, scene in (("robot-dangle", DANGLE), ("robot-square", SQUARE)):
        result = args.input / key
        mp4 = result / "gt_pred.mp4"
        audit = json.loads((result / "repeatability.json").read_text(encoding="utf-8"))
        terminal = {solver: [(np.load(result / f"capture-{solver}-{i}.npy", mmap_mode="r")[-1].copy(), run)
                              for i, run in enumerate(method["runs"])] for solver, method in audit["methods"].items()}
        render(scene, result, mp4, mixed=True,
               labels_override={"teacher10": "NeDO / 10 + DAT", "student": label},
               final_replays=terminal)
        temporary = result / "gt_pred.tmp.gif"
        write_gif(mp4, temporary)
        temporary.replace(result / "gt_pred.gif")
    atomic_json(status_file, status | {"phase": "complete", "activity": ["두 보류 조작의 반복 평가와 GIF 저장 완료"]})


if __name__ == "__main__":
    main()
