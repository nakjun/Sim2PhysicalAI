"""Time the deterministic baseline, a refinement trial, and NeDO after training."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import sleep, monotonic

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import warp

from evaluate_line_v015b import geometry, measure_timings, nedo_baseline
from nedo_compact import load_optimizer
from run_nedo_fold import WEIGHTS
from train_line_refinement import DATA, OUTPUT
from train_line_v014c import atomic_json, load_episode, report_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True)
    args = parser.parse_args()
    deadline = monotonic() + 7200
    while True:
        status = json.loads((OUTPUT / "status.json").read_text())
        references = json.loads((OUTPUT / "references/manifest.json").read_text())
        resume_file = OUTPUT / "resume-check.json"
        resume = json.loads(resume_file.read_text()) if resume_file.is_file() else {}
        if (status["phase"] == "complete" and len(references["cases"]) == 15
                and resume.get("maximum_parameter_difference") == 0. and resume.get("rng_equal")):
            break
        if monotonic() > deadline or status["phase"] == "error":
            raise RuntimeError("Training/reference preparation did not complete")
        sleep(10)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    key, step = args.trial.rsplit("-", 1)
    checkpoint = OUTPUT / key / f"step-{step}.pt"
    before, line = load_optimizer(OUTPUT / "initial.pt"), load_optimizer(checkpoint)
    rows = [row for row in json.loads((DATA / "dataset.json").read_text())["episodes"]
            if row["name"] in references["config"]["selection"]]
    report = {"trial": args.trial, "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
              "nedo_sha256": sha256(WEIGHTS.read_bytes()).hexdigest(), "replays": 3,
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "warp": warp.__version__,
              "precision": "highest", "calls": {"before": 5, "line": 5, "nedo10": 10}, "cases": {}}
    folder = OUTPUT / "timings"
    folder.mkdir(exist_ok=True)
    for row in rows:
        report_status(OUTPUT, "evaluation", key, int(step), int(step), 29142, f"학습 종료 후 스텝 p95 3회 측정 · {row['name']}")
        inputs, _ = geometry(DATA, row)
        methods = {}
        for label, model in (("before", before), ("line", line), ("nedo10", None)):
            sim = nedo_baseline(inputs) if model is None else load_episode(DATA, row, model)[0]
            methods[label] = measure_timings(sim, model, 10 if model is None else 5)
        report["cases"][row["name"]] = methods
        atomic_json(folder / f"{args.trial}.json", report)
        print(row["name"], {name: result["p95_ms"] for name, result in methods.items()}, flush=True)
    report_status(OUTPUT, "complete", key, int(step), int(step), 29142,
                  "4조건 미세조정·반복 검증·대표 접촉 후보 속도 측정 완료 · 모델 채택은 보류")


if __name__ == "__main__":
    main()
