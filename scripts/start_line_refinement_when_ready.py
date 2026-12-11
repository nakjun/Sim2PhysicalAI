"""Start the guarded refinement once this run's replay and reference jobs finish."""

import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

ROOT = Path("outputs/line-v014c-refinement")


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def status(phase, message):
    temporary = ROOT / "status.tmp"
    temporary.write_text(json.dumps({"phase": phase, "variant": "준비", "total": 48, "checkpoint": 0,
                                     "parameters": 29142, "activity": [message]}, ensure_ascii=False), encoding="utf-8")
    temporary.replace(ROOT / "status.json")


def main():
    deadline = monotonic() + 7200
    while monotonic() < deadline:
        replay = read(ROOT / "reproducibility.json")
        reference = read(ROOT / "references/manifest.json")
        count = len(reference.get("cases", {}))
        config = reference.get("config", {})
        training = config.get("training", [])
        initial = [next((name for name in training if name.startswith(stage)), "")
                   for stage in ("hang-release", "handoff", "sequential-fold")]
        required = initial + config.get("selection", [])
        ready = len(required) == 6 and all(name in reference.get("cases", {}) for name in required)
        if len(replay) == 3 and ready:
            if any(case["max_difference_mm"] for case in replay.values()):
                raise RuntimeError("Reproducibility gate failed")
            break
        status("data", f"전체 재현성 {len(replay)}/3 조작 · 독립 물리 궤적·충돌 검사 {count}/15 완료 · 준비 후 A/B 미세조정 시작")
        sleep(10)
    else:
        raise RuntimeError("Preparation timeout; inspect the replay and reference generation jobs")
    subprocess.run([sys.executable, "-u", "scripts/train_line_refinement.py"],
                   env=os.environ | {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, check=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("error", str(error))
        raise
