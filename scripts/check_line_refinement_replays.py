"""Check complete repeated replays, including independent Python processes."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path("outputs/line-v014c-refinement")


def main():
    env = os.environ | {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    results = {}
    for stage in ("sequential-fold", "hang-release", "handoff"):
        case = f"{stage}-validation-00-00"
        folder = ROOT / f"repro-{stage}"
        same = folder / "same-process"
        directories = [(same, 5)] + [(folder / f"process-{i}", 1) for i in range(5)]
        baseline = None
        differences = {}
        for local, repeats in directories:
            summary = local / "summary.json"
            if not summary.is_file() or len(json.loads(summary.read_text())["replays"]) != repeats * 2:
                with (ROOT / "reproduction.log").open("a") as log:
                    subprocess.run([sys.executable, "-u", "scripts/check_line_reproducibility.py",
                                    "--output", str(local), "--case", case, "--replays", str(repeats),
                                    "--ordered", "--deterministic-torch"], env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
            for trace in sorted(local.glob("*.npz")):
                positions = np.load(trace)["positions"]
                if baseline is None:
                    baseline = positions
                delta = positions.astype(np.float64) - baseline
                differences[str(trace.relative_to(folder))] = float(np.linalg.norm(delta, axis=-1).max() * 1000.)
        results[case] = {"max_difference_mm": max(differences.values()), "replays": differences}
        (ROOT / "reproducibility.json").write_text(json.dumps(results, indent=2))
        print(case, results[case]["max_difference_mm"], flush=True)
        if any(differences.values()):
            raise RuntimeError(f"Replay discrepancy: {case}")


if __name__ == "__main__":
    main()
