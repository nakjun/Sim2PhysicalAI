"""Resume the saved eleventh update in isolation and compare the twelfth weights."""

import json
import os
from shutil import copy2
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from train_line_refinement import DATA, OUTPUT, train
from train_line_v014c import atomic_json, report_status


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    key = "A-lr1e-06"
    local = OUTPUT / "resume-verification"
    folder = local / key
    folder.mkdir(parents=True, exist_ok=True)
    (local / "references").mkdir(exist_ok=True)
    copy2(OUTPUT / "initial.pt", local / "initial.pt")
    for name in ("initial.pt", "pool-000.pt"):
        copy2(OUTPUT / key / name, folder / name)
    copy2(OUTPUT / key / "resume-previous.pt", folder / "resume.pt")
    assert torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)["step"] == 11
    reference = json.loads((OUTPUT / "references/manifest.json").read_text())["config"]
    rows = json.loads((DATA / "dataset.json").read_text())["episodes"]
    training = [row for row in rows if row["name"] in reference["training"]]
    validation = [row for row in rows if row["name"] in reference["selection"]]
    pool = torch.load(folder / "pool-000.pt", map_location="cpu", weights_only=True)
    for item in pool:
        copy2(OUTPUT / "references" / f"{item['name']}.npz", local / "references" / f"{item['name']}.npz")
    # Reuse only the genuine checkpoint-keyed validation cache. Validation itself
    # was performed separately; this test checks the resumed optimizer update.
    cache = local / "validation" / f"{key}-0012"
    cache.mkdir(parents=True, exist_ok=True)
    copy2(OUTPUT / "validation" / f"{key}-0012" / "summary.json", cache / "summary.json")
    baseline = json.loads((OUTPUT / "validation/baseline/summary.json").read_text())["cases"]
    args = SimpleNamespace(output=local, updates=12, horizon=8, accumulate=4, seed=1137)
    report_status(OUTPUT, "validation", key, 12, 12, 29142, "별도 폴더에서 11→12번째 업데이트 복원 일치 검사")
    cache_mismatch = None
    try:
        train(args, "A", 1e-6, training, validation, baseline)
    except ValueError as error:
        if str(error) != "Validation checkpoint or protocol changed":
            raise
        cache_mismatch = str(error)
    expected = torch.load(OUTPUT / key / "resume.pt", map_location="cpu", weights_only=True)
    actual = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    differences = {name: float((value - actual["network"][name]).abs().max()) for name, value in expected["network"].items()}
    result = {"source_update": 11, "resumed_update": actual["step"], "maximum_parameter_difference": max(differences.values()),
              "cumulative_loss_difference": abs(expected["cumulative_loss"] - actual["cumulative_loss"]),
              "rng_equal": expected["rng"] == actual["rng"], "validation_cache_mismatch": cache_mismatch}
    atomic_json(OUTPUT / "resume-check.json", result)
    if result["maximum_parameter_difference"] or not result["rng_equal"] or result["resumed_update"] != 12:
        raise RuntimeError(f"Resume mismatch: {result}")
    report_status(OUTPUT, "complete", "B-lr3e-07", 12, 12, 29142,
                  "4조건 48업데이트 검증 완료 · 11→12 업데이트 복원 가중치·샘플러 일치 · 속도 계측 대기")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        report_status(OUTPUT, "error", "resume-check", 12, 12, 29142, str(error))
        raise
