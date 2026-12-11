"""Publish compact refinement evidence without checking trained weights into Git."""

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/line-v014c-refinement"


def main():
    source = ROOT / "outputs/line-v014c/stability/multi/selected.pt"
    dataset = ROOT / "outputs/line-v014c/stability/data-draped/dataset.json"
    report = {"source_sha256": sha256(source.read_bytes()).hexdigest(),
              "dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
              "calls_per_step": 5, "parameters": 29142, "adopted": False}
    for key, name in {"reproducibility": "reproducibility.json", "runtime_checks": "runtime-check.json",
                      "configuration": "config.json", "reference": "references/manifest.json",
                      "search": "search.json", "before_short_replay": "repro-before/summary.json"}.items():
        path = RUN / name
        if path.is_file():
            report[key] = json.loads(path.read_text(encoding="utf-8"))
    report["inputs"] = {}
    for row in json.loads(dataset.read_text())["episodes"]:
        if row["name"] in report.get("reproducibility", {}):
            report["inputs"][row["name"]] = {field: sha256((dataset.parent / row[field]).read_bytes()).hexdigest()
                                             for field in ("episode", "colliders")}
    log = RUN / "train.jsonl"
    trials = {}
    if log.is_file():
        for line in log.read_text().splitlines():
            row = json.loads(line)
            entry = trials.setdefault(row["variant"], {"updates": 0, "episodes": set(), "rejected": 0, "windows": 0})
            entry["updates"] = row["step"]
            entry["mean_loss"] = row["cumulative_loss"] / row["step"]
            entry["rejected"] += row["rejected"]
            entry["windows"] += len(row["windows"])
            entry["episodes"].update(window["episode"] for window in row["windows"])
        for entry in trials.values():
            entry["episodes"] = sorted(entry["episodes"])
    report["training"] = trials
    report["coverage"] = {str(path.relative_to(RUN)): json.loads(path.read_text())
                          for path in RUN.glob("*-lr*/coverage-*.json")}
    destination = ROOT / "docs/benchmarks/line-v0.14c-refinement.json"
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
