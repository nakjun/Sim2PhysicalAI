"""Run the LiNE v0.13 distillation, physics fine-tune and final selection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

from run_nedo_robot_four_layer import write_json
from train_nedo_five import MIXED, START, TrainingStage, score, train


def checkpoint_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def select_checkpoint(output):
    """Compare the two stage winners against the original validation baseline."""
    reports = {
        stage: json.loads((output / stage / "training.json").read_text(encoding="utf-8"))
        for stage in ("trained", "energy")
    }
    trained, energy = reports["trained"], reports["energy"]
    if trained["dataset_sha256"] != energy["dataset_sha256"]:
        raise ValueError("Both LiNE stages must use the same dataset manifest")
    if energy["start_sha256"] != checkpoint_hash(output / "trained" / "student.pt"):
        raise ValueError("The physics stage must start from the selected distilled checkpoint")

    baseline = trained["baseline"]
    scores = {}
    for name, report in reports.items():
        winner = next(row for row in report["validation"] if row["epoch"] == report["selected_epoch"])
        scores[name] = score(winner["cases"], baseline)
    selected = min(scores, key=scores.__getitem__)
    checkpoint = output / selected / "student.pt"
    selection = {
        "selected": selected,
        "selected_epoch": reports[selected]["selected_epoch"],
        "common_validation_score": scores,
        "checkpoint_sha256": checkpoint_hash(checkpoint),
    }
    pending = output / "selected.tmp.pt"
    copyfile(checkpoint, pending)
    pending.replace(output / "selected.pt")
    report = output / "selection.tmp.json"
    write_json(report, selection)
    report.replace(output / "selection.json")
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=MIXED / "dataset.json")
    parser.add_argument("--start", type=Path, default=START)
    parser.add_argument("--output", type=Path, required=True, help="Output directory for both LiNE stages")
    args = parser.parse_args()

    distilled = args.output / "trained"
    energy = args.output / "energy"
    if any((args.output / name).exists() for name in ("trained", "energy", "selected.pt", "selection.json")):
        parser.error("--output already contains a LiNE run")
    try:
        distilled.mkdir(parents=True)
    except FileExistsError:
        parser.error("--output already contains a LiNE run")
    train(TrainingStage(args.dataset, args.start, distilled, epochs=12, seed=95, inertial_blend=.95))
    train(TrainingStage(args.dataset, distilled / "student.pt", energy, epochs=4, seed=121, energy_weight=.08))
    print(json.dumps(select_checkpoint(args.output), indent=2), flush=True)


if __name__ == "__main__":
    main()
