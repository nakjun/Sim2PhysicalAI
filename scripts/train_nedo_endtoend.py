"""Distill committed cloth states into a single autoregressive network."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nedo_endtoend import ClothGraph, ClothStep, cloth_loss


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "nedo-endtoend"


class Episode:
    def __init__(self, entry, device):
        self.entry = entry
        with np.load(ROOT / entry["path"]) as data:
            positions, rest = data["positions"], data["rest"]
            mask, targets = data["pinned"], data["pin_targets"]
            if targets.shape != positions.shape:
                if mask.ndim != 1:
                    raise ValueError(f"Dynamic controls must use dense targets in {entry['name']}")
                dense = np.zeros_like(positions)
                dense[:, mask] = targets
                targets = dense
            self.positions = torch.as_tensor(positions, dtype=torch.float32, device=device)
            self.targets = torch.as_tensor(targets, dtype=torch.float32, device=device)
            self.mask = torch.as_tensor(mask, dtype=torch.bool, device=device).expand(self.positions.shape[:2])
            self.graph = ClothGraph.build(torch.as_tensor(rest, dtype=torch.float32, device=device),
                                          torch.as_tensor(data["edges"], dtype=torch.long, device=device),
                                          torch.as_tensor(data["faces"], dtype=torch.long, device=device))
            self.dt = torch.tensor(np.median(np.diff(data["time_s"])), dtype=torch.float32, device=device)
            self.floor = torch.tensor(float(data["floor_m"]) if "floor_m" in data else -10.0, device=device)

    def segments(self, first, horizon):
        idx = first[:, None] + torch.arange(-1, horizon + 1, device=first.device)
        return self.positions[idx], self.targets[idx], self.mask[idx]


@torch.no_grad()
def validation(model, episodes, horizon):
    totals = []
    for episode in episodes:
        first = torch.linspace(1, len(episode.positions) - horizon - 2, 4, device=episode.positions.device).long()
        truth, targets, masks = episode.segments(first, horizon)
        older, current = truth[:, 0], truth[:, 1]
        error = []
        for j in range(2, truth.shape[1]):
            predicted, _ = model(older, current, targets[:, j], masks[:, j], episode.graph, episode.dt, episode.floor)
            err = (predicted - truth[:, j]).square().sum(-1).masked_select(~masks[:, j])
            if err.numel() > 0:
                error.append(err)
            older, current = current, predicted
        totals.append(float(1000 * torch.cat(error).mean().sqrt()))
    return float(np.mean(totals)), totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--updates", type=int, default=900)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.updates, args.batch) < 1:
        parser.error("updates and batch size must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    config = {"width": 48, "depth": 3, "contacts": 6, "strain_decoder": True}
    model = ClothStep(**config).to(args.device)
    rng = np.random.default_rng(args.seed)
    manifest = json.loads((args.dataset or args.output / "dataset.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    selected = {}
    for split in ("train", "validation"):
        eligible = {row["name"]: row for row in manifest["episodes"] if row["split"] == split and row.get("eligible", True)}
        names = manifest.get(f"{split}_episodes", list(eligible))
        if len(set(names)) != len(names) or any(name not in eligible for name in names):
            raise ValueError(f"The manifest contains duplicate or ineligible {split} episode names")
        selected[split] = [Episode(eligible[name], args.device) for name in names]
    if not all(selected.values()):
        raise ValueError("The manifest must contain eligible train and validation episodes")
    train, valid = selected["train"], selected["validation"]
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=0.00015)
    reports, losses = [], []
    best = float("inf")
    start = perf_counter()
    validation_horizon = 60
    baseline, _ = validation(model, valid, validation_horizon)
    print(f"{params:,} parameters; {len(train)} train / {len(valid)} validation; baseline RMSE {baseline:.3f} mm", flush=True)
    for i in range(1, args.updates + 1):
        phase = i / args.updates
        horizon = 3 if phase < 0.15 else (6 if phase < 0.45 else 10)
        ep = train[int(rng.integers(len(train)))]
        first = torch.as_tensor(rng.integers(1, len(ep.positions) - horizon, size=args.batch), device=args.device)
        truth, targets, masks = ep.segments(first, horizon)
        noise = torch.randn_like(truth[:, 0]) * ep.graph.length * 0.008
        noise = noise.masked_fill(masks[:, 1, :, None], 0.0)
        old, current = truth[:, 0] + noise, truth[:, 1] + noise
        loss = torch.zeros((), device=args.device)
        for step in range(2, truth.shape[1]):
            out, contacts = model(old, current, targets[:, step], masks[:, step], ep.graph, ep.dt, ep.floor)
            loss = loss + cloth_loss(out, truth[:, step], current, truth[:, step-1], masks[:, step], ep.graph, contacts)
            old, current = current, out
        loss = loss / horizon
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        losses.append(float(loss.detach()))
        if i % 90 == 0 or i == args.updates:
            mean, per_clip = validation(model, valid, validation_horizon)
            record = {"update": i, "training_loss": float(np.mean(losses)), "validation_rollout_rmse_mm": mean,
                      "validation_rmse_by_episode_mm": dict(zip([ep.entry["name"] for ep in valid], per_clip))}
            reports.append(record)
            losses.clear()
            print(json.dumps(record), flush=True)
            if mean < best:
                best = mean
                temp = args.output / "model.tmp.pt"
                torch.save({"config": config, "model": model.state_dict(), "update": i}, temp)
                temp.replace(args.output / "student.pt")
    metrics = {"seed": args.seed, "device": args.device,
               "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None, "torch": str(torch.__version__),
               "model_parameters": params, "seconds": perf_counter() - start, "validation_horizon_steps": validation_horizon,
               "baseline_validation_rollout_rmse_mm": baseline, "best_validation_rollout_rmse_mm": best,
               "train_episodes": [ep.entry["name"] for ep in train],
               "validation_episodes": [ep.entry["name"] for ep in valid], "updates": reports}
    (args.output / "training.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
