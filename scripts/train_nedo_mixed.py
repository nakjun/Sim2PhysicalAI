"""Fine-tune the single-pass cloth model on the audited mixed NeDO corpus."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from audit_cloth_pins import committed_guides
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import archive
from nedo_endtoend import ClothStep, cloth_loss
from run_nedo_fold import WEIGHTS
from run_nedo_robot_four_layer import write_json
from train_cloth_collision import Probes, fold_area_loss, hard_loss, rollout_start
from train_nedo_endtoend import Episode, OUTPUT, ROOT, validation
from train_public_cloth import DESTINATION, MANIFESTS, PUBLIC, closed_loop_assessment


MIXED = OUTPUT / "nedo15-mixed"
RUN = MIXED / "v0.12"


def episodes(manifest, split, device):
    rows = {row["name"]: row for row in manifest["episodes"] if row["eligible"] and row["split"] == split}
    names = manifest[f"{split}_episodes"]
    if not names or len(set(names)) != len(names) or set(names) - rows.keys():
        raise ValueError(f"Invalid {split} list in the dataset manifest")
    result = {}
    for name in names:
        row = rows[name]
        episode = Episode(row, device)
        with np.load(ROOT / row["path"]) as data:
            episode.phase = data["phase"] if "phase" in data else None
            episode.phase_names = data["phase_names"].tolist() if episode.phase is not None else ()
        if "source_asset" in row:
            raw = archive(ROOT / row["path"])
            episode.targets.copy_(torch.as_tensor(committed_guides(raw), device=device))
        result[name] = episode
    return result


def sample_windows(episode, epoch, horizon, burn, rng):
    limit = len(episode.positions) - horizon - 1
    start = 1
    if epoch % 4 == 1:
        start = rng.integers(1, min(limit, 12) + 1)
        return torch.tensor([start], device=episode.positions.device), 0
    if episode.phase is not None and epoch % 4 == 3:
        hold = [i for i, name in enumerate(episode.phase_names) if "hold" in name or name == "settle"]
        windows = np.flatnonzero(np.isin(episode.phase[:limit + 1], hold))
        windows = windows[windows > burn]
        if len(windows):
            start = rng.choice(windows)
    if start == 1:
        start = rng.integers(burn + 1, limit + 1)
    return torch.tensor([start], device=episode.positions.device), burn


def window_loss(model, episode, first, horizon, burn):
    truth, targets, masks = episode.segments(first, horizon)
    if burn:
        old, current = rollout_start(model, episode, first, burn)
    else:
        noise = torch.randn_like(truth[:, 0]) * episode.graph.length * 0.004
        noise = noise.masked_fill(masks[:, 1, :, None], 0)
        old, current = truth[:, 0] + noise, truth[:, 1] + noise
    total = 0.0
    for frame in range(2, truth.shape[1]):
        step_truth = truth[:, frame]
        fixed = masks[:, frame]
        pred, contacts = model(old, current, targets[:, frame], fixed, episode.graph, episode.dt, episode.floor)
        imitation = cloth_loss(pred, step_truth, current, truth[:, frame - 1], fixed, episode.graph, contacts)
        acceleration = (pred - current) - (current - old)
        teacher_acceleration = (step_truth - truth[:, frame - 1]) - (truth[:, frame - 1] - truth[:, frame - 2])
        stable_free = ~masks[:, frame - 2:frame + 1].any(dim=1)
        error = (acceleration - teacher_acceleration) / episode.graph.length
        temporal = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.02, reduction="none")
        temporal = (temporal.sum(-1) * stable_free).sum() / stable_free.sum().clamp_min(1)
        total = total + imitation + .07 * fold_area_loss(pred, step_truth, fixed, episode.graph) + .15 * temporal
        old, current = current, pred
    return total / horizon


def assess(model, valid):
    model.eval()
    short_rmse, _ = validation(model, valid, 60)
    closed = closed_loop_assessment(model, valid)
    return {"rmse_60_mm": short_rmse, "closed_loop": closed,
            "mean_unsafe_rate": float(np.mean([r["unsafe_paths"] / r["steps"] for r in closed.values()])),
            "mean_rollout_rmse_mm": float(np.mean([r["rmse_mm"] for r in closed.values()]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=MIXED / "dataset.json")
    parser.add_argument("--checkpoint", type=Path, default=DESTINATION / "student.pt")
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    manifest = json.loads(args.dataset.read_text(encoding="utf-8"))
    train = episodes(manifest, "train", "cuda")
    valid = list(episodes(manifest, "validation", "cuda").values())
    replays = {}
    for directory, scope in MANIFESTS + ((PUBLIC / "phase-local-probes", "local"),):
        for row in json.loads((directory / "manifest.json").read_text(encoding="utf-8")):
            if row["split"] == "train" and row["name"] in train:
                replays.setdefault(row["name"], []).append(Probes(train[row["name"]], directory / row["path"], scope))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    model = ClothStep(**config).cuda()
    model.load_state_dict(state["model"])
    count = sum(p.numel() for p in model.parameters())
    teacher = sum(p.numel() for p in torch.load(WEIGHTS, map_location="cpu", weights_only=True)["network"].values())
    if count >= teacher:
        raise ValueError("The one-pass model must be smaller than the NeDO network")
    print(f"Parameters: NeDO {teacher:,}; Student {count:,}. Train {len(train)}; validation {len(valid)}.", flush=True)

    weights = list(model.parameters())
    optimizers = (torch.optim.Muon([p for p in weights if p.ndim == 2], lr=1e-4, weight_decay=0),
                  torch.optim.AdamW([p for p in weights if p.ndim != 2], lr=1e-4, weight_decay=0))
    accumulation = 4
    updates_per_epoch = (len(train) + accumulation - 1) // accumulation
    schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * updates_per_epoch, eta_min=1e-7)
                 for opt in optimizers]
    visits, probe_counts = Counter(), Counter()
    metadata = {"seed": args.seed, "dataset_sha256": sha256(args.dataset.read_bytes()).hexdigest(),
                "source_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(), "model_config": config,
                "parameters": {"nedo": teacher, "student": count}, "epochs": args.epochs,
                "gpu": torch.cuda.get_device_name(), "updates_per_epoch": updates_per_epoch, "validation": []}
    started = perf_counter()
    baseline = assess(model, valid)
    metadata["baseline"] = baseline
    print("Before", json.dumps(baseline), flush=True)
    best = float("inf")
    names = list(train)
    for epoch in range(1, args.epochs + 1):
        model.train()
        horizon, burn = ((12, 12) if epoch * 3 <= args.epochs
                         else (20, 24) if epoch * 3 <= 2 * args.epochs else (28, 36))
        order = rng.permutation(names)
        loss_sum = torch.zeros((), device="cuda")
        for start in range(0, len(order), accumulation):
            group = order[start:start + accumulation]
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            for name in group:
                episode = train[name]
                first, warm = sample_windows(episode, epoch, horizon, burn, rng)
                loss = window_loss(model, episode, first, horizon, warm)
                if name in replays:
                    sources = replays[name]
                    replay = sources[rng.integers(len(sources))]
                    ids = torch.as_tensor(rng.integers(replay.size, size=2), device="cuda")
                    loss = loss + .10 * hard_loss(model, replay, ids)
                    probe_counts[name] += len(ids)
                (loss / len(group)).backward()
                loss_sum += loss.detach()
                visits[name] += 1
            torch.nn.utils.clip_grad_norm_(weights, 1., error_if_nonfinite=True)
            for opt, schedule in zip(optimizers, schedules):
                opt.step()
                schedule.step()
        mean_loss = float(loss_sum) / len(order)
        print(f"Epoch {epoch}/{args.epochs} | {horizon} steps | loss {mean_loss:.6f} | {perf_counter() - started:.1f} s", flush=True)
        if epoch % 3 and epoch != args.epochs:
            continue
        result = assess(model, valid)
        shape_ratio = result["mean_rollout_rmse_mm"] / max(baseline["mean_rollout_rmse_mm"], 1e-6)
        score = result["mean_unsafe_rate"] + max(0., shape_ratio - 1.05)
        result.update(epoch=epoch, score=score, loss=mean_loss)
        metadata["validation"].append(result)
        print("Validation", json.dumps(result), flush=True)
        if score < best:
            best = score
            checkpoint = args.output / "student.tmp.pt"
            torch.save({"config": config, "model": model.state_dict(), "update": state["update"] + epoch * updates_per_epoch,
                        "fine_tune_epoch": epoch, "training_stage": "mixed_nedo15"}, checkpoint)
            checkpoint.replace(args.output / "student.pt")
            metadata["selected_epoch"] = epoch
        metadata.update(episode_visits=dict(visits), probe_samples=dict(probe_counts), seconds=perf_counter() - started)
        write_json(args.output / "training.json", metadata)


if __name__ == "__main__":
    main()
