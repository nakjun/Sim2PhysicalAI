"""Fine-tune the one-pass Student on public double folds and complete garments."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from check_nedo_fold import ipc
from nedo_endtoend import ClothStep
from run_nedo_robot_four_layer import audit_reference, write_json
from train_cloth_collision import Probes, audit_probes, hard_loss, trajectory_loss
from train_nedo_endtoend import Episode, OUTPUT, ROOT, validation


PUBLIC = OUTPUT / "public-double-folds"
DESTINATION = OUTPUT / "collision-public-nedo"
START = OUTPUT / "collision-rollout" / "student.pt"
STABILITY = OUTPUT / "collision-public-stability"
MANIFESTS = ((OUTPUT / "collision-probes", "nonlocal"),
             (OUTPUT / "collision-probes-local", "local"),
             (PUBLIC / "phase-balanced-probes", "nonlocal"))


def family(entry):
    if "source_asset" in entry:
        return "double_fold"
    return "full_garment" if "asset" in entry else "fixture"


def epoch_visits(replays, extra_visits, rng):
    by_episode = {}
    for replay in replays:
        by_episode.setdefault(replay.episode.entry["name"], []).append(replay)
    all_episodes = [rows[rng.integers(len(rows))] for rows in by_episode.values()]
    folds = [r for r in all_episodes if family(r.episode.entry) == "double_fold"]
    if not folds:
        raise ValueError("Expected public double folds for late-window replay")
    # Pad with public folds so each optimizer step sees four two-example microbatches.
    count = extra_visits + (-(len(all_episodes) + extra_visits) % 4)
    order = np.resize(rng.permutation(len(folds)), count)
    visits = all_episodes + [folds[index] for index in order]
    rng.shuffle(visits)
    return visits


def focus_samples(replay, stability):
    with np.load(ROOT / replay.episode.entry["path"]) as archive:
        names, phase = list(archive["phase_names"]), archive["phase"]
    second = np.flatnonzero(phase == names.index("second_fold"))
    settle = np.flatnonzero(np.isin(phase, [names.index("second_hold"), names.index("settle")]))
    preferred = np.concatenate((np.array_split(second, 3)[-1], settle))
    frames = replay.data["frame"].cpu().numpy()
    late = np.flatnonzero(np.isin(frames, preferred))
    if not stability:
        return (late,)
    early = np.flatnonzero(np.isin(phase, [names.index("first_hold"), names.index("handoff")]))
    return (np.flatnonzero(np.isin(frames, early)), late)


def sample(replay, count, preferred, rng):
    picks = rng.integers(replay.size, size=count)
    for index, candidates in enumerate(preferred.get(replay, ())):
        if len(candidates):
            picks[index] = rng.choice(candidates)
    return torch.as_tensor(picks, device=replay.device)


def assessment(model, episodes, replays):
    rmse, errors = validation(model, episodes, 96)
    audit = audit_probes(model, replays, 32)
    folds = {r.episode.entry["name"] for r in replays if family(r.episode.entry) == "double_fold"}
    domains = {"public": {"unsafe": 0, "probes": 0}, "legacy": {"unsafe": 0, "probes": 0}}
    for key, row in audit.items():
        group = domains["public" if key.split("/", 1)[1] in folds else "legacy"]
        group["unsafe"] += row["unsafe"]
        group["probes"] += row["probes"]
    return {"rmse_mm": rmse, "episode_rmse_mm": {e.entry["name"]: err for e, err in zip(episodes, errors)},
            "replay": domains, "probe_episodes": audit}


@torch.inference_mode()
def closed_loop_assessment(model, episodes):
    summary = {}
    for episode in episodes:
        previous = current = episode.positions[:1]
        path = [current[0]]
        for frame in range(1, len(episode.positions)):
            output, _ = model(previous, current, episode.targets[frame:frame + 1], episode.mask[frame:frame + 1],
                              episode.graph, episode.dt, episode.floor)
            previous, current = current, output
            path.append(output[0])
        prediction = torch.stack(path)
        err = (prediction - episode.positions).square().sum(-1)
        rmse = float(1000 * err[~episode.mask].mean().sqrt())
        graph = episode.graph
        audited = audit_reference(*(tensor.cpu().numpy() for tensor in
                                    (prediction, graph.rest, graph.faces, graph.edges)))
        summary[episode.entry["name"]] = {"rmse_mm": rmse, "steps": len(path) - 1,
                                           "unsafe_paths": len(audited["unsafe_committed_frame_segments"])}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PUBLIC / "dataset.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--extra-fold-visits", type=int)
    parser.add_argument("--stability", action="store_true",
                        help="Train primitive edge messages and supervise longer free rollouts")
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args()
    args.output = args.output or (STABILITY if args.stability else DESTINATION)
    args.checkpoint = args.checkpoint or (DESTINATION / "student.pt" if args.stability else START)
    args.epochs = args.epochs if args.epochs is not None else (8 if args.stability else 16)
    args.extra_fold_visits = (args.extra_fold_visits if args.extra_fold_visits is not None
                              else (4 if args.stability else 12))
    if args.epochs < 1 or args.extra_fold_visits < 0:
        parser.error("--epochs must be positive and --extra-fold-visits nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ipc.set_logger_level(ipc.LoggerLevel.error)

    entries = json.loads(args.dataset.read_text(encoding="utf-8"))["episodes"]
    episodes = {r["name"]: Episode(r, "cuda") for r in entries
                if r.get("eligible") and r["split"] in ("train", "validation")}
    data = {"train": [], "validation": []}
    manifests = MANIFESTS + (((PUBLIC / "phase-local-probes", "local"),) if args.stability else ())
    for directory, scope in manifests:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for row in manifest:
            episode = episodes[row["name"]]
            if episode.entry["split"] != row["split"]:
                raise ValueError(f"Replay split mismatch for {row['name']}")
            data[row["split"]].append(Probes(episode, directory / row["path"], scope))
    if set(episodes) != {r.episode.entry["name"] for group in data.values() for r in group}:
        raise ValueError("Every train and validation episode must have collision probes")
    valid = [ep for ep in episodes.values() if ep.entry["split"] == "validation"]
    preferred = {r: focus_samples(r, args.stability) for r in data["train"]
                 if family(r.episode.entry) == "double_fold"}

    state = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    config = state["config"] | ({"edge_contacts": 8} if args.stability else {})
    model = ClothStep(**config).cuda()
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected or any(not key.startswith("edge_contact_pair.") for key in missing):
        raise ValueError(f"Incompatible Student checkpoint: {missing}, {unexpected}")
    train_count = len({r.episode.entry["name"] for r in data["train"]})
    updates_per_epoch = (train_count + args.extra_fold_visits + 3) // 4
    total_updates = updates_per_epoch * args.epochs
    optimizers = (
        torch.optim.Muon([p for p in model.parameters() if p.ndim == 2], lr=1e-4, weight_decay=0.0),
        torch.optim.AdamW([p for p in model.parameters() if p.ndim != 2], lr=1e-4, weight_decay=0.0),
    )
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_updates, eta_min=1e-7)
                  for optimizer in optimizers]

    start = perf_counter()
    print(args.epochs, "epochs,", updates_per_epoch, "updates per epoch, effective batch 8", flush=True)
    if args.stability:
        original = ClothStep(**state["config"]).cuda().eval()
        original.load_state_dict(state["model"])
        trajectory_cases = [ep for ep in valid if ep.entry["name"] in
                            ("codim-sheet-cross", "codim-sheet-mesh-oblique", "vto-dress", "sequential-r27")]
        if len(trajectory_cases) != 4:
            raise ValueError("Stability training requires the fixed validation trajectories")
        baseline = assessment(original, valid, data["validation"])
        baseline["closed_loop"] = closed_loop_assessment(original, trajectory_cases)
        print("closed loop before training", baseline["closed_loop"], flush=True)
        del original
    else:
        baseline = assessment(model.eval(), valid, data["validation"])
    print("validation before training", baseline["replay"], "RMSE mm", baseline["rmse_mm"], flush=True)
    metrics = {"baseline": baseline, "validation": [], "source_checkpoint": str(args.checkpoint),
               "dataset": str(args.dataset), "seed": args.seed, "parameters": sum(p.numel() for p in model.parameters()),
               "epochs": args.epochs, "updates_per_epoch": updates_per_epoch, "effective_batch_size": 8,
               "extra_fold_visits_per_epoch": args.extra_fold_visits, "train_episodes_per_epoch": train_count,
               "optimizer": "Muon (matrix weights) + AdamW (one-dimensional parameters)",
               "schedule": "cosine", "lr_initial": 1e-4, "lr_final": 1e-7,
               "hyperparameter_source": "https://zhoujingyu.com/nedo.pdf#page=17",
               "edge_contacts": config.get("edge_contacts", 0), "stability": args.stability}
    best = float("inf")
    episode_updates, group_updates = Counter(), Counter()
    losses = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        visits = epoch_visits(data["train"], args.extra_fold_visits, rng)
        for index, replay in enumerate(visits):
            if index % 4 == 0:
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
            ep = replay.episode
            picks = sample(replay, 2, preferred, rng)
            if (index + epoch) % 3:
                first_half = epoch <= args.epochs // 2
                horizon = (24 if first_half else 32) if args.stability else 12
                burn_in = (24 if first_half else 48) if args.stability else (12 if first_half else 28)
                event = replay.data["frame"][picks]
                offset = torch.as_tensor(rng.integers(horizon, size=2), device=replay.device)
                first = (event - offset).clamp(burn_in + 1, len(ep.positions) - horizon - 1)
                pair = (event, replay.data["ids"][picks], replay.data["weights"][picks]) if args.stability else None
                loss = trajectory_loss(model, ep, first, horizon, burn_in, contact_window=pair)
            else:
                loss = hard_loss(model, replay, picks)
            (loss / 4).backward()
            entry = ep.entry
            episode_updates[entry["name"]] += 1
            group_updates[family(entry)] += 1
            losses.append(float(loss.detach()))
            if index % 4 == 3:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                for optimizer, scheduler in zip(optimizers, schedulers):
                    optimizer.step()
                    scheduler.step()
        print(f"epoch {epoch}/{args.epochs}  loss {np.mean(losses[-len(visits):]):.6f}", flush=True)
        if epoch % (2 if args.stability else 4) and epoch != args.epochs:
            continue
        update = epoch * updates_per_epoch
        result = assessment(model.eval(), valid, data["validation"])
        rate = np.mean([group["unsafe"] / group["probes"] for group in result["replay"].values()])
        score = float(rate + max(0.0, result["rmse_mm"] / baseline["rmse_mm"] - 1.05))
        if args.stability:
            loop = closed_loop_assessment(model, trajectory_cases)
            result["closed_loop"] = loop
            path_rate = np.mean([row["unsafe_paths"] / row["steps"] for row in loop.values()])
            shape_ratio = np.mean([row["rmse_mm"] / baseline["closed_loop"][key]["rmse_mm"]
                                   for key, row in loop.items()])
            score = float(0.75 * path_rate + 0.25 * rate + max(0.0, shape_ratio - 1.05))
            print("closed loop", epoch, loop, flush=True)
        result.update(epoch=epoch, update=update, loss=float(np.mean(losses)), score=score)
        metrics["validation"].append(result)
        losses.clear()
        if score < best:
            best = score
            temporary = args.output / "student.tmp.pt"
            torch.save({"config": config, "model": model.state_dict(), "update": state["update"] + update,
                        "fine_tune_updates": update, "fine_tune_epoch": epoch,
                        "training_stage": "public_fold_stability" if args.stability else "public_fold_curriculum_nedo"},
                       temporary)
            temporary.replace(args.output / "student.pt")
            metrics["selected_update"] = update
            metrics["selected_epoch"] = epoch
        metrics.update(episode_visits=dict(episode_updates), group_visits=dict(group_updates), seconds=perf_counter() - start)
        write_json(args.output / "training.json", metrics)
        print(update, "updates", result["replay"], "RMSE mm", result["rmse_mm"],
              "selected", metrics["selected_update"], flush=True)


if __name__ == "__main__":
    main()
