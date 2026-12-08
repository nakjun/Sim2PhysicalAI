"""Distill verified NeDO recoveries from the Student's own contact states."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from audit_cloth_pins import committed_guides
from build_cloth_collision_probes import safe_segment
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import archive
from evaluate_public_cloth import model_from
from mine_cloth_failures import DESTINATION, VALIDATION
from nedo_endtoend import cloth_loss
from run_nedo_robot_four_layer import write_json
from train_cloth_collision import Probes, hard_loss, trajectory_loss
from train_nedo_endtoend import Episode, ROOT
from train_public_cloth import MANIFESTS, PUBLIC, STABILITY, closed_loop_assessment, epoch_visits, focus_samples, sample


def pair_positions(positions, ids):
    sample = torch.arange(len(positions), device=positions.device)[:, None, None]
    return positions[sample, ids]


def gap(positions, ids, weights, normal):
    vector = (pair_positions(positions, ids) * weights[..., None]).sum(2)
    return (vector * normal).sum(-1)


def recovery_loss(model, replay, picks):
    sample = replay.data
    episode = replay.episode
    previous, current, target = (sample[key][picks] for key in ("previous", "current", "truth"))
    frame = sample["frame"][picks] + 1
    pinned = episode.mask[frame]
    # Each recovery carries the exact pinned coordinates certified during mining.
    pred, contacts = model(previous, current, target, pinned, episode.graph, episode.dt, episode.floor)
    ids, weights, normal, toi = (sample[key][picks] for key in ("ids", "weights", "normal", "toi"))
    valid = sample["pair_mask"][picks]
    start_gap = gap(current, ids, weights, normal)
    teacher_gap = gap(target, ids, weights, normal)
    pred_gap = gap(pred, ids, weights, normal)
    margin = (torch.minimum(start_gap, teacher_gap) * .9 + 0.0003).clamp(0.00025, 0.0024)
    crossing_gap = start_gap.lerp(pred_gap, toi.clamp(0, 1))
    clearance = F.relu(margin - torch.minimum(pred_gap, crossing_gap)) / episode.graph.length
    squared = clearance.clamp_max(2.0).square() * valid
    worst_contact = squared.amax(dim=1).mean()
    mean_contact = squared.sum() / valid.sum().clamp_min(1)
    vertex_error = pair_positions((pred - target) / episode.graph.length, ids).norm(dim=-1)
    free = ~pair_positions(pinned, ids)
    affected = free & valid[..., None]
    contact_imitation = (F.smooth_l1_loss(vertex_error, torch.zeros_like(vertex_error), reduction="none", beta=.025)
                         * affected).sum() / affected.sum().clamp_min(1)
    imitation = cloth_loss(pred, target, current, current, pinned, episode.graph, contacts)
    return .8 * imitation + .8 * contact_imitation + 10 * (worst_contact + mean_contact)


@torch.inference_mode()
def audit_recoveries(model, replays):
    result = {}
    for replay in replays:
        ep, data = replay.episode, replay.data
        output = []
        for ids in torch.arange(replay.size, device=ep.positions.device).split(16):
            frame = data["frame"][ids] + 1
            pred, _ = model(data["previous"][ids], data["current"][ids], data["truth"][ids], ep.mask[frame],
                            ep.graph, ep.dt, ep.floor)
            output.append(pred.cpu().numpy())
        pred = np.concatenate(output)
        graph = ep.graph
        mesh = ipc.CollisionMesh(graph.rest.cpu().numpy().astype(np.float64),
                                graph.edges.cpu().numpy().astype(np.int32), graph.faces.cpu().numpy().astype(np.int32))
        broad = ipc.SweepAndPrune()
        ccd = ipc.TightInclusionCCD(max_iterations=10_000, conservative_rescaling=1.0)
        unsafe = sum(not safe_segment(mesh, a, b, broad, ccd) for a, b in zip(data["current"].cpu().numpy(), pred))
        result[ep.entry["name"]] = {"unsafe": int(unsafe), "total": len(pred)}
    return result


def validation_score(loop, baseline, replay):
    unsafe_rate = np.mean([item["unsafe_paths"] / item["steps"] for item in loop.values()])
    shape_ratio = np.mean([item["rmse_mm"] / baseline[name]["rmse_mm"] for name, item in loop.items()])
    replay_rate = sum(item["unsafe"] for item in replay.values()) / sum(item["total"] for item in replay.values())
    unsafe_cases = sum(item["unsafe_paths"] > 0 for item in loop.values())
    return (unsafe_cases, float(.83 * unsafe_rate + .17 * replay_rate + max(0.0, shape_ratio - 1.05)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PUBLIC / "dataset.json")
    parser.add_argument("--replay", type=Path, default=DESTINATION / "replay")
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--checkpoint", type=Path, default=STABILITY / "student.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--align-guides", action="store_true",
                        help="Preserve gripper commands and use the committed virtual guides during trajectory replay")
    parser.add_argument("--seed", type=int, default=61)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    entries = json.loads(args.dataset.read_text(encoding="utf-8"))["episodes"]
    episodes = {r["name"]: Episode(r, "cuda") for r in entries
                if r.get("eligible") and r["split"] in ("train", "validation")}
    if args.align_guides:
        for ep in episodes.values():
            if "source_asset" in ep.entry:
                raw = archive(ROOT / ep.entry["path"])
                ep.targets.copy_(torch.as_tensor(committed_guides(raw), device=ep.targets.device))
    source = json.loads((args.replay / "manifest.json").read_text(encoding="utf-8"))
    onpolicy = {"train": [], "validation": []}
    for row in source["episodes"]:
        ep = episodes[row["name"]]
        if ep.entry["split"] != row["split"]:
            raise ValueError(f"On-policy split mismatch for {row['name']}")
        if row["count"]:
            onpolicy[row["split"]].append(Probes(ep, args.replay / row["path"], "onpolicy"))
    if not all(onpolicy.values()):
        raise ValueError("Missing audited Student failures in train or validation")
    legacy = []
    for directory, scope in MANIFESTS + ((PUBLIC / "phase-local-probes", "local"),):
        for row in json.loads((directory / "manifest.json").read_text(encoding="utf-8")):
            if row["split"] == "train":
                ep = episodes[row["name"]]
                if ep.entry["split"] != "train":
                    raise ValueError(f"Training split mismatch for {row['name']}")
                legacy.append(Probes(ep, directory / row["path"], scope))
    focus = {r: focus_samples(r, True) for r in legacy
             if args.align_guides and "source_asset" in r.episode.entry}

    model = model_from(args.checkpoint)
    state = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    valid = [episodes[name] for name in VALIDATION]
    started_at = perf_counter()
    baseline = closed_loop_assessment(model, valid)
    baseline_replay = audit_recoveries(model, onpolicy["validation"])
    baseline_score = validation_score(baseline, baseline, baseline_replay)
    samples = {key: sum(item.size for item in series) for key, series in onpolicy.items()}
    counts = Counter()
    metadata = {"baseline": {"closed_loop": baseline, "onpolicy": baseline_replay, "score": baseline_score},
                "validation": [], "replay_samples": samples, "starting_checkpoint": str(args.checkpoint),
                "epochs": args.epochs, "replay_manifest": str(args.replay / "manifest.json"), "seed": args.seed,
                "virtual_guide_policy": "teacher_committed" if args.align_guides else "nominal"}
    print("on-policy", samples, "baseline", metadata["baseline"], flush=True)
    updates_per_epoch = (len({r.episode.entry["name"] for r in legacy}) + 7) // 4
    optimizers = (
        torch.optim.Muon([p for p in model.parameters() if p.ndim == 2], lr=1e-4, weight_decay=0.0),
        torch.optim.AdamW([p for p in model.parameters() if p.ndim != 2], lr=1e-4, weight_decay=0.0),
    )
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(o, args.epochs * updates_per_epoch, eta_min=1e-7)
                  for o in optimizers]
    best = (float("inf"), float("inf"))
    pending = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for j, anchor in enumerate(epoch_visits(legacy, 4, rng)):
            if j % 4 == 0:
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
            mode = (j + epoch) % 4
            recovery = mode == 0 or (mode == 1 and not args.align_guides)
            if recovery:
                if not pending:
                    pending = rng.permutation(len(onpolicy["train"])).tolist()
                replay = onpolicy["train"][pending.pop()]
                picks = torch.as_tensor(rng.integers(replay.size, size=2), device=replay.device)
                loss = recovery_loss(model, replay, picks)
                counts["onpolicy"] += 1
            else:
                picks = sample(anchor, 2, focus, rng)
                synthetic = mode == (1 if args.align_guides else 2)
                if synthetic:
                    loss = hard_loss(model, anchor, picks)
                    counts["synthetic_contact"] += 1
                else:
                    horizon, burn = (36, 48) if args.align_guides else (24, 32)
                    event = anchor.data["frame"][picks]
                    offset = torch.as_tensor(rng.integers(horizon, size=2), device=anchor.device)
                    first = (event - offset).clamp(burn + 1, len(anchor.episode.positions) - horizon - 1)
                    pair = (event, anchor.data["ids"][picks], anchor.data["weights"][picks])
                    loss = trajectory_loss(model, anchor.episode, first, horizon, burn, contact_window=pair)
                    counts["rollout"] += 1
            (loss / 4).backward()
            losses.append(float(loss.detach()))
            if j % 4 == 3:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                for optimizer, scheduler in zip(optimizers, schedulers):
                    optimizer.step()
                    scheduler.step()
        print(f"epoch {epoch}/{args.epochs} loss {np.mean(losses):.6f}", flush=True)
        if epoch % 2 and epoch != args.epochs:
            continue
        model.eval()
        loop = closed_loop_assessment(model, valid)
        replay_audit = audit_recoveries(model, onpolicy["validation"])
        score = validation_score(loop, baseline, replay_audit)
        metadata["validation"].append({"epoch": epoch, "score": score, "closed_loop": loop,
                                       "onpolicy": replay_audit, "loss": float(np.mean(losses))})
        if score < best:
            best = score
            tmp = args.output / "student.tmp.pt"
            updates = epoch * updates_per_epoch
            torch.save({"config": state["config"], "model": model.state_dict(), "update": state["update"] + updates,
                        "fine_tune_updates": updates, "fine_tune_epoch": epoch, "training_stage": "onpolicy_recovery"}, tmp)
            tmp.replace(args.output / "student.pt")
            metadata["selected_epoch"] = epoch
            metadata["beats_starting_validation_score"] = score < baseline_score
        metadata.update(seconds=perf_counter() - started_at, batches=dict(counts))
        write_json(args.output / "training.json", metadata)
        print(f"validation {epoch}", loop, "on-policy", replay_audit, "selected", metadata["selected_epoch"], flush=True)


if __name__ == "__main__":
    main()
