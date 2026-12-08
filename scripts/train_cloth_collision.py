"""Continue one-shot cloth training with CCD-positive vertex/triangle and edge/edge probes."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from check_nedo_fold import ipc
from nedo_endtoend import ClothStep, cloth_loss
from train_nedo_endtoend import Episode, OUTPUT, validation


class Probes:
    def __init__(self, episode, path, scope):
        self.episode = episode
        self.scope = scope
        self.device = episode.positions.device
        with np.load(path) as archive:
            self.data = {key: torch.as_tensor(archive[key], device=self.device) for key in archive.files}
        self.size = len(self.data["frame"])

    def batch(self, indices):
        episode, data = self.episode, self.data
        frame = data["frame"][indices]
        current = data["current"][indices] if "current" in data else episode.positions[frame]
        truth = data["truth"][indices] if "truth" in data else episode.positions[frame+1]
        return (data["previous"][indices], current, truth,
                episode.mask[frame+1], data["ids"][indices], data["weights"][indices], data["normal"][indices],
                data["toi"][indices])


def signed_gap(positions, ids, weights, normal):
    sample = torch.arange(len(positions), device=positions.device)[:, None]
    separations = (positions[sample, ids] * weights[..., None]).sum(1)
    return (separations * normal).sum(-1)


def hard_loss(model, replay, indices):
    old, current, truth, pinned, ids, weights, normal, toi = replay.batch(indices)
    graph = replay.episode.graph
    predicted, contacts = model(old, current, truth, pinned, graph, replay.episode.dt, replay.episode.floor)
    start_gap = signed_gap(current, ids, weights, normal)
    target_gap = signed_gap(truth, ids, weights, normal)
    predicted_gap = signed_gap(predicted, ids, weights, normal)
    margin = (torch.minimum(start_gap, target_gap) * 0.8).clamp(0.0004, 0.0026)
    at_risk = start_gap.lerp(predicted_gap, toi.clamp(0, 1))
    clearance = (F.relu(margin - predicted_gap).square() + F.relu(margin - at_risk).square()).mean() / graph.length.square()
    imitate = cloth_loss(predicted, truth, current, current, pinned, graph, contacts)
    return 0.7 * imitate + 4.0 * clearance


def rollout_start(model, episode, first, burn_in):
    with torch.no_grad():
        truth, targets, masks = episode.segments(first - burn_in, burn_in)
        older, current = truth[:, 0], truth[:, 1]
        for step in range(2, truth.shape[1]):
            output, _ = model(older, current, targets[:, step], masks[:, step], episode.graph, episode.dt, episode.floor)
            older, current = current, output
    return older, current


def fold_area_loss(predicted, truth, fixed, graph):
    pred, actual = predicted[:, graph.faces], truth[:, graph.faces]
    normal = torch.linalg.cross(actual[:, :, 1] - actual[:, :, 0], actual[:, :, 2] - actual[:, :, 0])
    deformed = torch.linalg.cross(pred[:, :, 1] - pred[:, :, 0], pred[:, :, 2] - pred[:, :, 0])
    areas = graph.rest_face_areas.clamp_min(1e-10)
    signed_ratio = (deformed * F.normalize(normal, dim=-1, eps=1e-8)).sum(-1) / areas
    limit = (0.75 * normal.norm(dim=-1) / areas).clamp_max(0.32)
    free_face = ~fixed[:, graph.faces].all(-1)
    return ((F.relu(limit - signed_ratio).clamp_max(2).square()) * free_face).sum() / free_face.sum().clamp_min(1)


def trajectory_loss(model, episode, first, horizon, burn_in=0, contact_window=None):
    truth, targets, masks = episode.segments(first, horizon)
    if burn_in:
        old, current = rollout_start(model, episode, first, burn_in)
    else:
        noise = torch.randn_like(truth[:, 0]) * episode.graph.length * 0.012
        noise = noise.masked_fill(masks[:, 1, :, None], 0.0)
        old, current = truth[:, 0] + noise, truth[:, 1] + noise
    total = 0.0
    for frame in range(2, truth.shape[1]):
        out, contact = model(old, current, targets[:, frame], masks[:, frame], episode.graph, episode.dt, episode.floor)
        total = total + cloth_loss(out, truth[:, frame], current, truth[:, frame-1], masks[:, frame], episode.graph, contact)
        if burn_in:
            total = total + 0.07 * fold_area_loss(out, truth[:, frame], masks[:, frame], episode.graph)
        if contact_window is not None:
            event, ids, weights = contact_window
            batch = torch.arange(len(out), device=out.device)[:, None]
            reference = (truth[:, frame][batch, ids] * weights[..., None]).sum(1)
            distance = reference.norm(dim=-1)
            normal = F.normalize(reference, dim=-1, eps=1e-8)
            margin = (distance * .8).clamp(0.0003, 0.003)
            signed = signed_gap(out, ids, weights, normal)
            near_event = (first + frame - 1 - event).abs() <= 4
            close = near_event & (distance >= 0.0001) & (distance <= 0.007)
            penetration = (F.relu(margin - signed) / episode.graph.length).clamp_max(1.5).square()
            total = total + 1.5 * (penetration * close).mean()
        old, current = current, out
    return total / horizon


@torch.inference_mode()
def audit_probes(model, sources, limit):
    report = {}
    for replay in sources:
        ep = replay.episode
        indices = torch.linspace(0, replay.size - 1, min(limit, replay.size), device=replay.device).long()
        older, current, truth, mask, *_ = replay.batch(indices)
        output = torch.cat([model(prior, start, target, fixed, ep.graph, ep.dt, ep.floor)[0]
                            for prior, start, target, fixed in zip(older.split(16), current.split(16),
                                                                  truth.split(16), mask.split(16))])
        arrays = (value.cpu().numpy() for value in (ep.graph.rest, ep.graph.edges, ep.graph.faces, current, output))
        rest, edges, faces, start, proposed = arrays
        mesh = ipc.CollisionMesh(rest.astype(np.float64), edges.astype(np.int32), faces.astype(np.int32))
        broad = ipc.SweepAndPrune()
        ccd = ipc.TightInclusionCCD(max_iterations=10_000, conservative_rescaling=1.0)
        failed = []
        for i, (a, b) in enumerate(zip(start, proposed)):
            if not ipc.is_step_collision_free(mesh, np.asfortranarray(a, dtype=np.float64),
                                              np.asfortranarray(b, dtype=np.float64), 0.0, broad, ccd):
                failed.append(i)
        error = (output[~mask] - truth[~mask]).square().sum(-1).mean().sqrt()
        kind = replay.data["kind"][indices].cpu().numpy()
        report[f"{replay.scope}/{ep.entry['name']}"] = {"probes": len(indices), "unsafe": len(failed),
                                    "vt_probes": int((kind == 0).sum()), "ee_probes": int((kind == 1).sum()),
                                    "unsafe_in_vt_probes": int((kind[failed] == 0).sum()),
                                    "unsafe_in_ee_probes": int((kind[failed] == 1).sum()),
                                    "free_vertex_rmse_mm": 1000 * float(error)}
    return report


def open_model(checkpoint, device, margin, local_area):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    original = ClothStep(**state["config"]).to(device).eval()
    original.load_state_dict(state["model"])
    config = state["config"] | {"surface_contact": True, "contact_margin_m": margin, "local_area": local_area}
    model = ClothStep(**config).to(device)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected or any(not key.startswith(("surface_pair.", "surface_gain.", "area_gain.")) for key in missing):
        raise ValueError(f"Incompatible starting checkpoint: {missing}, {unexpected}")
    return original, model, config, state["update"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=OUTPUT / "dataset.json")
    parser.add_argument("--probes", type=Path, default=OUTPUT / "collision-probes")
    parser.add_argument("--local-probes", type=Path, help="Include adjacent edge-pair replay and train local area messages")
    parser.add_argument("--rollout-replay", action="store_true", help="Train on contact windows reached by the Student itself")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--margin-mm", type=float)
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()
    if args.rollout_replay:
        args.local_probes = args.local_probes or OUTPUT / "collision-probes-local"
        stage, parent, run, updates, margin = "rollout_replay", "collision-local", "collision-rollout", 396, 5.2
    elif args.local_probes is not None:
        stage, parent, run, updates, margin = "local_contact", "collision-focused", "collision-local", 528, 5.2
    else:
        stage, parent, run, updates, margin = "surface_contact", "strain", "collision-focused", 660, 3.2
    args.checkpoint = args.checkpoint or OUTPUT / parent / "student.pt"
    args.output = args.output or OUTPUT / run
    args.updates = updates if args.updates is None else args.updates
    args.margin_mm = margin if args.margin_mm is None else args.margin_mm
    if args.updates < 1 or args.margin_mm <= 0:
        parser.error("updates and margin must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    rng = np.random.default_rng(args.seed)
    manifest = json.loads(args.dataset.read_text(encoding="utf-8"))
    episodes = {entry["name"]: Episode(entry, args.device) for entry in manifest["episodes"]
                if entry.get("eligible", False) and entry["split"] in ("train", "validation")}
    data = {"train": [], "validation": []}
    directories = [("nonlocal", args.probes)]
    if args.local_probes is not None:
        directories.append(("local", args.local_probes))
    for scope, root in directories:
        for row in json.loads((root / "manifest.json").read_text(encoding="utf-8")):
            episode = episodes[row["name"]]
            if episode.entry["split"] != row["split"]:
                raise ValueError(f"Probe split disagrees with its source episode: {row['name']}")
            data[row["split"]].append(Probes(episode, root / row["path"], scope))
    if not all(data.values()):
        raise ValueError("Contact probes are required in both train and validation episodes")
    valid = [item for item in episodes.values() if item.entry["split"] == "validation"]
    train = [item for item in episodes.values() if item.entry["split"] == "train"]
    original, model, config, source_update = open_model(args.checkpoint, args.device, args.margin_mm / 1000,
                                                       args.local_probes is not None)
    horizon_valid = 120 if args.rollout_replay else 60
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    baseline_rmse, _ = validation(original, valid, horizon_valid)
    baseline_probes = audit_probes(original, data["validation"], 32)
    initial_probes = audit_probes(model, data["validation"], 32)
    print("validation baseline", json.dumps({"rmse_mm": baseline_rmse, "contact_probes": baseline_probes,
                                             "with_new_surface_messages": initial_probes}), flush=True)
    contact_prefix = ("surface_", "area_")
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not n.startswith(contact_prefix)], "lr": 0.00018},
        {"params": [p for n, p in model.named_parameters() if n.startswith(contact_prefix)], "lr": 0.0012}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=0.00004)
    reports, history = [], []
    best = (float("inf"), float("inf"))
    for update in range(1, args.updates + 1):
        model.train()
        replay_step = update % 3 == 0
        if args.rollout_replay and not replay_step:
            replay = data["train"][int(rng.integers(len(data["train"])))]
            ep = replay.episode
            horizon = 12
            burn_in = 12 if update <= args.updates // 2 else 28
            samples = torch.as_tensor(rng.integers(replay.size, size=2), device=args.device)
            event = replay.data["frame"][samples]
            offset = torch.as_tensor(rng.integers(horizon, size=2), device=args.device)
            first = (event - offset).clamp(burn_in + 1, len(ep.positions) - horizon - 1)
            loss = trajectory_loss(model, ep, first, horizon, burn_in)
        elif not args.rollout_replay and replay_step:
            ep = train[int(rng.integers(len(train)))]
            horizon = 6 if update <= args.updates // 2 else 10
            first = torch.as_tensor(rng.integers(1, len(ep.positions) - horizon, size=2), device=args.device)
            loss = trajectory_loss(model, ep, first, horizon)
        else:
            replay = data["train"][int(rng.integers(len(data["train"])))]
            indices = torch.as_tensor(rng.integers(replay.size, size=4), device=args.device)
            loss = hard_loss(model, replay, indices)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        history.append(float(loss.detach()))
        if update % 132 != 0 and update != args.updates:
            continue
        model.eval()
        rmse, _ = validation(model, valid, horizon_valid)
        audit = audit_probes(model, data["validation"], 32)
        hits = sum(item["unsafe"] for item in audit.values())
        broad_score = hits / sum(item["probes"] for item in audit.values())
        # Preserve motion quality when the probe rate favors a highly damped model.
        rank = (broad_score + max(0.0, rmse / baseline_rmse - 1.15), rmse)
        row = {"update": update, "training_loss": float(np.mean(history)), "validation_rmse_mm": rmse,
               "validation_unsafe_probes": hits, "validation_probes": audit, "selection_score": rank[0]}
        print(json.dumps(row), flush=True)
        reports.append(row)
        history.clear()
        if rank < best:
            best = rank
            staging = args.output / "student.tmp.pt"
            torch.save({"config": config, "model": model.state_dict(), "update": source_update + update,
                        "fine_tune_updates": update, "training_stage": stage}, staging)
            staging.replace(args.output / "student.pt")
    with args.checkpoint.open("rb") as file:
        source_digest = hashlib.file_digest(file, "sha256").hexdigest()
    metrics = {"training_stage": stage, "validation_horizon_steps": horizon_valid,
               "starting_checkpoint": str(args.checkpoint), "starting_checkpoint_sha256": source_digest,
               "starting_update": source_update, "seconds": perf_counter() - start, "seed": args.seed,
               "params": sum(p.numel() for p in model.parameters()), "baseline_validation_rmse_mm": baseline_rmse,
               "baseline_validation_probes": baseline_probes, "before_finetune_probes": initial_probes,
               "train_probe_episodes": [r.episode.entry["name"] for r in data["train"]],
               "validation_probe_episodes": [r.episode.entry["name"] for r in data["validation"]], "updates": reports}
    (args.output / "training.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
