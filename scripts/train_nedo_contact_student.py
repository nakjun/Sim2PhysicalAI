"""Train NeDO's cloth contact student and audit held-out teacher proposal replay."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from build_nedo_contact_dataset import DEFAULT_OUTPUT, read_json, write_json
from nedo_contact_student import ClothContacts, ContactMLP, rank_inputs


OUTPUT = DEFAULT_OUTPUT.parent / "nedo-contact-student"
CHANGE_M = 0.000025
MIN_MOVEMENT_M = 0.000001
SEED = 317


def average_precision(target, score):
    if not target.any():
        return None
    order = np.argsort(-score, kind="stable")
    score, target = score[order], target[order]
    end = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score) - 1]
    true = np.cumsum(target)[end]
    return float(np.sum(np.diff(np.r_[0, true]) * true / (end + 1)) / true[-1])


def ranking_report(data, selected, score):
    entry = selected & data["target_enter_3mm_valid"]
    clearance, crossing = data["target_enter_3mm"], data["target_intersect_0mm"]
    distance = -data["features"][:, 3]
    report = {}
    for label, mask, idx in (("enter_3mm", entry, 0), ("intersection_0mm", selected, 1)):
        target = (clearance if idx == 0 else crossing)[mask]
        predicted = score[mask, idx]
        report[label] = {"positives": int(target.sum()), "examples": len(target),
                         "student_ap": average_precision(target, predicted),
                         "endpoint_distance_ap": average_precision(target, distance[mask])}
        # Retain the top 10% within each proposal among the archived candidates.
        ids = data["episode_index"][mask].astype(np.int64) * 1000000 + data["trace_index"][mask]
        for name, values in (("student", predicted), ("endpoint_distance", distance[mask])):
            chosen = 0
            for trial in np.unique(ids[target]):
                rows = np.flatnonzero(ids == trial)
                order = np.argsort(-values[rows], kind="stable")
                chosen += int(target[rows[order[:max(1, (len(rows) + 9) // 10)]]].sum())
            report[label][f"{name}_recall_at_top_10pct"] = chosen / int(target.sum()) if target.any() else None
    return report


@torch.inference_mode()
def scores(model, inputs):
    return torch.cat([model(batch) for batch in inputs.split(8192)]).cpu().numpy()


def train_network(x, targets, train, validation, *, device, epochs, width, rank):
    model = ContactMLP(x.shape[1], width).to(device)
    inputs, labels = (torch.as_tensor(array, device=device, dtype=torch.float32) for array in (x, targets))
    train = torch.as_tensor(np.flatnonzero(train), device=device)
    validation = torch.as_tensor(np.flatnonzero(validation), device=device)
    if len(train) == 0 or len(validation) == 0:
        raise ValueError("Both training and validation must have usable examples")
    model.center.copy_(inputs[train].mean(0))
    model.scale.copy_(inputs[train].std(0).clamp_min(1e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    if rank:
        valid = labels[train, :2] >= 0
        positives = (labels[train, :2] == 1).sum(0)
        class_weight = ((valid.sum(0) - positives) / positives.clamp_min(1)).sqrt().clamp(1, 30)
    else:
        changed = (labels[train, 0] == 1).sum()
        class_weight = ((len(train) - changed) / changed.clamp_min(1)).sqrt().clamp(1, 30)

    def loss(index):
        pred, y = model(inputs[index]), labels[index]
        if rank:
            known = y >= 0
            ce = F.binary_cross_entropy_with_logits(pred, y.clamp_min(0), pos_weight=class_weight, reduction="none")
            return ((ce * known).sum(0) / known.sum(0).clamp_min(1)).mean()
        logit, fraction = pred.unbind(-1)
        classification = F.binary_cross_entropy_with_logits(logit, y[:, 0], pos_weight=class_weight)
        removal = logit.sigmoid() * fraction.sigmoid()
        regression = F.smooth_l1_loss(removal, y[:, 1], reduction="none", beta=0.1)
        return classification + 3.0 * (regression * (1 + 7 * y[:, 0])).mean()

    best_score, best, history = float("inf"), None, []
    for epoch in range(epochs):
        order = train[torch.randperm(len(train), device=device)]
        for index in order.split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss(index).backward()
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            value = float(loss(validation))
        history.append(value)
        if not np.isfinite(value):
            raise ValueError("Training produced a non-finite validation loss")
        if value < best_score:
            best_score = value
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"{'ranker' if rank else 'corrector'} epoch {epoch + 1}/{epochs}, validation loss {value:.5f}", flush=True)
    model.load_state_dict(best)
    return model.eval(), {"best_epoch": int(np.argmin(history)) + 1, "validation_loss": history}


def replay_inputs(root, episodes, ranker):
    replay = []
    for episode in episodes:
        if episode["split"] == "analysis_only" or not episode["accepted_trajectory_passes_audit"]:
            continue
        path = root / "episodes" / episode["episode"]
        audit = read_json(path / "fold_ccd_summary.json")
        with np.load(path / "fold_trajectory.npz") as mesh:
            contact = ClothContacts(mesh["rest"], mesh["edges"], mesh["faces"], mesh["pinned"])
        with np.load(path / "fold_dat_trace.npz") as trace:
            frames, iterations = trace["frame"], trace["iteration"]
            current, proposal, accepted = (trace[name] for name in ("current", "proposed", "accepted"))
        differs = np.linalg.norm(accepted - proposal, axis=2).max(axis=1) > CHANGE_M
        stride = (frames % 24 == 0) & np.isin(iterations, (0, iterations.max()))
        sampled = np.union1d(np.flatnonzero(differs | stride), audit["unsafe_scale_limited_proposal_traces"]).astype(int)
        unsafe = set(audit["unsafe_scale_limited_proposal_traces"])
        for i in sampled:
            a, b, c = current[i], proposal[i], accepted[i]
            delta = b - a
            norm2 = np.einsum("ij,ij->i", delta, delta)
            removed = np.einsum("ij,ij->i", delta, b - c) / np.maximum(norm2, 1e-15)
            np.clip(removed, 0, 1, out=removed)
            mask = ~contact.pinned & (norm2 > MIN_MOVEMENT_M ** 2)
            changed = mask & (np.linalg.norm(c - b, axis=1) > CHANGE_M)
            replay.append((episode, contact, a.copy(), b.copy(), c.copy(), contact.vertex_inputs(a, b, ranker),
                           mask, np.column_stack((changed, removed)), i in unsafe))
        print(f"{episode['episode']}: {len(sampled)} clamped proposals prepared, {len(unsafe)} unsafe", flush=True)
    return replay


def audit_replay(replay, model):
    counters = defaultdict(Counter)
    for episode, contact, a, b, teacher, x, valid, y, known_unsafe in replay:
        if episode["split"] in ("train", "validation"):
            continue
        value = scores(model, torch.as_tensor(x, device=model.center.device))
        probability = torch.from_numpy(value).sigmoid().numpy()
        removal = probability[:, 0] * probability[:, 1]
        removal[contact.pinned] = 0.0
        student = a + (b - a) * (1 - removal[:, None])
        unsafe = not contact.is_safe(a, b)
        if unsafe != known_unsafe:
            raise ValueError(f"Archive CCD changed for {episode['episode']}")
        student_safe = contact.is_safe(a, student)
        teacher_safe = contact.is_safe(a, teacher)
        route = "proposal" if not unsafe else "student" if student_safe else "teacher" if teacher_safe else "held"
        guarded = {"proposal": b, "student": student, "teacher": teacher, "held": a}[route]
        changed = valid & y[:, 0].astype(bool)
        for group in (episode["split"], "all_held_out"):
            c = counters[group]
            c.update({"trial_paths": 1, "unsafe_proposed": int(unsafe), "unsafe_student": int(not student_safe),
                      "unsafe_teacher": int(not teacher_safe), "unsafe_guarded": int(not contact.is_safe(a, guarded)),
                      f"guarded_by_{route}": 1, "teacher_adjusted_vertices": int(changed.sum()),
                      "teacher_error_before_sum_mm": float(np.linalg.norm((b - teacher)[changed], axis=1).sum() * 1000),
                      "teacher_error_after_sum_mm": float(np.linalg.norm((student - teacher)[changed], axis=1).sum() * 1000)})
    for result in counters.values():
        count = result["teacher_adjusted_vertices"]
        for stage in ("before", "after"):
            error = result.pop(f"teacher_error_{stage}_sum_mm")
            result[f"teacher_adjusted_vertices_error_{stage}_mm"] = error / count if count else None
        for route in ("proposal", "student", "teacher", "held"):
            result.setdefault(f"guarded_by_{route}", 0)
    return counters


def model_record(model):
    return {"inputs": model.center.numel(), "width": model.layers[0].out_features,
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--swept-features", action="store_true", help="Include intermediate geometric distance features")
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("epochs must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    manifest = read_json(args.dataset / "dataset_manifest.json")
    splits = manifest["splits_in_id_order"]
    with np.load(args.dataset / "contact_pairs.npz") as archive:
        data = {name: archive[name] for name in archive.files}
    x = rank_inputs(data["features"], swept=args.swept_features)
    y = np.column_stack((np.where(data["target_enter_3mm_valid"], data["target_enter_3mm"], -1),
                         data["target_intersect_0mm"]))
    masks = {split: data["split_id"] == i for i, split in enumerate(splits)}
    ranker, rank_history = train_network(x, y, masks["train"], masks["validation"], device=args.device,
                                         epochs=args.epochs, width=48, rank=True)
    rank_scores = scores(ranker, torch.as_tensor(x, device=args.device))
    rank_report = {split: ranking_report(data, mask, rank_scores) for split, mask in masks.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "rank_metrics.json", rank_report)
    replay = replay_inputs(args.dataset, manifest["episodes_in_index_order"], ranker)
    fit = [row for row in replay if row[0]["split"] in ("train", "validation")]
    vertex_x = np.concatenate([row[5][row[6]] for row in fit])
    vertex_y = np.concatenate([row[7][row[6]] for row in fit])
    train_mask = np.concatenate([np.full(row[6].sum(), row[0]["split"] == "train") for row in fit])
    corrector, correction_history = train_network(vertex_x, vertex_y, train_mask, ~train_mask, device=args.device,
                                                  epochs=args.epochs, width=32, rank=False)
    checkpoint = {"models": {"ranker": model_record(ranker), "corrector": model_record(corrector)}, "seed": SEED}
    torch.save(checkpoint, args.output / "contact_student.pt")
    report = {"seed": SEED, "swept_features": args.swept_features,
              "device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
              "parameters": {name: sum(p.numel() for p in model.parameters()) for name, model in
                             (("ranker", ranker), ("corrector", corrector))},
              "fitting_vertex_examples": {"train": int(train_mask.sum()), "validation": int((~train_mask).sum()),
                                         "train_dat_changed": int(vertex_y[train_mask, 0].sum())},
              "fitting": {"ranker": rank_history, "corrector": correction_history},
              "rank": rank_report, "step_replay": audit_replay(replay, corrector)}
    write_json(args.output / "student_metrics.json", report)
    print(dict(report["step_replay"]["all_held_out"]), flush=True)


if __name__ == "__main__":
    main()
