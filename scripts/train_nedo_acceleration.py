"""Distill GPU NeDO's convergence and projected warm starts from the training folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from build_nedo_contact_dataset import DEFAULT_OUTPUT, read_json, write_json
from nedo_acceleration import OUTPUT, ExitGate, FoldExperiment, WarmStart, topology
from run_nedo_fold import as_array, gripper_targets
from run_nedo_multires import CONDITIONS


SEED = 541
# Absolute tolerances make gate supervision comparable across grid sizes.
RMSE_M = 0.00008
MAX_ERROR_M = 0.00035
PIN_EXCESS_M = 0.00001
MAX_FALSE_EXIT = 0.02
DATA_VERSION = 2


class TeacherCapture:
    def __init__(self, reference):
        self.reference = reference
        self.features, self.targets, self.initial = [], [], []
        self.gate, self.gate_targets = [], []
        self.replay_difference = []

    def begin(self, exp, frame, state, control):
        if len(self.gate) != (frame - 1) * 2:
            raise ValueError("Training must capture both gate checks in every teacher frame")
        self.start, self.snapshot, self.control = state.candidate, state.collision_snapshot, control
        self.features.append(exp.warm_value(state, control))
        self.initial.append(self.start)
        self.mid = []

    def observe(self, feature, pose, k):
        self.gate.append(feature)
        self.mid.append(pose)

    def finish(self, exp, frame, state):
        final = state.positions
        self.replay_difference.append((final - self.reference[frame]).abs().max())
        delta = (final - self.start).clamp(-exp.dat_cap, exp.dat_cap)
        proposal = exp.solver.constrain(self.start + delta, self.control)
        projected = exp.solver.dat.project(self.snapshot, proposal, self.start).positions
        self.targets.append((projected - self.start) / exp.local_length[:, None])
        pin = exp.pin_targets[frame]
        teacher_pin = torch.linalg.vector_norm(final[exp.pin] - pin, dim=-1).max()
        for pose in self.mid:
            delta = torch.linalg.vector_norm((pose - final)[exp.free], dim=-1)
            error = torch.stack((delta.square().mean().sqrt(), delta.max(),
                                 torch.linalg.vector_norm(pose[exp.pin] - pin, dim=-1).max() - teacher_pin))
            self.gate_targets.append(error)

    def arrays(self):
        return {name: as_array(torch.stack(values)) for name, values in
                (("warm_input", self.features), ("warm_target", self.targets), ("warm_initial", self.initial),
                 ("gate_input", self.gate), ("gate_error_m", self.gate_targets), ("archive_delta_m", self.replay_difference))}


def collect(dataset, output, specs):
    store = output / "teacher-examples"
    store.mkdir(parents=True, exist_ok=True)
    for episode in specs:
        name = episode["episode"]
        path = store / f"{name}.npz"
        if path.is_file():
            with np.load(path) as cached:
                if int(cached["version"]) == DATA_VERSION:
                    continue
        folder = dataset / "episodes" / name
        with np.load(folder / "fold_trajectory.npz") as archive:
            reference = torch.as_tensor(archive["positions"], device="cuda")
        exp = FoldExperiment(episode["resolution"], episode["grip_vertex"], gripper_targets,
                             CONDITIONS["duration"], CONDITIONS["hold"])
        collector = TeacherCapture(reference)
        exp.rollout("fixed10", collect=collector)
        arrays = collector.arrays()
        if not all(np.isfinite(value).all() for value in arrays.values()):
            raise ValueError(f"Non-finite features in {name}")
        tmp = store / f"{name}.tmp.npz"
        np.savez_compressed(tmp, **arrays, version=DATA_VERSION, pinned=exp.pinned.numpy(),
                            rest=exp.rest.numpy(), edges=exp.edges, source=str(folder.relative_to(dataset)))
        tmp.replace(path)
        print(f"Captured {name}: {exp.steps} warm starts, {len(arrays['gate_input'])} exit checks", flush=True)


def read_examples(output, specs, device):
    data = {"train": [], "validation": []}
    for spec in specs:
        path = output / "teacher-examples" / f"{spec['episode']}.npz"
        with np.load(path) as pack:
            if int(pack["version"]) != DATA_VERSION:
                raise ValueError(f"Outdated rollout cache {path}")
            ids, weights, lengths = topology(pack["edges"], pack["rest"])
            batch = {name: torch.as_tensor(pack[name], device=device) for name in
                     ("pinned", "edges", "warm_input", "warm_target", "warm_initial", "gate_input", "gate_error_m")}
            batch["topology"] = (torch.as_tensor(ids, device=device), torch.as_tensor(weights, device=device))
            batch["length"] = torch.as_tensor(lengths, device=device)
            data[spec["split"]].append(batch)
    return data


def copy_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def fit_gate(data, device, epochs):
    gate = ExitGate().to(device)

    def arrays(split):
        x = torch.cat([b["gate_input"] for b in data[split]])
        e = torch.cat([b["gate_error_m"] for b in data[split]])
        y = (e <= e.new_tensor((RMSE_M, MAX_ERROR_M, PIN_EXCESS_M))).all(dim=1)
        return x, y

    train, y = arrays("train")
    validation, vy = arrays("validation")
    gate.center.copy_(train.mean(0))
    gate.scale.copy_(train.std(0).clamp_min(1e-5))
    loss = torch.nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.AdamW(gate.parameters(), lr=0.003)
    best, saved, history = float("inf"), None, []
    for epoch in range(epochs):
        gate.train()
        for ids in torch.randperm(len(train), device=device).split(256):
            optimizer.zero_grad(set_to_none=True)
            truth = y[ids]
            (loss(gate(train[ids]), truth.float()) * torch.where(truth, 1.0, 4.0)).mean().backward()
            optimizer.step()
        with torch.no_grad():
            value = float((loss(gate(validation), vy.float()) * torch.where(vy, 1.0, 4.0)).mean())
        history.append(value)
        if value < best:
            best, saved = value, copy_state(gate)
    gate.load_state_dict(saved)
    gate.eval()

    def select(values, thresholds):
        # Tune on validation only. Every pair is a 6- and 8-iteration check of one frame.
        values = values.reshape(-1, 2)
        labels = vy.reshape(-1, 2)
        candidates = []
        for threshold in thresholds:
            allowed = (values >= threshold) & (validation[:, 11].reshape(-1, 2) <= 0.0001)
            six = allowed[:, 0]
            eight = ~six & allowed[:, 1]
            missed = int((six & ~labels[:, 0]).sum() + (eight & ~labels[:, 1]).sum())
            exits = int(six.sum() + eight.sum())
            mean = float(10 - (4 * six.float() + 2 * eight.float()).mean())
            if missed / max(exits, 1) <= MAX_FALSE_EXIT:
                candidates.append((mean, missed, float(threshold), exits))
        return min(candidates)

    with torch.no_grad():
        gate_selected = select(gate(validation).sigmoid(), np.linspace(0.05, 1.001, 191))
        rule_selected = select(-validation[:, 1], np.r_[np.linspace(-0.02, 0, 161), 1.0])
    mean, mistakes, threshold, exits = gate_selected
    rule_mean, rule_mistakes, rule, rule_exits = rule_selected
    return gate, threshold, -rule, {"parameters": sum(p.numel() for p in gate.parameters()),
                                    "train_checks": len(y), "validation_checks": len(vy),
                                    "train_positive": int(y.sum()), "validation_positive": int(vy.sum()),
                                    "best_epoch": int(np.argmin(history)) + 1, "validation_loss": history,
                                    "validation_policy": {"threshold": threshold, "average_iterations": mean,
                                                          "early_exits": exits, "false_exits": mistakes},
                                    "validation_rule": {"threshold": -rule, "average_iterations": rule_mean,
                                                        "early_exits": rule_exits, "false_exits": rule_mistakes}}


def fit_warm(data, device, epochs):
    warm = WarmStart().to(device)
    torch.nn.init.zeros_(warm.head.weight)
    torch.nn.init.zeros_(warm.head.bias)
    sample = torch.cat([b["warm_input"][::4].reshape(-1, 15) for b in data["train"]])
    warm.center.copy_(sample.mean(0))
    warm.scale.copy_(sample.std(0).clamp_min(1e-5))
    optimizer = torch.optim.AdamW(warm.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)

    def loss(batch, frames):
        free = ~batch["pinned"]
        length = batch["length"][:, None]
        target = batch["warm_target"][frames] * length
        predicted = warm(batch["warm_input"][frames], batch["topology"]) * length
        predicted = predicted.clamp(-CONDITIONS["max_scale"], CONDITIONS["max_scale"])
        predicted = torch.where(free[:, None], predicted, target)
        local = F.smooth_l1_loss(1000 * predicted[:, free], 1000 * target[:, free], beta=0.05)
        a, b = batch["edges"].long().T
        # Regularize the edge changes toward the teacher's projected move.
        initial = batch["warm_initial"][frames]
        rest_vec = initial[:, a] - initial[:, b]
        edge_delta = torch.linalg.vector_norm(rest_vec + (predicted[:, a] - predicted[:, b]), dim=-1)
        edge_target = torch.linalg.vector_norm(rest_vec + (target[:, a] - target[:, b]), dim=-1)
        edges = F.smooth_l1_loss(1000 * edge_delta, 1000 * edge_target, beta=0.05)
        return local + 0.15 * edges

    best, saved, history = float("inf"), None, []
    for epoch in range(epochs):
        warm.train()
        for episode in torch.randperm(len(data["train"])).tolist():
            batch = data["train"][episode]
            for frames in torch.randperm(len(batch["warm_input"]), device=device).split(32):
                optimizer.zero_grad(set_to_none=True)
                loss(batch, frames).backward()
                torch.nn.utils.clip_grad_norm_(warm.parameters(), 2.0)
                optimizer.step()
        schedule.step()
        warm.eval()
        with torch.no_grad():
            value = float(torch.stack([loss(batch, slice(None, 4)) for batch in data["validation"]]).mean())
        history.append(value)
        if value < best:
            best, saved = value, copy_state(warm)
        if epoch == 0 or (epoch+1) % 10 == 0:
            print(f"Warm-start epoch {epoch+1}/{epochs}: validation loss {value:.6f}", flush=True)
    warm.load_state_dict(saved)
    with torch.no_grad():
        expected, predicted = [], []
        for batch in data["validation"]:
            free = ~batch["pinned"]
            scale = batch["length"][:, None]
            actual = (warm(batch["warm_input"], batch["topology"]) * scale).clamp(
                -CONDITIONS["max_scale"], CONDITIONS["max_scale"])
            target = batch["warm_target"] * scale
            expected.append(target[:, free].reshape(-1, 3))
            predicted.append(actual[:, free].reshape(-1, 3))
        expected, predicted = torch.cat(expected), torch.cat(predicted)
        before = 1000 * float(expected.square().sum(1).mean().sqrt())
        after = 1000 * float((predicted - expected).square().sum(1).mean().sqrt())
    return warm, {"parameters": sum(p.numel() for p in warm.parameters()),
                  "train_frames": sum(len(b["warm_input"]) for b in data["train"]),
                  "validation_frames": sum(len(b["warm_input"]) for b in data["validation"]),
                  "best_epoch": int(np.argmin(history)) + 1, "validation_loss": history,
                  "validation_zero_residual_rmse_mm": before, "validation_prediction_rmse_mm": after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or (args.collect_only and args.train_only):
        parser.error("Supply positive epochs and at most one phase flag")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    manifest = read_json(args.dataset / "dataset_manifest.json")
    specs = [e for e in manifest["episodes_in_index_order"] if e["split"] in ("train", "validation")
             and e["accepted_trajectory_passes_audit"]]
    if not args.train_only:
        collect(args.dataset, args.output, specs)
    if args.collect_only:
        return
    data = read_examples(args.output, specs, "cuda")
    gate, threshold, rule, gate_report = fit_gate(data, "cuda", args.epochs)
    print(json.dumps(gate_report["validation_policy"]), flush=True)
    warm, warm_report = fit_warm(data, "cuda", args.epochs)
    tmp = args.output / "student.tmp.pt"
    torch.save({"gate": copy_state(gate), "warm": copy_state(warm), "threshold": threshold, "rule": rule,
                "schema_version": DATA_VERSION, "seed": SEED}, tmp)
    tmp.replace(args.output / "student.pt")
    write_json(args.output / "training.json", {"seed": SEED, "epochs": args.epochs, "data_version": DATA_VERSION,
                                               "episodes": {key: [e["episode"] for e in specs if e["split"] == key]
                                                            for key in ("train", "validation")},
                                               "label_tolerance_m": {"position_rms": RMSE_M, "position_max": MAX_ERROR_M,
                                                                     "extra_pin_error": PIN_EXCESS_M},
                                               "gate": gate_report, "warm": warm_report})


if __name__ == "__main__":
    main()
