"""Train and select a five-update compact model with no DAT in the student rollout."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from audit_cloth_pins import committed_guides
from benchmark_nedo_speed_jitter import evaluation_windows, motion_metrics, stable_free_area
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import archive
from nedo_compact import FiveUpdateCloth, LEARNED_REFINEMENTS, OUTPUT as COMPACT, load_optimizer
from run_nedo_fold import WEIGHTS
from run_nedo_robot_four_layer import audit_reference, write_json
from train_nedo_mixed import MIXED
from train_nedo_settling import near_layers, window_objective
from train_nedo_startup import capture_rollout, window_loss
from train_nedo_endtoend import ROOT
from train_public_cloth import MANIFESTS, PUBLIC


RUN = MIXED / "v0.13" / "trained"
START = COMPACT / "settling-stability" / "candidate.pt"


@dataclass(frozen=True)
class TrainingStage:
    dataset: Path
    start: Path
    output: Path
    epochs: int = 12
    seed: int = 95
    inertial_blend: float | None = None
    energy_weight: float = 0.

    def __post_init__(self):
        if self.epochs < 1 or self.energy_weight < 0 or not np.isfinite(self.energy_weight):
            raise ValueError("--epochs must be positive and --energy-weight must be finite and nonnegative")
        if self.inertial_blend is not None and not 0. <= self.inertial_blend <= 1.:
            raise ValueError("--inertial-blend must be within [0, 1]")


def make_scene(row, model):
    data = archive(ROOT / row["path"])
    masks = np.broadcast_to(data["pinned"], data["positions"].shape[:2]).copy()
    targets = data["pin_targets"]
    if "guide_reference" in data and "grip_ids" in data:
        targets = committed_guides(data)
    elif targets.shape != data["positions"].shape:
        dense = np.zeros_like(data["positions"])
        dense[:, masks[0]] = targets
        targets = dense
    sim = FiveUpdateCloth(data["rest"], data["faces"], targets, masks, model)
    reference = torch.as_tensor(data["positions"], device="cuda")
    return sim, data, reference


def load_probes(names):
    """Keep distinct vertex-face and edge-edge stencils in the contact curriculum."""
    sources = {}
    for directory, _ in MANIFESTS + ((PUBLIC / "phase-local-probes", "local"),):
        for row in json.loads((directory / "manifest.json").read_text(encoding="utf-8")):
            if row["name"] not in names or row["split"] != "train":
                continue
            with np.load(directory / row["path"]) as probe:
                record = tuple(probe[k] for k in ("frame", "ids", "weights"))
                if len(record[0]):
                    sources.setdefault(row["name"], []).append(record)
    return sources


def choose_window(data, count, epoch, rng, probes):
    horizon = 8 if epoch <= count / 3 else 12 if epoch <= 2 * count / 3 else 16
    limit = len(data["time_s"]) - horizon - 1
    if epoch % 4 == 1:
        return int(rng.integers(0, min(36, limit) + 1)), horizon, "startup", None
    if probes and epoch % 4 in (0, 2):
        frames, vertices, weights = probes[rng.integers(len(probes))]
        center = int(rng.choice(frames))
        start = int(np.clip(center - horizon // 2, 0, limit))
        hits = np.flatnonzero((frames >= start) & (frames <= start + horizon))
        selected = rng.choice(hits, size=min(16, len(hits)), replace=False)
        return start, horizon, "manipulation", (vertices[selected], weights[selected])
    if epoch % 4 == 3 and "phase_names" in data:
        phase = data["phase_names"][data["phase"][:limit + 1]]
        hold = np.flatnonzero(np.isin(phase, ("settle", "first_hold", "second_hold")))
        if len(hold):
            return int(rng.choice(hold)), horizon, "settling", None
    return int(rng.integers(0, limit + 1)), horizon, "manipulation", None


def clearance_stencils(sim, reference, start, horizon, probes):
    one, two = near_layers(reference[start + horizon // 2], sim.solver.model.rest)
    pairs = torch.stack((one, two, one, two), dim=1)
    weights = reference.new_tensor([1., -1., 0., 0.]).expand_as(pairs)
    if probes is not None:
        ids, bary = (torch.as_tensor(x, device="cuda") for x in probes)
        pairs = torch.cat((pairs, ids))
        weights = torch.cat((weights, bary))

    def loss(candidate, truth, frame, fixed):
        goal = (truth[pairs] * weights[..., None]).sum(1)
        gap = goal.norm(dim=-1)
        direction = F.normalize(goal, dim=-1, eps=1e-6)
        predicted_gap = ((candidate[pairs] * weights[..., None]).sum(1) * direction).sum(-1)
        live = ~fixed[pairs].all(1) & (gap > .00015) & (gap < .012)
        depth = ((gap - .0002 - predicted_gap) * 1000).relu()
        loss_value = F.smooth_l1_loss(depth, torch.zeros_like(depth), beta=.3, reduction="none")
        return 2. * (loss_value * live).sum() / live.sum().clamp_min(1)

    return loss


@torch.no_grad()
def roll_in(sim, reference, end, frames):
    from nedo.state import State

    start = end - frames
    solver = sim.solver
    solver.trace_enabled = False
    dt = solver.model.config.dt
    velocity = (reference[start] - reference[start - 1]) / dt if start else torch.zeros_like(reference[0])
    state = State(reference[start], velocity)
    for fixed, ids, control in sim.controls[start:end]:
        solver.model.pinned.copy_(fixed)
        solver.pin_indices, solver.has_pins = ids, bool(ids.numel())
        solver.prepare(state, control)
        for _ in range(LEARNED_REFINEMENTS):
            solver.accept(state, solver.iterate(state, control, compute_energy=False))
        solver.finish(state)
    return state.positions, state.velocity, state.history


def validate(model, rows):
    model.eval()
    result = {}
    for row in rows:
        sim, data, _ = make_scene(row, model)
        prediction = capture_rollout(sim, model, LEARNED_REFINEMENTS, capture_update=True)
        shape = ((prediction - data["positions"]) ** 2).sum(axis=-1)
        error = float(1000 * np.sqrt(shape[~sim.masks].mean()))
        audit = audit_reference(prediction, sim.rest, sim.faces, sim.edges)
        if "phase_names" in data:
            _, windows = evaluation_windows(data)
        else:
            # Single folds use the last fifth for validation of the residual motion.
            tick = data["time_s"]
            _, windows = evaluation_windows({"time_s": tick, "spec": {"duration_s": .8 * float(tick[-1])}})
        weights = stable_free_area(sim.rest, sim.faces, sim.masks, 15)
        motion = motion_metrics(prediction, windows, weights, 300)["by_cutoff_hz"]["20"]
        result[row["name"]] = {"unsafe_paths": len(audit["unsafe_committed_frame_segments"]),
                               "paths": audit["segments_checked"], "intersecting_poses": len(audit["pose_intersections_frames"]),
                               "rmse_mm": error, "start_jitter_mm": motion["startup"]["rms_mm"],
                               "hold_jitter_mm": motion["settling"]["rms_mm"]}
    return result


def score(results, baseline):
    unsafe = np.mean([row["unsafe_paths"] / row["paths"] for row in results.values()])
    shape, jitter = (np.mean([row[key] / max(baseline[name][key], .0001) for name, row in results.items()])
                     for key in ("rmse_mm", "hold_jitter_mm"))
    return float(unsafe + .35 * max(0., shape - 1.05) + .08 * max(0., jitter - 1.1))


def save_checkpoint(path, model, config, epoch):
    temp = path.with_suffix(".tmp.pt")
    torch.save({"config": config, "network": model.state_dict(), "physical_iterations": LEARNED_REFINEMENTS,
                "minimum_step_m": model.minimum_step_m, "training_epoch": epoch, "dat": False,
                "inertial_blend": model.inertial_blend}, temp)
    temp.replace(path)


def configure_optimizers(model, energy_weight):
    if not energy_weight:
        return (torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.),), 1, 2e-6

    heads = {id(parameter) for head in (model.direction_head, model.scale_head)
             for parameter in head[-1].parameters()}
    matrices, other = [], []
    for parameter in model.parameters():
        group = matrices if parameter.ndim == 2 and id(parameter) not in heads else other
        group.append(parameter)
    optimizers = (
        torch.optim.Muon(matrices, lr=1e-4, weight_decay=1e-6, adjust_lr_fn="match_rms_adamw"),
        torch.optim.AdamW(other, lr=1e-4, weight_decay=1e-6),
    )
    return optimizers, 8, 1e-7


def training_window(model, scene, probes, epochs, epoch, rng, energy_weight):
    sim, data, reference = scene
    frame, horizon, phase, stencils = choose_window(data, epochs, epoch, rng, probes)
    seed = roll_in(sim, reference, frame, min(frame, 8)) if frame and epoch > epochs / 3 else None
    support = float(data["floor_m"]) if "floor_m" in data else -10.
    extra = (window_objective(sim, reference, frame, horizon, phase, .65, .3,
                              support if support > -1 else None) if horizon >= 16 else None)
    penalty = clearance_stencils(sim, reference, frame, horizon, stencils) if horizon >= 12 else None
    loss = window_loss(sim, model, reference, frame, horizon, seed, sequence_loss=extra,
                       clearance_loss=penalty, energy_weight=energy_weight)
    return loss, horizon, phase


def train(args: TrainingStage):
    """Run one stage and save the best checkpoint on its validation baseline."""
    args.output.mkdir(parents=True, exist_ok=True)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    manifest = json.loads(args.dataset.read_text(encoding="utf-8"))
    rows = {row["name"]: row for row in manifest["episodes"] if row["eligible"]}
    train_rows, valid_rows = (tuple(rows[n] for n in manifest[key + "_episodes"]) for key in ("train", "validation"))
    if any(row["split"] != key for batch, key in ((train_rows, "train"), (valid_rows, "validation")) for row in batch):
        raise ValueError("The manifest train/validation lists disagree with its splits")
    if len({row["name"] for row in train_rows + valid_rows}) != len(train_rows) + len(valid_rows):
        raise ValueError("The manifest train/validation lists must contain unique episode names")

    probes = load_probes({row["name"] for row in train_rows})
    model = load_optimizer(args.start)
    checkpoint = torch.load(args.start, weights_only=True, map_location="cpu")
    model.inertial_blend = args.inertial_blend if args.inertial_blend is not None else checkpoint.get("inertial_blend", .95)
    teacher = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    parameters = sum(p.numel() for p in model.parameters())
    teacher_parameters = sum(p.numel() for p in teacher["network"].values())
    if parameters >= teacher_parameters:
        raise ValueError("The student must have fewer parameters than NeDO")
    print(f"{parameters:,} parameters / {teacher_parameters:,} teacher; {LEARNED_REFINEMENTS} updates, no DAT", flush=True)
    start = perf_counter()
    baseline = validate(model, valid_rows)
    print("Baseline", json.dumps(baseline), flush=True)
    report = {"parameters": parameters, "teacher_parameters": teacher_parameters, "baseline": baseline,
              "calls_per_step": LEARNED_REFINEMENTS, "dat": False, "gpu": torch.cuda.get_device_name(),
              "inertial_blend": model.inertial_blend,
              "seed": args.seed, "train": [r["name"] for r in train_rows], "epochs_requested": args.epochs,
              "dataset_sha256": sha256(args.dataset.read_bytes()).hexdigest(),
              "start_sha256": sha256(args.start.read_bytes()).hexdigest(), "validation": []}
    save_checkpoint(args.output / "baseline.pt", model, checkpoint["config"], 0)
    optimizers, accumulation, final_lr = configure_optimizers(model, args.energy_weight)
    updates = (len(train_rows) + accumulation - 1) // accumulation
    schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(o, updates * args.epochs, eta_min=final_lr)
                 for o in optimizers]
    report.update(energy_weight=args.energy_weight, optimizer=[type(o).__name__ for o in optimizers],
                  learning_rates=[optimizers[0].param_groups[0]["lr"], final_lr],
                  gradient_accumulation=accumulation, updates_per_epoch=updates)
    best = float("inf")
    visits = Counter()
    all_phases = Counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, phases = [], Counter()
        for visit, index in enumerate(rng.permutation(len(train_rows))):
            if visit % accumulation == 0:
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
            row = train_rows[index]
            scene = make_scene(row, model)
            loss, horizon, phase = training_window(model, scene, probes.get(row["name"]), args.epochs,
                                                   epoch, rng, args.energy_weight)
            actual_batch = min(accumulation, len(train_rows) - (visit // accumulation) * accumulation)
            (loss / actual_batch).backward()
            if (visit + 1) % accumulation == 0 or visit + 1 == len(train_rows):
                torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                for optimizer, schedule in zip(optimizers, schedules):
                    optimizer.step()
                    schedule.step()
            losses.append(float(loss.detach()))
            visits[row["name"]] += 1
            phases[phase] += 1
        all_phases.update(phases)
        print(f"Epoch {epoch}/{args.epochs} | {horizon} steps | loss {np.mean(losses):.6f} | {perf_counter()-start:.1f}s", flush=True)
        if epoch % 3 and epoch != args.epochs:
            continue
        results = validate(model, valid_rows)
        value = score(results, baseline)
        report["validation"].append({"epoch": epoch, "score": value, "cases": results, "windows": dict(phases)})
        report.update(episode_visits=dict(visits), phases=dict(all_phases), seconds=perf_counter() - start)
        if value < best:
            best = value
            save_checkpoint(args.output / "student.pt", model, checkpoint["config"], epoch)
            report["selected_epoch"] = epoch
        write_json(args.output / "training.json", report)
        print("Validation", epoch, value, json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=MIXED / "dataset.json")
    parser.add_argument("--start", type=Path, default=START)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=95)
    parser.add_argument("--inertial-blend", type=float, help="Fraction of the inertial prediction in the initial candidate")
    parser.add_argument("--energy-weight", type=float, default=0.,
                        help="Mix normalized incremental-potential gradients with the teacher targets")
    options = parser.parse_args()
    try:
        stage = TrainingStage(**vars(options))
    except ValueError as error:
        parser.error(str(error))
    train(stage)


if __name__ == "__main__":
    main()
