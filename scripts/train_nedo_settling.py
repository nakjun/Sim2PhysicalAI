"""Fine-tune the five-update optimizer on long contact and settling rollouts."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import firwin
import torch
from torch.nn import functional as F

from analyze_nedo_jitter import rest_area_weights
from benchmark_nedo_compact import PUBLIC, make_case, rollout_quality, startup_quality
from benchmark_nedo_speed_jitter import evaluation_windows, quality_metrics, stable_free_area
from evaluate_nedo_endtoend import archive
from nedo_compact import OUTPUT, ROOT, load_optimizer
from run_nedo_robot_four_layer import write_json
from train_nedo_startup import ITERATIONS, capture_rollout, window_loss


BASELINE = OUTPUT / "startup-stability" / "trained5" / "student.pt"
DESTINATION = OUTPUT / "settling-stability"
TRAIN = ("r13_g02", "diffcloth-tshirt-offset", "diffcloth-fabric-mesh-oblique", "codim-mat-offset",
         "garmentcode-shirt-offset", "garmentcode-dress-oblique", "garmentcode-hoody-cross")
VALIDATION = ("codim-sheet-cross", "codim-sheet-offset", "codim-sheet-mesh-oblique")
SUPPORT_Y_M = -.010


def phases(geometry):
    if "phase" not in geometry:
        return None
    return geometry["phase_names"][geometry["phase"]]


def scene_for(case, entries, split):
    entry = entries[case]
    if entry["split"] != split:
        raise ValueError(f"Unexpected data split for {case}")
    sim, geometry = make_case(case, entries)
    stored = archive(ROOT / entry["path"])
    teacher = torch.as_tensor(stored["positions"], dtype=torch.float32, device="cuda")
    return sim, geometry, teacher


def draw_windows(geometry, horizon, epoch, rng, *, mixed=False):
    end = len(geometry["time_s"]) - horizon - 1
    phase = phases(geometry)
    startup = int(rng.integers(0, min(end, 50) + 1))
    if phase is None:
        if mixed and end > 50:
            return [(startup, "startup"), (int(rng.integers(50, end + 1)), "manipulation")]
        return [(startup, "startup")]
    release = int(np.flatnonzero(phase == "settle")[0])
    if not np.any(phase == "handoff"):
        motion = np.flatnonzero(phase == "manipulation")
        motion_start = int(rng.choice(motion)) if len(motion) else startup
        settle_low = min(max(1, release - 8), end)
        settle = int(rng.integers(settle_low, end + 1))
        return [(min(motion_start, end), "manipulation"), (settle, "settling")]
    handoff = int(np.flatnonzero(phase == "handoff")[0])
    event = handoff if epoch % 2 == 0 else startup
    settle = np.clip(release + rng.integers(-18, 12), 0, end)
    return [(min(event, end), "handoff" if epoch % 2 == 0 else "startup"), (int(settle), "settling")]


@torch.no_grad()
def student_seed(sim, model, frame):
    controls = sim.controls
    finish = sim.solver.finish
    result = None

    def record(state):
        nonlocal result
        finish(state)
        if state.frame == frame:
            result = state.positions.clone(), state.velocity.clone(), state.history.clone()

    sim.controls = controls[:frame]
    sim.solver.finish = record
    try:
        sim.run(model, ITERATIONS, capture_update=False)
    finally:
        sim.controls = controls
        sim.solver.finish = finish
    if result is None:
        raise RuntimeError("The student rollout did not reach the sampled state")
    return result


@torch.no_grad()
def teacher_branch(sim, reference, start, horizon, seed):
    from nedo.state import State

    pos, velocity, _ = seed
    solver = sim.solver
    solver.network = sim.initial_network
    solver.network_update = sim.native_update
    solver.trace_enabled = False
    state = State(pos, velocity)
    rows = [pos]
    for frame in range(start + 1, start + horizon + 1):
        pinned, indices, control = sim.controls[frame - 1]
        solver.model.pinned.copy_(pinned)
        solver.pin_indices, solver.has_pins = indices, bool(indices.numel())
        solver.frame_index, solver.iteration_index = frame, -1
        solver.prepare(state, control)
        for iteration in range(10):
            solver.iteration_index = iteration
            solver.accept(state, solver.iterate(state, control, compute_energy=False))
        solver.finish(state)
        rows.append(state.positions)
    result = reference.clone()
    if start:
        result[start - 1] = pos - velocity * solver.model.config.dt
    result[start:start + horizon + 1] = torch.stack(rows)
    return result


def settling_loss(pred, ref, free, weights, kernel, spectral_weight, collision_weight, support_y=SUPPORT_Y_M):
    residual = (pred - ref) * 1000
    result = residual.new_zeros(())
    stable = free.all(dim=0)
    if spectral_weight and stable.any():
        history = residual[:, stable].permute(1, 2, 0).reshape(-1, 1, len(pred))
        filtered = F.conv1d(history, kernel).reshape(-1, 3, len(pred) - kernel.numel() + 1)
        penalty = F.smooth_l1_loss(filtered, torch.zeros_like(filtered), reduction="none", beta=.10)
        area = weights[stable]
        result = spectral_weight * (area * penalty.mean(dim=(1, 2))).sum() / area.sum().clamp_min(1e-8)
        # Track the teacher's low-frequency settling motion as well.
        velocity_error = torch.diff(residual[:, stable], dim=0)
        result = result + .25 * spectral_weight * F.smooth_l1_loss(
            velocity_error, torch.zeros_like(velocity_error), beta=.10)

    if collision_weight and support_y is not None:
        inside = (pred[..., 0] >= -.35) & (pred[..., 0] <= 0) & (pred[..., 2].abs() <= .335)
        active = free & inside & (ref[..., 1] >= support_y - 1e-5)
        depth_mm = ((support_y - pred[..., 1]) * 1000).relu() * active
        support = depth_mm.mean() + .25 * depth_mm.amax()
        result = result + collision_weight * support
    return result


def layer_gap_loss(pred, ref, free, pairs):
    if pairs is None:
        return pred.new_zeros(())
    first, second = pairs
    teacher = ref[:, first] - ref[:, second]
    gap = teacher.norm(dim=-1)
    direction = teacher / gap.clamp_min(1e-6)[..., None]
    actual = ((pred[:, first] - pred[:, second]) * direction).sum(dim=-1)
    active = (free[:, first] | free[:, second]) & (gap < .018) & (gap > .001)
    shortfall = ((gap - actual - .0003) * 1000).relu() * active
    return shortfall.sum() / active.sum().clamp_min(1)


@torch.no_grad()
def near_layers(reference, rest):
    source = torch.arange(0, len(rest), max(1, len(rest) // 128), device=rest.device)
    distant_in_material = torch.cdist(rest[source], rest) >= .045
    gap, neighbor = torch.cdist(reference[source], reference).masked_fill(~distant_in_material, torch.inf).min(dim=1)
    close = (gap > .001) & (gap < .018)
    return source[close], neighbor[close]


def window_objective(sim, reference, start, horizon, phase, spectral, contacts, support_y=SUPPORT_Y_M):
    free = torch.as_tensor(~sim.masks[start:start + horizon + 1], device="cuda")
    area = rest_area_weights(sim.rest, sim.faces, np.ones(len(sim.rest), dtype=bool))
    weights = torch.as_tensor(area, device="cuda", dtype=torch.float32)
    coefficients = -firwin(15, 20, fs=300)
    coefficients[len(coefficients) // 2] += 1
    kernel = torch.as_tensor(coefficients, device="cuda", dtype=torch.float32).view(1, 1, -1)
    phase_weight = {"startup": .15, "handoff": .40, "manipulation": .40, "settling": 1.0}[phase]
    pairs = near_layers(reference[start + horizon // 2], sim.solver.model.rest) if contacts else None

    def evaluate(pred, teacher):
        return (settling_loss(pred, teacher, free, weights, kernel, spectral * phase_weight, contacts, support_y)
                + contacts * .50 * layer_gap_loss(pred, teacher, free, pairs))

    return evaluate


def verify(model, validation):
    results = {}
    model.eval()
    for name, (sim, geometry, teacher, windows, weights) in validation.items():
        pred = capture_rollout(sim, model, ITERATIONS, capture_update=True)
        motion = quality_metrics(pred, teacher, sim, geometry, windows, weights, 300)
        quality = rollout_quality(sim, geometry, pred, teacher)
        late = motion["by_cutoff_hz"]["20"]["settling"]
        start = motion["by_cutoff_hz"]["20"]["startup"]["rms_mm"]
        settle_speed = motion["settling_speed_rms_mm_s"]
        grip, shape = motion["peak_active_grip_error_mm"], motion["shape_error_p95_mm"]
        layers = quality["final_stack"]["match_ratio"]
        score = (np.log1p(late["rms_mm"] / .03) + .35 * np.log1p(late["p95_mm"] / .06)
                 + .20 * np.log1p(settle_speed / 35) + .20 * np.log1p(start / .08)
                 + .50 * np.log1p(shape / 10) + .50 * np.log1p(grip / .5) + 2 * (1 - layers))
        results[name] = {"score": float(score), "settling_mm": late["rms_mm"], "settling_p95_mm": late["p95_mm"],
                         "settling_mm_s": settle_speed, "startup_mm": start, "grip_mm": grip, "shape_p95_mm": shape,
                         "match_ratio": layers, "startup_edge_ratio": quality["startup"]["first_333_ms"]["edge_peak_ratio"]}
    return float(np.mean([row["score"] for row in results.values()])), results


def save_checkpoint(output, filename, base, model, floor, epoch, stage, options):
    path = output / filename
    temporary = path.with_suffix(".part")
    torch.save(base | {"network": model.state_dict(), "minimum_step_m": floor, "epoch": epoch,
                       "physical_iterations": ITERATIONS, "settling_stage": stage,
                       "settling_options": options}, temporary)
    temporary.replace(path)


def validation_scenes(entries):
    result = {}
    for name in VALIDATION:
        sim, geometry, _ = scene_for(name, entries, "validation")
        teacher = capture_rollout(sim, None, 10, capture_update=True)
        _, windows = evaluation_windows(geometry)
        weights = stable_free_area(sim.rest, sim.faces, sim.masks, 15)
        result[name] = sim, geometry, teacher, windows, weights
    return result


def probe_scale_floor(model, validation, output):
    report = {}
    for name, (sim, geometry, teacher, windows, weights) in validation.items():
        report[name] = {}
        for floor in (.10, .05, 0.):
            model.minimum_step_m = floor * .001
            rows = []
            for _ in range(2):
                pred = capture_rollout(sim, model, ITERATIONS, capture_update=True)
                row = quality_metrics(pred, teacher, sim, geometry, windows, weights, 300)
                row["startup_geometry"] = startup_quality(sim, pred, teacher, 1 / 300)
                rows.append(row)
            report[name][str(floor)] = rows
            write_json(output / "floor-probe.json", report)


def select_checkpoint(start, validation, output):
    paths = {"v0.10": start} | {stage: output / f"{stage}.pt" for stage in ("long", "spectral", "contact")}
    methods = {key: load_optimizer(path) for key, path in paths.items()}
    scores = {label: [] for label in paths}
    order = list(paths)
    for repeat in range(3):
        for label in order[repeat:] + order[:repeat]:
            score, rows = verify(methods[label], validation)
            scores[label].append({"score": score, "cases": rows})
    median = {label: float(np.median([run["score"] for run in rows])) for label, rows in scores.items()}
    selected = min((key for key in paths if key != "v0.10"), key=median.__getitem__)
    checkpoint = paths[selected].read_bytes()
    temporary = output / "candidate.part"
    temporary.write_bytes(checkpoint)
    temporary.replace(output / "candidate.pt")
    report = {"selected": selected, "selected_sha256": sha256(checkpoint).hexdigest(),
              "median_validation_score": median, "runs": scores}
    write_json(output / "selection.json", report)
    print("validation selection", selected, median, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("train", "probe-floor", "select"), default="train")
    parser.add_argument("--dataset", type=Path, default=PUBLIC / "dataset.json")
    parser.add_argument("--start", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--floor-mm", type=float, default=.10)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", nargs=3, type=int, default=(3, 6, 3), metavar=("LONG", "SPECTRAL", "CONTACT"))
    args = parser.parse_args()
    if any(count <= 0 for count in args.epochs) or not 0 <= args.floor_mm <= 1.5 or args.lr <= 0:
        parser.error("Each stage needs at least one epoch, a valid scale floor, and a positive learning rate")
    torch.set_num_threads(1)
    torch.manual_seed(612)
    rng = np.random.default_rng(612)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    manifest = json.loads(args.dataset.read_text(encoding="utf-8"))
    entries = {r["name"]: r for r in manifest["episodes"] if r.get("eligible")}
    validation = validation_scenes(entries)
    if args.phase == "select":
        select_checkpoint(args.start, validation, args.output)
        return
    model = load_optimizer(args.start)
    if args.phase == "probe-floor":
        probe_scale_floor(model, validation, args.output)
        return
    mixed = "train_episodes" in manifest
    train_names = tuple(manifest.get("train_episodes", TRAIN))
    if not train_names or len(set(train_names)) != len(train_names) or any(
            name not in entries or entries[name]["split"] != "train" for name in train_names):
        raise ValueError("The training manifest must list unique eligible training episodes")
    training = None if mixed else [scene_for(case, entries, "train") for case in train_names]
    baseline = torch.load(args.start, map_location="cpu", weights_only=True)
    model.minimum_step_m = args.floor_mm * .001
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.)
    report = {"base_sha256": sha256(args.start.read_bytes()).hexdigest(), "dataset_sha256": sha256(args.dataset.read_bytes()).hexdigest(),
              "steps_per_physics_frame": ITERATIONS, "minimum_step_mm": args.floor_mm, "lr": args.lr, "seed": 612,
              "train": train_names, "validation": VALIDATION, "stage_epochs": args.epochs, "epochs": []}
    initial, rows = verify(model, validation)
    report["initial_validation"] = {"score": initial, "cases": rows}
    write_json(args.output / "training.json", report)
    print("initial validation", initial, flush=True)
    start_time = perf_counter()
    epoch = 0
    best = float("inf")
    configurations = ("long", "spectral", "contact")

    for stage, count in zip(configurations, args.epochs):
        best_in_stage = float("inf")
        for stage_epoch in range(count):
            epoch += 1
            horizon = 24 if stage == "long" else (32 if stage == "spectral" else 48)
            spectral = 0. if stage == "long" else 4.0
            contacts = .65 if stage == "contact" else 0.
            options = {"horizon": horizon, "spectral_weight": spectral, "contact_weight": contacts}
            values = []
            branches = 0
            for order, index in enumerate(rng.permutation(len(train_names))):
                sim, geometry, reference = (scene_for(train_names[index], entries, "train") if mixed else training[index])
                support_y = None if mixed and geometry.get("floor_m", SUPPORT_Y_M) < -1 else SUPPORT_Y_M
                for start, phase in draw_windows(geometry, horizon, epoch, rng, mixed=mixed):
                    seed, target = None, reference
                    if stage == "contact" and phase == "settling" and order % 3 == stage_epoch % 3:
                        model.eval()
                        seed = student_seed(sim, model, start)
                        target = teacher_branch(sim, reference, start, horizon, seed)
                        branches += 1
                    model.train()
                    objective = (window_objective(sim, target, start, horizon, phase, spectral, contacts, support_y)
                                 if spectral or contacts else None)
                    optimizer.zero_grad(set_to_none=True)
                    loss = window_loss(sim, model, target, start, horizon, seed, sequence_loss=objective)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                    optimizer.step()
                    values.append(float(loss.detach()))
            score, rows = verify(model, validation)
            record = {"epoch": epoch, "stage": stage, "options": options, "training_loss": float(np.mean(values)),
                      "student_seeded_teacher_windows": branches, "validation_score": score, "cases": rows}
            report["epochs"].append(record)
            save = partial(save_checkpoint, args.output, base=baseline, model=model, floor=model.minimum_step_m,
                           epoch=epoch, stage=stage, options=options)
            if score < best_in_stage:
                best_in_stage = score
                save(f"{stage}.pt")
            if score < best:
                best = score
                report["selected_training_epoch"] = epoch
                save("student.pt")
            report["training_seconds"] = perf_counter() - start_time
            write_json(args.output / "training.json", report)
            print(f"epoch {epoch} {stage} {horizon} steps, loss {record['training_loss']:.4f}, validation {score:.4f}",
                  {name: round(row["settling_mm"], 4) for name, row in rows.items()}, flush=True)


if __name__ == "__main__":
    main()
