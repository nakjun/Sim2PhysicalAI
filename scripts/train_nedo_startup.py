"""Train the compact optimizer through five-update cloth rollouts."""

import argparse
import json
from math import exp, log
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from benchmark_nedo_compact import PUBLIC, make_case, startup_quality
from evaluate_nedo_endtoend import archive
from nedo_compact import LEARNED_REFINEMENTS, OUTPUT, lift_step_scale, load_optimizer
from run_nedo_robot_four_layer import write_json
from train_nedo_endtoend import ROOT


TRAIN = ("r09_g01", "r13_g02", "diffcloth-fabric-cross", "diffcloth-fabric-offset", "diffcloth-tshirt-offset",
         "codim-mat-offset", "garmentcode-shirt-offset", "garmentcode-dress-oblique")
VALIDATION = ("r13_g04", "codim-sheet-cross", "codim-sheet-offset")
ITERATIONS = LEARNED_REFINEMENTS
RECOMPUTE_VERTEX_THRESHOLD = 2048


def residual_backward(forward, proxy):
    """Use exact native values and pass derivatives through the supplied proxy."""
    return forward.detach() + (proxy - proxy.detach())


def window_loss(sim, model, reference, start, horizon, seed=None, sequence_loss=None, clearance_loss=None,
                energy_weight=0.):
    from nedo.state import History, State

    solver = sim.solver
    solver.network = model
    if energy_weight and solver.dat is not None:
        raise ValueError("Use the accepted learned proposal for the incremental-potential loss")
    solver.trace_enabled = False
    dt = solver.model.config.dt
    vel_scale = dt * exp(-solver.model.config.damping_rate * dt)
    edges = solver.model.edges
    src, dst = edges.unbind(-1)
    rest_length = (solver.model.rest[src] - solver.model.rest[dst]).norm(dim=-1).clamp_min(.002)
    if seed is None:
        pos = reference[start]
        vel = ((pos - reference[start - 1]) / dt if start else torch.zeros_like(pos))
        history = model.initial_history(pos[None])
    else:
        pos, vel, history = seed
    minimum = log(model.minimum_step_m) if model.minimum_step_m else None
    terms = []
    positions = [pos] if sequence_loss is not None else None
    recompute = len(sim.rest) >= RECOMPUTE_VERTEX_THRESHOLD and torch.is_grad_enabled()

    def neural_update(gradient, last_gradient, last_update, log_scale, fixed):
        history = History(last_gradient, last_update, log_scale)
        return model(gradient=gradient, history=history, pinned=fixed, graph=solver.graph)

    for frame in range(start + 1, start + horizon + 1):
        fixed, ids, control = sim.controls[frame - 1]
        solver.model.pinned.copy_(fixed)
        solver.pin_indices = ids
        solver.has_pins = bool(ids.numel())
        state = State(pos.detach(), vel.detach(), history=history.detach())
        solver.prepare(state, control)
        inertial = solver.constrain(pos + vel_scale * vel, control)
        initial = solver.initial_candidate(pos, inertial, control) if solver.start_from_committed else inertial
        candidate = residual_backward(state.candidate, initial)
        energy_direction = None
        energy_loss = candidate.new_zeros(())
        free = ~fixed
        for _ in range(ITERATIONS):
            state.candidate = candidate.detach()
            inputs = (solver.network_inputs(state, state.candidate) if energy_direction is None else
                      dict(gradient=energy_direction[None], history=history, pinned=fixed, graph=solver.graph))
            if recompute:
                update, proposed_history = checkpoint(neural_update, inputs["gradient"], history.last_gradient,
                                                      history.last_update, history.log_scale, fixed, use_reentrant=False)
            else:
                differentiable = inputs | {"history": history, "pinned": fixed}
                update, proposed_history = model(**differentiable)
            if minimum is not None:
                update, proposed_history = lift_step_scale(update, proposed_history, minimum)
            scale = proposed_history.log_scale.clamp_max(solver.max_log_scale)
            limited = update * (scale - proposed_history.log_scale).exp()
            trial = solver.constrain(candidate + limited[0], control)
            if solver.dat is None:
                next_candidate = trial
            else:
                accepted = solver._truncate(state, trial.detach())
                next_candidate = residual_backward(accepted, trial)
            if energy_weight:
                energy_direction = solver.energy.gradient(next_candidate.detach(), state.inertial, state.positions,
                                                          state.body_contact,
                                                          cloth_pairs=state.collision_snapshot.contacts)
                normalizer = energy_direction[free].norm(dim=-1).mean().clamp_min(1e-6)
                # The Warp potential's analytical derivative supplies the backward signal at this proposal.
                variation = (next_candidate - next_candidate.detach()) * 1000.
                energy_loss = energy_loss + (variation[free] * energy_direction[free]).sum(-1).mean() / normalizer
            history = History(proposed_history.last_gradient, (next_candidate - candidate)[None], scale)
            candidate = next_candidate
        truth = reference[frame]
        position = F.smooth_l1_loss(candidate[free] * 1000, truth[free] * 1000, beta=1)
        new_edge = (candidate[src] - candidate[dst]).norm(dim=-1)
        old_edge = (truth[src] - truth[dst]).norm(dim=-1)
        stretch = F.smooth_l1_loss(new_edge * 1000, old_edge * 1000, beta=.5)
        excess = ((new_edge - old_edge) / rest_length).relu()
        # The worst stretching edges must influence training even when the rest of the mesh is stable.
        tail = excess.topk(max(1, len(excess) // 50)).values.mean()
        displacement = candidate - pos
        desired = truth - reference[frame - 1]
        acceleration = displacement - dt * vel
        if frame >= 2:
            desired = desired - (reference[frame - 1] - reference[frame - 2])
        acceleration_loss = F.smooth_l1_loss(acceleration[free] * 1000, desired[free] * 1000, beta=.15)
        objective = position + .65 * stretch + 2 * tail + .35 * acceleration_loss
        objective = objective + energy_weight * energy_loss / ITERATIONS
        if clearance_loss is not None:
            objective = objective + clearance_loss(candidate, truth, frame, fixed)
        terms.append(objective)
        vel = displacement / dt
        pos = candidate
        if positions is not None:
            positions.append(pos)
    base = torch.stack(terms).mean()
    if positions is None:
        return base
    return base + sequence_loss(torch.stack(positions), reference[start:start + horizon + 1])


def capture_rollout(sim, model, iterations, *, seconds=None, capture_update=False):
    frames = [sim.rest.copy()]
    original_finish = sim.solver.finish
    controls = sim.controls

    def finish(state):
        original_finish(state)
        frames.append(state.positions.cpu().numpy().copy())

    sim.solver.finish = finish
    if seconds is not None:
        sim.controls = controls[:int(seconds / sim.solver.model.config.dt)]
    try:
        sim.run(model, iterations, capture_update=capture_update)
    finally:
        sim.solver.finish = original_finish
        sim.controls = controls
    return np.asarray(frames)


@torch.no_grad()
def roll_in_window(sim, model, teacher, horizon, rng):
    original_finish = sim.solver.finish
    controls = sim.controls
    states = []

    def finish(state):
        original_finish(state)
        states.append((state.positions.clone(), state.velocity.clone(), state.history.clone()))

    sim.solver.finish = finish
    sim.controls = controls[:200]
    try:
        sim.run(model, ITERATIONS)
    finally:
        sim.solver.finish = original_finish
        sim.controls = controls
    poses = torch.stack([s[0] for s in states])
    src, dst = sim.solver.model.edges.unbind(-1)
    size = (sim.solver.model.rest[src] - sim.solver.model.rest[dst]).norm(dim=-1).clamp_min(.002)
    stretch = ((poses[:, src] - poses[:, dst]).norm(dim=-1)
               - (teacher[1:len(states) + 1, src] - teacher[1:len(states) + 1, dst]).norm(dim=-1)) / size
    worst = stretch.amax(dim=1).cpu().numpy()
    # Start just before the first sustained rise, while the cloth can still recover in a short window.
    starts = np.flatnonzero((worst[20:] > .08) & (worst[20:] >= .2 * worst.max())) + 20
    index = max(0, int(starts[0]) - horizon // 2) if len(starts) else int(rng.integers(12, 155))
    return index + 1, states[index]


def episodes(entries, names, split):
    rows = {}
    for name in names:
        entry = entries[name]
        if entry["split"] != split:
            raise ValueError(f"Unexpected split for {name}")
        sim, _ = make_case(name, entries)
        data = archive(ROOT / entry["path"])
        rows[name] = sim, torch.as_tensor(data["positions"], device="cuda", dtype=torch.float32)
    return rows


def validate(model, validation, extended=False):
    results = {}
    with torch.no_grad():
        for name, (sim, reference) in validation.items():
            p = capture_rollout(sim, model, ITERATIONS, seconds=.8334 if extended else .3334)
            truth = reference[:len(p)].cpu().numpy()
            dt = sim.solver.model.config.dt
            results[name] = startup_quality(sim, p, truth, dt)
            if extended:
                results[name]["first_833_ms"] = startup_quality(sim, p, truth, dt, .8334)
    # Score the closed-loop shape and motion as well as overextension in local edges.
    def cost(row):
        return (row["free_rmse_mm"] + 2 * max(0, row["edge_extension_p99_mm"]) + 2 * (row["edge_peak_ratio"] - 1)
                + .01 * row["free_acceleration_p99_m_s2"])

    scores = [(.65 * cost(r) + .35 * cost(r["first_833_ms"])) if extended else cost(r) for r in results.values()]
    score = np.mean(scores)
    return float(score), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, default=OUTPUT / "width48" / "student.pt")
    parser.add_argument("--output", type=Path, default=OUTPUT / "startup-stability" / "trained5")
    parser.add_argument("--dataset", type=Path, default=PUBLIC / "dataset.json")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--floor-mm", type=float, default=.10)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--student-roll-in", action="store_true", help="Continue from the compact model's own reachable states")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 < args.floor_mm <= 1.5 or args.lr <= 0:
        parser.error("Provide positive training settings and a step floor up to 1.5 mm")
    torch.set_num_threads(1)
    torch.manual_seed(47)
    rng = np.random.default_rng(47)
    args.output.mkdir(parents=True, exist_ok=True)
    entries = {r["name"]: r for r in json.loads(args.dataset.read_text(encoding="utf-8"))["episodes"] if r.get("eligible")}
    training = episodes(entries, TRAIN, "train")
    validation = episodes(entries, VALIDATION, "validation")
    model = load_optimizer(args.start)
    model.minimum_step_m = args.floor_mm * .001
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr / 10)
    state = torch.load(args.start, weights_only=True, map_location="cpu")
    report = {"iterations": ITERATIONS, "minimum_step_mm": args.floor_mm, "initial_lr": args.lr,
              "dataset": str(args.dataset), "initial_checkpoint": str(args.start),
              "student_roll_in": args.student_roll_in,
              "train": list(training), "validation": list(validation), "epochs": []}
    best, initial = validate(model.eval(), validation, args.student_roll_in)
    report["initial_validation"] = {"score": best, "cases": initial}
    write_json(args.output / "training.json", report)
    print("Untrained five-iteration initialization", best, initial, flush=True)
    start_time = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        horizon = 8 if args.student_roll_in else 4 + 2 * ((epoch - 1) // 4)
        values = []
        roll_in_starts = {}
        for index in rng.permutation(len(training)):
            name, (sim, reference) = list(training.items())[index]
            highest = min(len(reference) - horizon - 1, 245)
            windows = [(int(rng.integers(0, 30)), None), (int(rng.integers(30, highest + 1)), None)]
            if args.student_roll_in:
                first, seed = roll_in_window(sim, model.eval(), reference, horizon, rng)
                model.train()
                roll_in_starts[name] = first
                windows.extend(((first, seed), (int(rng.integers(245, len(reference) - horizon)), None)))
            for first, seed in windows:
                optimizer.zero_grad(set_to_none=True)
                loss = window_loss(sim, model, reference, first, horizon, seed)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                optimizer.step()
                values.append(float(loss.detach()))
        schedule.step()
        score, cases = validate(model.eval(), validation, args.student_roll_in)
        row = {"epoch": epoch, "horizon": horizon, "train_loss": float(np.mean(values)), "score": score, "cases": cases}
        if args.student_roll_in:
            row["roll_in_start_frames"] = roll_in_starts
        report["epochs"].append(row)
        if score < best or (epoch == 1 and not args.student_roll_in):
            best = score
            temporary = args.output / "student.tmp.pt"
            torch.save(state | {"network": model.state_dict(), "minimum_step_m": model.minimum_step_m,
                                "physical_iterations": ITERATIONS, "epoch": epoch}, temporary)
            temporary.replace(args.output / "student.pt")
            report["selected_epoch"] = epoch
        report["training_seconds"] = perf_counter() - start_time
        write_json(args.output / "training.json", report)
        print(epoch, "horizon", horizon, "loss", row["train_loss"], "closed-loop score", score, flush=True)


if __name__ == "__main__":
    main()
