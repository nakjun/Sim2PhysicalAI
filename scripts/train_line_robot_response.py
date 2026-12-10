"""Adapt LiNE to robot contact using its physical potential on synthetic training motions."""

import argparse
from hashlib import sha256
from math import log
from pathlib import Path

import numpy as np
import torch

from check_nedo_fold import ipc
from nedo_compact import FiveUpdateCloth, LEARNED_REFINEMENTS, lift_step_scale, load_optimizer
from run_nedo_robot_four_layer import write_json
from train_nedo_startup import capture_rollout
from validate_line_robot_response import box_scene, evaluate


TRAIN_MOTIONS = (
    (10, False, (-.030, -.055, .031), (.064, .087, -.041), (.037, .012, .016)),
    (12, False, (.025, -.040, -.014), (-.075, .057, .034), (.014, .013, .037)),
    (10, True, (.050, -.031, .047), (-.088, .039, -.084), (.013, .018, .021)),
    (14, True, (-.050, -.041, -.031), (.081, .009, .051), (.015, .039, .010)),
    (12, True, (.007, -.014, -.044), (.029, -.060, .080), (.041, .015, .011)),
)


def collect_training_rollouts(model):
    from robot_cloth_contact import audit_robot_contact

    scenes = []
    for settings in TRAIN_MOTIONS:
        args, motion = box_scene(*settings)
        sim = FiveUpdateCloth(*args, model, body_motion=(motion["body_positions"], motion["body_faces"]),
                              body_surface_contacts=True)
        poses = capture_rollout(sim, model, LEARNED_REFINEMENTS, capture_update=True)
        audit = audit_robot_contact(poses, sim.faces, sim.edges, motion, sim.masks)
        contact_steps = np.maximum(np.asarray(audit["unsafe_frame_paths"], dtype=int) - 1, 0)
        scenes.append((sim, torch.as_tensor(poses, device="cuda"), contact_steps))
    return scenes


def physical_loss(sim, network, poses, frame):
    from nedo.state import History, State

    solver = sim.solver
    fixed, ids, control = sim.controls[frame]
    solver.model.pinned.copy_(fixed)
    solver.pin_indices, solver.has_pins = ids, bool(ids.numel())
    current = poses[frame]
    dt = solver.model.config.dt
    velocity = (current - poses[max(frame - 1, 0)]) / dt
    state = State(current, velocity)
    with torch.no_grad():
        solver.prepare(state, control)
    pos, history = state.candidate, state.history
    free = ~fixed
    minimum_log_scale = log(network.minimum_step_m) if network.minimum_step_m else None
    energies = []
    for iteration in range(LEARNED_REFINEMENTS):
        with torch.no_grad():
            if solver.robot_contact_response == "candidate-midpoint" and iteration == 2:
                state.body_contact = solver.body_query.query(
                    pos.detach(), control.body_next, control.body_current, refit=False)
            inputs = solver.network_inputs(state, pos.detach())
        step, proposed_history = network(**(inputs | {"history": history, "pinned": fixed}))
        if minimum_log_scale is not None:
            step, proposed_history = lift_step_scale(step, proposed_history, minimum_log_scale)
        scale = proposed_history.log_scale.clamp_max(solver.max_log_scale)
        limited = step * (scale - proposed_history.log_scale).exp()
        candidate = solver.constrain(pos + limited[0], control)
        with torch.no_grad():
            gradient = solver.energy.gradient(candidate.detach(), state.inertial, current, state.body_contact,
                                              cloth_pairs=state.collision_snapshot.contacts)[free]
            gradient = gradient / gradient.norm(dim=-1).mean().clamp_min(1e-6)
        variation = (candidate[free] - candidate[free].detach()) * 1000.
        energies.append((variation * gradient).sum(-1).mean())
        history = History(proposed_history.last_gradient, (candidate - pos)[None], scale)
        pos = candidate

    # Re-evaluate the terminal proposal against the moving geometry. The contact
    # stencil is held fixed only while differentiating this local potential.
    with torch.no_grad():
        terminal = solver.body_query.query(pos.detach(), control.body_next, control.body_current, refit=False)
        anchors = terminal.collision_points[free].clone()
        normals = terminal.collision_normals[free].clone()
    gap = ((pos[free, None] - anchors) * normals).sum(dim=-1)
    radius = solver.model.config.body_contact_radius
    active = gap.detach() < radius
    contact = ((radius - gap).clamp_min(0.) * 1000.).square().sum() / active.sum().clamp_min(1)
    return torch.stack(energies).mean() + contact


def score(rows):
    return tuple(sum(row[key] for row in rows.values()) for key in ("self_paths", "robot_paths", "robot_poses"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=96)
    args = parser.parse_args()
    if args.steps < 3:
        parser.error("--steps must be at least 3")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    rng = np.random.default_rng(372)
    model = load_optimizer(args.checkpoint)
    shots = collect_training_rollouts(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-6)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    response = model.robot_contact_response
    baseline = evaluate(model, (response,))[response]
    report = {"source_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
              "train_motions": TRAIN_MOTIONS, "seed": 372, "learning_rate": 2e-5, "validation": {"0": baseline},
              "selected_step": 0, "parameters": sum(p.numel() for p in model.parameters())}
    best = score(baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output / "selected.pt")
    checks = {args.steps // 3, args.steps * 2 // 3, args.steps}
    for step in range(1, args.steps + 1):
        sim, poses, hits = shots[int(rng.integers(len(shots)))]
        frame = int(rng.choice(hits)) if len(hits) and step % 3 else int(rng.integers(len(poses) - 1))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = physical_loss(sim, model, poses, frame)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        optimizer.step()
        if step not in checks:
            continue
        model.eval()
        rows = evaluate(model, (response,))[response]
        report["validation"][str(step)] = rows
        value = score(rows)
        if value < best and max(entry["maximum_pin_error_mm"] for entry in rows.values()) <= .02:
            best = value
            report["selected_step"] = step
            torch.save(state | {"network": model.state_dict(), "robot_contact_training_step": step},
                       args.output / "selected.pt")
        write_json(args.output / "training.json", report)
        print("ADAPTATION", step, "validation", value, "selected", report["selected_step"], flush=True)


if __name__ == "__main__":
    main()
