"""Train the five-step LiNE robot optimizer on its own physical rollouts."""

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import cos, exp, isfinite, pi
from pathlib import Path
from pickle import UnpicklingError
import shutil
from time import perf_counter

import numpy as np
import torch

from build_line_v014c_robot import OUTPUT, STAGES
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import archive
from nedo_compact import FiveUpdateCloth, LEARNED_REFINEMENTS, load_optimizer
from robot_cloth_contact import COLLIDER_FIELDS, audit_robot_contact
from run_nedo_robot_four_layer import audit_reference, write_json
from train_nedo_startup import capture_rollout, residual_backward


SOURCE = OUTPUT.parent / "line-v014b-evaluation/weights_350000-five.pt"
VARIANTS = ("physical", "contact", "features")
WINDOWS = (8, 16, 32)


def atomic_json(path, value):
    pending = path.with_suffix(".tmp")
    write_json(pending, value)
    pending.replace(path)


def save_pt(path, value):
    pending = path.with_suffix(".tmp")
    torch.save(value, pending)
    pending.replace(path)


def trim_previous_log(path, variant, step):
    if not path.is_file():
        return
    keep = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if item.get("variant") != variant or item.get("step", 0) <= step:
            keep.append(line)
    pending = path.with_suffix(".tmp")
    pending.write_text("".join(f"{line}\n" for line in keep), encoding="utf-8")
    pending.replace(path)


def episode_material(row):
    seed = int.from_bytes(sha256(row["name"].encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return {key: float(rng.uniform(lo, hi)) for key, (lo, hi) in {
        "density": (.17, .25), "tri_ke": (15., 27.), "tri_ka": (33., 52.), "edge_ke": (.0015, .003),
        "friction": (.35, .60)}.items()}


def load_episode(root, row, model, vary_material=False):
    cloth = archive(root / row["episode"])
    with np.load(root / row["colliders"]) as saved:
        np.testing.assert_array_equal(saved["time_s"], cloth["time_s"])
        robot = {key: saved[key] for key in COLLIDER_FIELDS}
    sim = FiveUpdateCloth(*(cloth[k] for k in ("rest", "faces", "targets", "masks")), model,
                           body_motion=(robot["body_positions"], robot["body_faces"]),
                           body_parts=robot["body_parts"], body_surface_contacts=True,
                           material_overrides=episode_material(row) if vary_material else None)
    return sim, cloth, robot


@dataclass
class TrainingEpisode:
    sim: FiveUpdateCloth
    cloth: dict
    state: dict
    events: np.ndarray
    contacts: np.ndarray
    direct_start: bool = False


def configure_step(solver, control):
    fixed, ids, command = control
    solver.model.pinned.copy_(fixed)
    solver.pin_indices, solver.has_pins = ids, bool(ids.numel())
    return fixed, command


@torch.no_grad()
def roll_in_episode(root, row, model, vary_material=False, *, clean_contact_sampling=False):
    from nedo.state import State

    sim, cloth, _ = load_episode(root, row, model, vary_material)
    solver = sim.solver
    solver.trace_enabled = False
    rest = solver.model.rest
    state = State(rest.clone(), torch.zeros_like(rest))
    states = {0: (state.positions.clone(), state.velocity.clone(), model.initial_history(rest[None]))}
    near = []
    for frame, control in enumerate(sim.controls, 1):
        _, command = configure_step(solver, control)
        solver.prepare(state, command)
        for _ in range(LEARNED_REFINEMENTS):
            solver.accept(state, solver.iterate(state, command, compute_energy=False))
        if frame % 8 == 0:
            gap = ((state.candidate[:, None] - state.body_contact.collision_points) *
                   state.body_contact.collision_normals).sum(-1)
            if clean_contact_sampling:
                active = (state.body_contact.collision_normals.square().sum(-1) > .5) & ~solver.model.pinned[:, None]
                gap = gap.masked_fill(~active, torch.inf)
            near.append(torch.stack((gap.min(), gap.new_tensor(frame))))
        solver.finish(state)
        if frame % 8 == 0:
            states[frame] = state.positions.clone(), state.velocity.clone(), state.history.clone()
    if not bool(state.positions.isfinite().all()):
        raise RuntimeError(f"Nonfinite LiNE roll-in for {row['name']}")
    activity = cloth["active_grasp"]
    events = np.flatnonzero(np.any(activity[1:] != activity[:-1], axis=1)) + 1
    near = torch.stack(near).cpu().numpy()
    if clean_contact_sampling:
        near = near[(near[:, 0] >= -.003) & (near[:, 0] <= .006)]
        order = np.argsort(np.abs(near[:, 0] - .0015))
    else:
        order = np.argsort(near[:, 0])
    hottest = near[order[:max(1, len(near) // 4)], 1].astype(int)
    return TrainingEpisode(sim, cloth, states, events, hottest)


def choose_window(episode, horizon, rng):
    kind = rng.choice(("normal", "contact", "grasp"), p=(.5, .25, .25))
    anchors = episode.contacts if kind == "contact" else episode.events if kind == "grasp" else ()
    last = len(episode.sim.controls) - horizon
    start = (int(rng.choice(anchors)) - horizon // 2) if len(anchors) else int(rng.integers(last + 1))
    start = max(0, min(last, start))
    return start


def contact_penalty(gap, radius):
    depth = (radius - gap).relu() * 1000.
    return depth.square().sum() / (depth.detach() > 0).sum().clamp_min(1)


def cloth_contact_terms(solver, state, current, proposal, metrics=None, *, penalty=contact_penalty):
    pairs = state.collision_snapshot.contacts
    model = solver.model
    points, normals, anchors = [], [], []
    if pairs.vertex_ids.numel():
        ids = pairs.vertex_ids.long()
        tri = model.faces[pairs.face_ids.long()]
        a, b, c = current.detach()[tri].unbind(1)
        v, w = b - a, c - a
        n = torch.linalg.cross(v, w)
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        offset = current.detach()[ids] - a
        q = (offset * n).sum(-1)
        sign = torch.where(q < 0, -1., 1.)
        vv, vw, ww = (v * v).sum(-1), (v * w).sum(-1), (w * w).sum(-1)
        ov, ow = (offset * v).sum(-1), (offset * w).sum(-1)
        den = (vv * ww - vw.square()).clamp_min(1e-12)
        s, t = (ww * ov - vw * ow) / den, (vv * ow - vw * ov) / den
        close = (s >= -.03) & (t >= -.03) & (s + t <= 1.03) & (q.abs() < .008)
        if close.any():
            material = torch.stack((1. - s - t, s, t), dim=1)[close]
            anchor = (proposal[tri[close]] * material[..., None]).sum(1)
            points.append(proposal[ids[close]])
            normals.append(n[close] * sign[close, None])
            anchors.append(anchor)
    if pairs.edge_a.numel():
        first, second = (model.edges[edge.long()] for edge in (pairs.edge_a, pairs.edge_b))
        a, b = current.detach()[first].unbind(1)
        c, d = current.detach()[second].unbind(1)
        u, v, w = b - a, d - c, a - c
        aa, ab, bb, ac, bc = ((x * y).sum(-1) for x, y in ((u, u), (u, v), (v, v), (u, w), (v, w)))
        denominator = (aa * bb - ab.square()).clamp_min(1e-12)
        s = ((ab * bc - bb * ac) / denominator).clamp(0, 1)
        t = ((ab * s + bc) / bb.clamp_min(1e-12)).clamp(0, 1)
        s = ((ab * t - ac) / aa.clamp_min(1e-12)).clamp(0, 1)
        relative = w + s[:, None] * u - t[:, None] * v
        d = relative.norm(dim=-1)
        close = (d > 1e-7) & (d < .008)
        if close.any():
            points.append(proposal[first[close, 0]].lerp(proposal[first[close, 1]], s[close, None]))
            normals.append(relative[close] / d[close, None])
            anchors.append(proposal[second[close, 0]].lerp(proposal[second[close, 1]], t[close, None]))
    if not points:
        if metrics is not None:
            metrics.append({"candidates": int(pairs.vertex_ids.numel() + pairs.edge_a.numel()), "active": 0})
        return proposal.new_zeros(())
    gaps = ((torch.cat(points) - torch.cat(anchors)) * torch.cat(normals)).sum(-1)
    if metrics is not None:
        metrics.append({"candidates": int(pairs.vertex_ids.numel() + pairs.edge_a.numel()),
                        "active": int((gaps.detach() < .0015).sum())})
    return penalty(gaps, .0015)


def differentiable_window(episode, model, start, horizon, with_contacts, perturbation=None, *, diagnostics=None,
                          path_objective=None, path_weight=0., free_flight_weight=0., free_flight_frames=None,
                          targets=None, position_weight=0., roll_in_steps=32, contact_weights=(.20, .12),
                          robot_proposal_weight=0., target_valid=None, self_proposal_weight=0.,
                          mask_inactive_contacts=False, contact_metrics=None, self_contact_objectives=None,
                          isolate_contact_queries=False, activation_checkpointing=False,
                          balanced_objective=None, objective_metrics=None):
    from nedo.state import History, State
    from nedo_compact import lift_step_scale
    from math import log

    penalty = contact_penalty
    if balanced_objective is not None:
        from line_balanced_loss import contact_objective, trajectory_objectives
        penalty = lambda gap, radius: contact_objective(gap, radius, balanced_objective)
    shape_terms = []

    if free_flight_weight and not with_contacts:
        raise ValueError("Free-flight loss requires the moving body contact query")
    sim = episode.sim
    solver = sim.solver
    dt = solver.model.config.dt
    damped_dt = dt * exp(-solver.model.config.damping_rate * dt)
    roll_start = start if episode.direct_start else max(0, start - roll_in_steps) // 8 * 8
    pos, vel, history, *prior = episode.state[roll_start]
    previous_velocity = prior[0] if prior else vel
    mode = solver.config.initialization
    with torch.no_grad():
        for control in sim.controls[roll_start:start]:
            _, command = configure_step(solver, control)
            state = State(pos, vel, previous_velocity=previous_velocity, history=history)
            solver.prepare(state, command)
            for _ in range(LEARNED_REFINEMENTS):
                solver.accept(state, solver.iterate(state, command, compute_energy=False))
            solver.finish(state)
            previous_velocity = state.previous_velocity
            pos, vel, history = state.positions, state.velocity, state.history
    if perturbation is not None:
        pinned = sim.controls[start][0]
        pos = (pos + pos.new_tensor(perturbation).masked_fill(pinned[:, None], 0.)).contiguous()
    terms, losses = [], []
    edges = solver.model.edges
    rest_lengths = torch.linalg.vector_norm(solver.model.rest[edges[:, 1]] - solver.model.rest[edges[:, 0]], dim=-1)
    if free_flight_weight:
        masses = solver.model.vertex_mass
        mass_fractions = masses / masses.sum()
        gravity_step = pos.new_tensor([0., -solver.model.config.gravity * dt ** 2, 0.])
    minimum_scale = log(model.minimum_step_m) if getattr(model, "minimum_step_m", 0.) else None
    for frame, control in enumerate(sim.controls[start:start + horizon], start + 1):
        fixed, command = configure_step(solver, control)
        state = State(pos.detach(), vel.detach(), previous_velocity=previous_velocity.detach(), history=history.detach())
        solver.prepare(state, command)
        proxy = pos + damped_dt * solver.inertial_blend * vel
        if mode == "adaptive":
            # Native Warp computes the forward value. Mirror its clamp for backward.
            dy = ((previous_velocity[:, 1]-vel[:, 1])*dt).clamp(0., solver.model.config.gravity*dt**2)
            proxy = proxy - dy[:, None]*pos.new_tensor([0., 1., 0.])
        proxy = solver.constrain(proxy, command)
        candidate = residual_backward(state.candidate, proxy)
        path = [pos, candidate] if path_objective is not None and frame in path_objective else None
        energy = candidate.new_zeros(())
        proposal_contact = candidate.new_zeros(())
        self_proposal = candidate.new_zeros(())
        free = (~fixed).clone()
        gradient = None
        for iteration in range(LEARNED_REFINEMENTS):
            if solver.refresh_robot_contact(state, candidate.detach(), command, iteration):
                gradient = None
            if gradient is None:
                inputs = solver.network_inputs(state, candidate.detach())
            else:
                inputs = {"gradient": gradient[None], "graph": solver.graph}
                if hasattr(model, "contact_encoder"):
                    inputs["robot_features"] = solver.contact_features(state, candidate.detach())
            network_inputs = inputs | {"history": history, "pinned": fixed.clone()}
            if activation_checkpointing:
                from torch.utils.checkpoint import checkpoint
                step, proposal = checkpoint(model, use_reentrant=False, **network_inputs)
            else:
                step, proposal = model(**network_inputs)
            if minimum_scale is not None and getattr(model, "joint_contact", False):
                step, proposal = lift_step_scale(step, proposal, minimum_scale)
            scale = proposal.log_scale.clamp_max(solver.max_log_scale)
            trial = solver.constrain(candidate + step[0] * (scale - proposal.log_scale).exp()[0], command)
            if self_proposal_weight:
                self_proposal = self_proposal + cloth_contact_terms(solver, state, pos, trial, contact_metrics, penalty=penalty)
            if robot_proposal_weight and solver.body_query is not None:
                with torch.no_grad():
                    if isolate_contact_queries:
                        # MovingBodyContact reuses its plane buffers. Loss-only queries
                        # must not change the physical contact used by this solver step.
                        state.body_contact = state.body_contact.clone()
                    contact = solver.body_query.query(trial.detach(), command.body_next, command.body_current, refit=False)
                    normals = contact.collision_normals[free].clone()
                    anchors = contact.collision_points[free].clone()
                    active = normals.square().sum(-1) > .5
                # Optimization proposals live at the end-of-step robot pose. The
                # physical moving-body segment is handled by the terminal loss.
                start_gap = ((candidate[free, None] - anchors) * normals).sum(-1)
                final_gap = ((trial[free, None] - anchors) * normals).sum(-1)
                if balanced_objective is not None:
                    proposal_contact = proposal_contact + penalty(torch.minimum(start_gap, final_gap)[active], .0016)
                else:
                    depth = (.0016 - torch.minimum(start_gap, final_gap)).relu() * 1000.
                    proposal_contact = proposal_contact + (depth.square() * active).sum() / ((depth.detach() > 0) & active).sum().clamp_min(1)
            gradient = solver.energy.gradient(trial.detach(), state.inertial, state.positions, state.body_contact,
                                              cloth_pairs=state.collision_snapshot.contacts)
            directions = gradient[free] / gradient[free].norm(dim=-1).mean().clamp_min(1e-6)
            energy = energy + ((trial[free] - trial[free].detach()) * directions).sum(-1).mean() * 1000.
            history = History(proposal.last_gradient, (trial - candidate)[None], scale)
            candidate = trial
            if path is not None:
                path.append(candidate)
        with torch.no_grad():
            value, _ = solver.energy.evaluate(candidate.detach(), state.inertial, state.positions, state.body_contact,
                                               cloth_pairs=state.collision_snapshot.contacts)
        # Evaluate the accepted proposal while using the analytical energy gradient for backward.
        physical = energy / LEARNED_REFINEMENTS + (value.detach() / len(pos)).clamp_min(0.) * 1000.
        physical_weight = balanced_objective['physical_weight'] if balanced_objective is not None else 1.
        term = physical_weight * physical
        term = term + robot_proposal_weight * proposal_contact / LEARNED_REFINEMENTS
        term = term + self_proposal_weight * self_proposal / LEARNED_REFINEMENTS
        if with_contacts:
            end = None
            robot = candidate.new_zeros(())
            if solver.body_query is not None:
                with torch.no_grad():
                    end = solver.body_query.query(candidate.detach(), command.body_next, command.body_current, refit=False)
                    anchor, normal, displacement = (end.collision_points[free].clone(), end.collision_normals[free].clone(),
                                                    end.collision_displacement[free].clone())
                full = ((candidate[free, None] - anchor) * normal).sum(-1)
                halfway = ((.5 * (candidate[free, None] + pos[free, None]) - anchor + .5 * displacement) * normal).sum(-1)
                gap = torch.minimum(full, halfway)
                if balanced_objective is not None:
                    # Moving planes sampled over the physical time step, not
                    # just the final pose. This is a surrogate, not exact CCD.
                    gap = torch.stack([
                        ((pos[free, None].lerp(candidate[free, None], t)-anchor+(1-t)*displacement)*normal).sum(-1)
                        for t in balanced_objective['path_samples']]).amin(0)
                if mask_inactive_contacts:
                    gap = gap[normal.square().sum(-1) > .5]
                robot = penalty(gap, .0016)
            direct = cloth_contact_terms(solver, state, pos, candidate, contact_metrics, penalty=penalty)
            mid = cloth_contact_terms(solver, state, pos, .5 * (pos + candidate), penalty=penalty)
            if balanced_objective is not None:
                sampled = [cloth_contact_terms(solver, state, pos, pos.lerp(candidate,t), penalty=penalty)
                           for t in balanced_objective['path_samples'][:-1]]
                mid = torch.stack(sampled).max()
            if self_contact_objectives is not None:
                self_contact_objectives.append(direct + mid + self_proposal / LEARNED_REFINEMENTS)
            lengths = (candidate[edges[:, 1]] - candidate[edges[:, 0]]).norm(dim=-1)
            strain = ((lengths / rest_lengths.clamp_min(.001) - 1.07).relu()).topk(max(1, len(edges) // 50)).values
            # A local acceleration penalty leaves physical low-frequency swing in the trajectory.
            acceleration = ((candidate - pos - dt * vel)[free] * 1000.).abs().mean()
            stretch = strain.square().mean()
            robot_weight, self_weight = contact_weights
            stretch_weight = balanced_objective['stretch_weight'] if balanced_objective is not None else .20
            acceleration_weight = balanced_objective['acceleration_weight'] if balanced_objective is not None else .025
            term = term + robot_weight * robot + self_weight * (direct + mid) + stretch_weight * stretch + acceleration_weight * acceleration
            if objective_metrics is not None:
                objective_metrics.append({'physical': float((physical_weight*physical).detach()),
                    'robot': float((robot_weight*robot+robot_proposal_weight*proposal_contact/LEARNED_REFINEMENTS).detach()),
                    'self': float((self_weight*(direct+mid)+self_proposal_weight*self_proposal/LEARNED_REFINEMENTS).detach()),
                    'stretch': float((stretch_weight*stretch).detach()),
                    'acceleration': float((acceleration_weight*acceleration).detach())})
            if diagnostics is not None:
                diagnostics.append(torch.stack((physical, robot, direct + mid, stretch, acceleration)).detach())
        if path is not None:
            term = term + path_weight * path_objective[frame](path)
        if targets is not None and (target_valid is None or bool(target_valid[frame - 1:frame + 1].all())):
            if balanced_objective is not None:
                pose, motion = trajectory_objectives(candidate, pos, targets[frame], targets[frame-1], free, balanced_objective)
                shape_terms.append((pose, motion))
            target_delta = targets[frame] - targets[frame - 1]
            error = (candidate - targets[frame])[free] * 1000.
            motion_error = ((candidate - pos - target_delta)[free]) * 1000.
            objective = torch.nn.functional.smooth_l1_loss
            pose = objective(error, torch.zeros_like(error), beta=2.)
            motion = objective(motion_error, torch.zeros_like(motion_error), beta=.3)
            term = term + position_weight * (pose + 2. * motion)
        if free_flight_weight and not sim.masks[frame - 1:frame + 1].any():
            isolated = candidate.new_ones((), dtype=torch.bool)
            if end is not None:
                with torch.no_grad():
                    normals = end.collision_normals
                    active = normals.square().sum(-1) > .5
                    start_gap = ((pos[:, None] - end.collision_points + end.collision_displacement) * normals).sum(-1)
                    final_gap = ((candidate[:, None] - end.collision_points) * normals).sum(-1)
                    clearance = solver.model.config.body_contact_radius + .001
                    isolated = ~(active & (torch.minimum(start_gap, final_gap) < clearance)).any()
            # With no external contact force, internal elastic and self-contact forces cancel in the center of mass.
            expected = damped_dt * vel + gravity_step
            displacement_error_mm = ((candidate - pos - expected) * mass_fractions[:, None]).sum(0) * 1000.
            ballistic = torch.nn.functional.smooth_l1_loss(
                displacement_error_mm, torch.zeros_like(displacement_error_mm), beta=.03, reduction="sum")
            flight = free_flight_weight * isolated * ballistic
            term = term + flight
            if objective_metrics is not None:
                objective_metrics[-1]["flight"] = float(flight.detach())
                objective_metrics[-1]["flight_frames"] = int(isolated)
            if free_flight_frames is not None:
                free_flight_frames.append(isolated)
        terms.append(term)
        losses.append(physical.detach())
        previous_velocity = vel
        vel = (candidate - pos) / dt
        pos = candidate
    total = torch.stack(terms).mean()
    if balanced_objective is not None and shape_terms:
        shape = torch.stack([torch.stack(row) for row in shape_terms])
        # Normalize by valid supervised frames, not by the whole window.
        # Invalid reference frames never enter either value or gradient.
        pose = balanced_objective['pose_weight']*shape[:,0].mean()
        motion = balanced_objective['motion_weight']*shape[:,1].mean()
        terminal = balanced_objective['terminal_weight']*shape[-1,0]
        total = total + pose + motion + terminal
        if objective_metrics is not None:
            objective_metrics.append({'pose':float(pose.detach()),'motion':float(motion.detach()),
                                      'terminal':float(terminal.detach()),'shape_frames':len(shape_terms)})
    return total, torch.stack(losses).mean(), pos


def terminal_consistency(predicted, baseline, free):
    error_mm = (predicted[free] - baseline[free]) * 1000.
    return torch.nn.functional.smooth_l1_loss(error_mm, torch.zeros_like(error_mm), beta=.2)


def validate(root, rows, model, check_repeatability=False):
    results = {}
    repeated_stages = set()
    for row in rows:
        sim, cloth, robot = load_episode(root, row, model)
        poses = capture_rollout(sim, model, LEARNED_REFINEMENTS, capture_update=True)
        own = audit_reference(poses, sim.rest, sim.faces, sim.edges)
        body = audit_robot_contact(poses, sim.faces, sim.edges, robot, sim.masks)
        grasp = cloth["active_grasp"]
        displacement = poses[-1] - poses[-16]
        row_report = {"self_paths": len(own["unsafe_committed_frame_segments"]),
                      "robot_paths": len(body["unsafe_frame_paths"]),
                      "pin_error_mm": float(1000 * np.linalg.norm((poses - sim.targets)[grasp], axis=1).max()),
                      "tail_rms_mm": float(1000 * np.sqrt(np.square(displacement).sum(axis=1).mean())),
                      "frames": len(poses)}
        if check_repeatability and row["stage"] not in repeated_stages:
            duplicate = capture_rollout(sim, model, LEARNED_REFINEMENTS, capture_update=True)
            free = ~sim.masks[-1]
            error = (duplicate[-1] - poses[-1])[free]
            row_report["repeatability_rmse_mm"] = float(1000 * np.sqrt(np.square(error).sum(1).mean()))
            axis = np.linalg.svd(sim.rest - sim.rest.mean(axis=0), full_matrices=False)[2][0]
            material = sim.rest[free] @ axis
            span = np.stack((poses[-1, free], duplicate[-1, free]))
            a, b = span[:, material.argmax()] - span[:, material.argmin()]
            row_report["repeatability_angle_deg"] = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))
            repeated_stages.add(row["stage"])
        results[row["name"]] = row_report
        print("validation", row["name"], row_report, flush=True)
    return results


def validation_score(results):
    return (sum(value["pin_error_mm"] > .1 for value in results.values()),
            sum(value["self_paths"] for value in results.values()), sum(value["robot_paths"] for value in results.values()),
            sum(value.get("repeatability_rmse_mm", 0.) for value in results.values()),
            sum(value.get("repeatability_angle_deg", 0.) for value in results.values()),
            sum(value["tail_rms_mm"] for value in results.values()))


def report_status(root, phase, variant, total, checkpoint, params, message):
    atomic_json(root / "status.json", {"phase": phase, "variant": variant, "total": total,
                                       "checkpoint": checkpoint, "parameters": params, "activity": [message]})


def train(args, rows, variant, validation_rows):
    path = args.output / variant
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = path / "resume.pt"
    backup = path / "resume-previous.pt"
    configuration = {"steps_per_stage": args.steps_per_stage, "accumulate": args.accumulate,
                     "refresh_every": args.refresh_every, "pool": args.pool, "seed": args.seed,
                     "vary_material": args.vary_material, "repeatability_weight": args.repeatability_weight,
                     "source_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
                     "data_sha256": sha256((args.data / "dataset.json").read_bytes()).hexdigest()}
    config_file = path / "config.json"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != configuration:
        raise ValueError(f"The existing run at {path} uses a different training configuration")
    atomic_json(config_file, configuration)
    base = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if variant == "features":
        base = base | {"contact_features": True, "network": base["network"] | {
            "contact_encoder.weight": torch.zeros((base["config"]["width"], 16))}}
    initial = path / "initial.pt"
    if not initial.exists():
        save_pt(initial, base)
    resume = checkpoint if checkpoint.exists() else backup if backup.exists() else initial
    try:
        previous = torch.load(resume, map_location="cpu", weights_only=True)
        model = load_optimizer(resume)
    except (EOFError, RuntimeError, OSError, UnpicklingError):
        if resume != checkpoint or not backup.is_file():
            raise
        previous = torch.load(backup, map_location="cpu", weights_only=True)
        model = load_optimizer(backup)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-6)
    rng = np.random.default_rng(args.seed)
    completed = previous.get("step", 0)
    cumulative = previous.get("cumulative_loss", 0.)
    seen = set(previous.get("seen", []))
    if completed:
        opt.load_state_dict(previous["optimizer"])
        rng.bit_generator.state = previous["rng"]
    trim_previous_log(args.output / "train.jsonl", variant, completed)
    total = args.steps_per_stage * len(WINDOWS)
    pool = OrderedDict()
    timings = []
    report = {"variant": variant, "seed": args.seed, "training_updates": total, "windows": WINDOWS,
              "accumulate": args.accumulate, "parameters": params, "initial_sha256": sha256(args.checkpoint.read_bytes()).hexdigest()}
    report_status(args.output, "training", variant, total, completed or None, params, "LiNE 자체 롤인으로 학습 창 준비")
    for step in range(completed + 1, total + 1):
        started = perf_counter()
        stage = (step - 1) // args.steps_per_stage
        if (step - 1) % args.steps_per_stage == 0 or (step - 1) % args.refresh_every == 0 or not pool:
            candidates = [row for row in rows if row["stage"] == stage + 1]
            # Refresh a small on-policy batch without retaining every large robot trajectory on GPU.
            for idx in rng.choice(len(candidates), size=min(args.pool, len(candidates)), replace=False):
                row = candidates[idx]
                print("roll-in", variant, step, row["name"], flush=True)
                pool[row["name"]] = roll_in_episode(args.data, row, model, args.vary_material)
                seen.add(row["name"])
                while len(pool) > args.pool:
                    pool.popitem(last=False)
        horizon = WINDOWS[stage]
        lr = 1e-6 + .5 * (1e-5 - 1e-6) * (1 + cos(pi * (step - 1) / max(1, total - 1)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        detached = []
        active = list(pool.values())
        for index in range(args.accumulate):
            example = active[int(rng.integers(len(active)))]
            start = choose_window(example, horizon, rng)
            target, perturbation = None, None
            if index == 0 and args.repeatability_weight and variant != "physical":
                with torch.no_grad():
                    _, _, target = differentiable_window(example, model, start, horizon, False)
                perturbation = rng.normal(0., 5e-6, target.shape).astype(np.float32)
            loss, physics, final = differentiable_window(example, model, start, horizon, variant != "physical", perturbation)
            if target is not None:
                free = ~example.sim.controls[start + horizon - 1][0]
                loss = loss + args.repeatability_weight * args.accumulate * terminal_consistency(final, target, free)
            (loss / args.accumulate).backward()
            detached.append((loss.detach(), physics))
        loss, physics = torch.stack([torch.stack(item) for item in detached]).mean(0).cpu().tolist()
        if not isfinite(loss):
            raise RuntimeError(f"Nonfinite LiNE loss at {variant} step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        opt.step()
        cumulative += loss
        timings.append(perf_counter() - started)
        record = {"variant": variant, "step": step, "stage": STAGES[stage], "horizon": horizon,
                  "loss": loss, "physical_loss": physics, "cumulative_loss": cumulative, "seconds": timings[-1]}
        with (args.output / "train.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if step == 1 or step % args.checkpoint_every == 0 or step % args.steps_per_stage == 0:
            if checkpoint.exists() and resume != backup:
                pending_backup = backup.with_suffix(".tmp")
                shutil.copyfile(checkpoint, pending_backup)
                pending_backup.replace(backup)
            save_pt(checkpoint, base | {"network": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                                        "cumulative_loss": cumulative, "rng": rng.bit_generator.state, "seen": sorted(seen)})
            resume = checkpoint
            completed = step
        report_status(args.output, "training", variant, total, completed or None, params, f"{STAGES[stage]} · {horizon}스텝 전개")
        if step < total and step % args.steps_per_stage == 0 and args.steps_per_stage >= 1000:
            report_status(args.output, "validation", variant, total, completed, params, f"{STAGES[stage]} 단계 종료 검증")
            result = validate(args.data, validation_rows, model, check_repeatability=bool(args.repeatability_weight))
            atomic_json(path / f"validation-{step}.json", {"step": step, "validation": result,
                                                           "score": validation_score(result)})
            save_pt(path / f"stage-{step}.pt", base | {"network": model.state_dict(), "training_steps": step})
    save_pt(path / "candidate.pt", base | {"network": model.state_dict(), "training_steps": total})
    report_status(args.output, "validation", variant, total, completed or None, params, "분리한 조작의 전체 시퀀스에서 IPC 검사")
    report["validation"] = validate(args.data, validation_rows, model, check_repeatability=bool(args.repeatability_weight))
    report["score"] = validation_score(report["validation"])
    report["selected_step"] = total
    for stage in sorted(path.glob("validation-*.json")):
        earlier = json.loads(stage.read_text(encoding="utf-8"))
        if tuple(earlier["score"]) < tuple(report["score"]):
            report.update(earlier)
            report["selected_step"] = earlier["step"]
    if report["selected_step"] != total:
        save_pt(path / "candidate.pt", torch.load(path / f"stage-{report['selected_step']}.pt", map_location="cpu", weights_only=True))
    report["seen_episodes"] = sorted(seen)
    atomic_json(path / "training.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=SOURCE)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--steps-per-stage", type=int, default=5000)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--refresh-every", type=int, default=32)
    parser.add_argument("--pool", type=int, default=3)
    parser.add_argument("--validation-per-stage", type=int, default=8)
    parser.add_argument("--seed", type=int, default=904)
    parser.add_argument("--vary-material", action="store_true", help="Vary training material by episode; validation keeps the common material")
    parser.add_argument("--repeatability-weight", type=float, default=0., help="Weight the terminal agreement of paired LiNE rollouts")
    args = parser.parse_args()
    for key in ("steps_per_stage", "accumulate", "checkpoint_every", "refresh_every", "pool", "validation_per_stage"):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if not isfinite(args.repeatability_weight) or args.repeatability_weight < 0.:
        parser.error("--repeatability-weight must be finite and nonnegative")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))["episodes"]
    rows = [row for row in dataset if row["split"] == "train"]
    validation_rows = [row for stage in range(1, 4) for row in
                       [item for item in dataset if item["split"] == "validation" and item["stage"] == stage][:args.validation_per_stage]]
    try:
        results = {variant: train(args, rows, variant, validation_rows) for variant in args.variants}
        selected = min(results, key=lambda variant: results[variant]["score"])
        selected_path = args.output / selected / "candidate.pt"
        save_pt(args.output / "selected.pt", torch.load(selected_path, map_location="cpu", weights_only=True))
        atomic_json(args.output / "selection.json", {"selected": selected, "variants": results,
                                                       "holdout_used": False,
                                                       "checkpoint_sha256": sha256((args.output / "selected.pt").read_bytes()).hexdigest()})
        result = results[selected]
        report_status(args.output, "evaluation", selected, result["training_updates"], result["training_updates"],
                      result["parameters"], "검증 점수로 체크포인트 선택, 현장 시나리오 평가 대기")
    except (OSError, RuntimeError, ValueError) as error:
        status = args.output / "status.json"
        previous = json.loads(status.read_text(encoding="utf-8")) if status.exists() else {}
        atomic_json(status, previous | {"phase": "error", "error": str(error)[:240]})
        raise


if __name__ == "__main__":
    main()
