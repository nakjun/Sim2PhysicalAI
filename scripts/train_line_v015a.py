"""Train the five-update LiNE optimizer from random weights with offline swept contact labels."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from build_cloth_collision_probes import safe_segment, separation
from check_nedo_fold import ipc
from nedo_compact import LEARNED_REFINEMENTS, ROOT, load_optimizer
from robot_cloth_contact import audit_robot_contact, cross_collision_mesh
from run_nedo_robot_four_layer import audit_reference
from train_line_v014c import (TrainingEpisode, atomic_json, configure_step, differentiable_window, load_episode, save_pt,
                             trim_previous_log)
from train_line_v014c_stability import stable_prefix
from train_nedo_five import configure_optimizers
from train_nedo_startup import capture_rollout

from nedo.nn.network import LearnedOptimizer
from nedo.state import State


OUTPUT = ROOT / "outputs/line-v015a"
DATA = ROOT / "outputs/line-v014c/stability/data-draped"
NETWORK = {"width": 48, "depth": 1, "initial_scale": .0001}
GROUPS = (("physics", 4, 128, 1e-4, 0.), ("contact", 8, 360, 4e-5, .06), ("swept", 12, None, 1e-5, .12))
CONTINUATION_GROUPS = (("physics", 6, 256, 2e-5, 0.), ("contact", 8, 560, 1e-5, .08),
                       ("swept", 12, None, 5e-6, .15))
ACCUMULATION = 4
PAIR_LIMIT = 6


@dataclass
class ContactLabels:
    ids: torch.Tensor
    weights: torch.Tensor
    normals: torch.Tensor
    body_start: torch.Tensor
    body_end: torch.Tensor

    def __call__(self, path):
        positions = torch.stack([torch.cat((x, self.body_start if i == 0 else self.body_end))
                                 for i, x in enumerate(path)])
        difference = (positions[:, self.ids] * self.weights[None, :, :, None]).sum(dim=2)
        gaps = (difference * self.normals).sum(dim=-1)
        deficit = ((.0005 - gaps.amin(dim=0)) / .0015).relu()
        return F.smooth_l1_loss(deficit, torch.zeros_like(deficit), beta=.5)


@dataclass
class EpisodeWindows:
    row: dict
    episode: TrainingEpisode
    maximum_start: int
    near: np.ndarray
    events: dict
    labels: dict
    free_flight_starts: np.ndarray
    near_self_contact: np.ndarray


def crossing_labels(mesh, start, end, broad, ccd, movable):
    candidates = ipc.Candidates()
    candidates.build(mesh, start, end, 0., broad)
    events = []
    for kind, pairs in enumerate((candidates.fv_candidates, candidates.ee_candidates)):
        for pair in pairs:
            ids = (np.r_[pair.vertex_id, mesh.faces[pair.face_id]] if kind == 0
                   else mesh.edges[[pair.edge0_id, pair.edge1_id]].ravel())
            a, b = start[ids], end[ids]
            hit, toi = pair.ccd(a.ravel(), b.ravel(), 0., 1., ccd)
            if not hit:
                continue
            weights, normal, distance = separation(a + max(0., toi - .04) * (b - a), kind)
            if distance < 1e-9:
                weights, normal, distance = separation(a, kind)
            movable_pair = np.abs(weights[movable[ids]]).sum() > 1e-5
            if distance > 1e-9 and movable_pair and weights @ a @ normal >= 0.:
                events.append((float(toi), ids, weights, normal))
    return sorted(events, key=lambda event: event[0])[:PAIR_LIMIT]


def first_crossings(positions, fixed, sim, robot, maximum_frame):
    rest, faces, edges = sim.rest, sim.faces, sim.edges
    own = ipc.CollisionMesh(rest, edges.astype(np.int32), faces.astype(np.int32))
    checks = [("self", own, None)]
    if robot is not None:
        body = robot["body_positions"][:len(positions)]
        cross, body_ids = cross_collision_mesh(ipc, rest, faces, edges, body[0], robot["body_faces"])
        checks.append(("robot", cross, body[:, body_ids]))
    broad = ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(max_iterations=10_000, conservative_rescaling=1.)
    events, labels = {}, {}
    dtype = sim.solver.model.rest.dtype
    device = sim.solver.model.rest.device
    for name, mesh, bodies in checks:
        combined = positions if bodies is None else np.concatenate((positions, bodies), axis=1)
        combined = np.asarray(combined, dtype=np.float64)
        if ipc.has_intersections(mesh, combined[0], broad):
            events[name] = 0
            continue
        for frame in range(1, min(len(combined), maximum_frame + 1)):
            start, end = (np.asfortranarray(combined[index]) for index in (frame - 1, frame))
            if safe_segment(mesh, start, end, broad, ccd):
                continue
            events[name] = frame
            movable = np.r_[~fixed[frame], np.zeros(len(start) - len(rest), dtype=bool)]
            pairs = crossing_labels(mesh, start, end, broad, ccd, movable)
            if pairs:
                _, ids, weights, normals = zip(*pairs)
                label = ContactLabels(torch.as_tensor(np.asarray(ids), device=device),
                                      torch.as_tensor(np.asarray(weights), dtype=dtype, device=device),
                                      torch.as_tensor(np.asarray(normals), dtype=dtype, device=device),
                                      torch.as_tensor(start[len(rest):].copy(), dtype=dtype, device=device),
                                      torch.as_tensor(end[len(rest):].copy(), dtype=dtype, device=device))
                labels.setdefault(frame, []).append(label)
            break
    return events, labels


@torch.no_grad()
def prepare_windows(root, row, reference, horizon, limit, swept, *, prepared=None):
    sim, cloth, collider = load_episode(root, row, reference) if prepared is None else prepared
    solver = sim.solver
    rest = solver.model.rest
    initial = rest if "initial_positions" not in cloth else torch.as_tensor(
        cloth["initial_positions"], dtype=rest.dtype, device=rest.device)
    state = State(initial.clone(), torch.zeros_like(initial), history=reference.initial_history(initial[None]))
    states = {0: (state.positions.clone(), state.velocity.clone(), state.history.clone())}
    positions, nearby, self_gaps = [state.positions.clone()], [], []
    controls = sim.controls if limit is None else sim.controls[:limit]
    for frame, control in enumerate(controls, 1):
        _, command = configure_step(solver, control)
        solver.prepare(state, command)
        for _ in range(LEARNED_REFINEMENTS):
            solver.accept(state, solver.iterate(state, command, compute_energy=False))
        if frame % 8 == 0 and state.body_contact is not None:
            contact = state.body_contact
            gap = ((state.candidate[:, None] - contact.collision_points) * contact.collision_normals).sum(-1)
            nearby.append((frame, gap.amin()))
        if frame % 8 == 0 and getattr(reference, "joint_contact", False):
            self_gaps.append((frame, solver.joint_features[:, 20].amin()))
        solver.finish(state)
        if swept:
            positions.append(state.positions.clone())
        if frame % 8 == 0 or frame == len(controls):
            states[frame] = (state.positions.clone(), state.velocity.clone(), state.history.clone())
    switches = np.flatnonzero(np.any(cloth["active_grasp"][1:] != cloth["active_grasp"][:-1], axis=1)) + 1
    near = np.array([frame for frame, gap in nearby if -.003 <= float(gap) <= .006], dtype=int)
    episode = TrainingEpisode(sim, cloth, states, switches, near)
    maximum_start, _ = stable_prefix(episode, horizon)
    events, labels = {}, {}
    if swept and maximum_start >= 0:
        events, labels = first_crossings(torch.stack(positions).cpu().numpy(), sim.masks, sim, collider,
                                        maximum_start + horizon)
    free = ~sim.masks.any(axis=1)
    eligible = np.flatnonzero(np.convolve(free, np.ones(horizon + 1, dtype=int), mode="valid") == horizon + 1)
    free_flight_starts = eligible[eligible <= maximum_start]
    near_self = np.array([frame for frame, gap in self_gaps if float(gap) < .50], dtype=int)
    return EpisodeWindows(row, episode, maximum_start, np.r_[near, switches], events, labels, free_flight_starts, near_self)


def collect_pool(root, rows, model, reference_payload, stage, refresh_seed, groups):
    tag, horizon, cap, _, path_weight = groups[stage]
    reference = LearnedOptimizer(**NETWORK).cuda()
    reference.load_state_dict(reference_payload)
    reference.physical_iterations = LEARNED_REFINEMENTS
    reference.inertial_blend = model.inertial_blend
    rng = np.random.default_rng(refresh_seed)
    queues = []
    for family in ((1, 2) if stage == 0 and groups == GROUPS else (1, 2, 3)):
        options = [row for row in rows if row["stage"] == family and (stage != 0 or row["vertices"] <= 225)]
        queues.append(list(rng.permutation(options)))
    pool = []
    for index in range(max(map(len, queues))):
        for queue in queues:
            if index >= len(queue):
                continue
            entry = prepare_windows(root, queue[index], reference, horizon, cap, path_weight > 0)
            if entry.maximum_start >= 0 and 0 not in entry.events.values():
                entry.episode.sim.solver.network = model
                pool.append(entry)
        if len(pool) >= (4 if stage == 0 else 6):
            break
    if not pool:
        raise RuntimeError(f"No {tag} rollout has a valid training window")
    return pool


def choose_window(pool, horizon, rng):
    kind = rng.choice(("normal", "first_collision", "near"), p=(.30, .40, .30))
    event = None
    if kind == "first_collision":
        candidates = [(entry, frame) for entry in pool for frame in entry.labels if frame > 0]
        if candidates:
            entry, event = candidates[int(rng.integers(len(candidates)))]
    if event is None:
        entry = pool[int(rng.integers(len(pool)))]
        kind = "normal" if kind == "first_collision" else kind
        near = entry.near[(entry.near > 0) & (entry.near <= entry.maximum_start + horizon)]
        if kind == "near" and len(near):
            event = int(rng.choice(near))
    start = int(rng.integers(entry.maximum_start + 1)) if event is None else int(np.clip(event - 1 - horizon // 2, 0, entry.maximum_start))
    if event is None:
        kind = "normal"
    return entry, start, kind


def audit_validation(root, model, rows):
    results = {}
    for row in rows:
        sim, cloth, collider = load_episode(root, row, model)
        positions = capture_rollout(sim, model, LEARNED_REFINEMENTS, capture_update=True)
        self_audit = audit_reference(positions, sim.rest, sim.faces, sim.edges)
        robot_audit = audit_robot_contact(positions, sim.faces, sim.edges, collider, sim.masks)
        self_paths, robot_paths = self_audit["unsafe_committed_frame_segments"], robot_audit["unsafe_frame_paths"]
        edges = sim.edges
        lengths = np.linalg.norm(positions[:, edges[:, 0]] - positions[:, edges[:, 1]], axis=-1)
        reference = np.linalg.norm(sim.rest[edges[:, 0]] - sim.rest[edges[:, 1]], axis=-1).clip(.001)
        grasp = cloth["active_grasp"]
        metrics = {"self_paths": len(self_paths), "robot_paths": len(robot_paths),
                   "unsafe_paths": len(set(self_paths) | set(robot_paths)), "paths": len(positions) - 1,
                   "stretch_p99": float(np.quantile(lengths / reference, .99)),
                   "pin_peak_mm": float(1000 * np.linalg.norm((positions - sim.targets)[grasp], axis=1).max(initial=0.))}
        print("validation", row["name"], metrics, flush=True)
        results[row["name"]] = metrics
    return results


def status(output, phase, total, step, message, **extra):
    atomic_json(output / "status.json", {"phase": phase, "variant": "scratch", "total": total, "checkpoint": step,
                                        "parameters": 29142, "activity": [message], **extra})


def validation_score(results):
    return [sum(row["pin_peak_mm"] > .1 for row in results.values()),
            sum(row["unsafe_paths"] / row["paths"] for row in results.values()),
            max(row["stretch_p99"] for row in results.values())]


def select_checkpoint(output, reports, total):
    best = min(reports, key=lambda record: record["score"])
    selected = torch.load(output / f"stage-{best['step']:04d}.pt", weights_only=True, map_location="cpu")
    save_pt(output / "selected.pt", selected)
    atomic_json(output / "selection.json", {"selected": best, "stages": reports,
                "checkpoint_sha256": sha256((output / "selected.pt").read_bytes()).hexdigest()})
    status(output, "evaluation", total, total, f"검증 기준으로 {best['step']}업데이트 체크포인트 선택")


def confirm_selection(args):
    source = args.data / "dataset.json"
    config = json.loads((args.output / "config.json").read_text(encoding="utf-8"))
    if sha256(source.read_bytes()).hexdigest() != config["dataset_sha256"]:
        raise ValueError("Validation requires the dataset recorded at initialization")
    manifest = json.loads(source.read_text(encoding="utf-8"))
    valid = [row for row in manifest["episodes"] if row["split"] == "validation"]
    additional = [next(row for row in reversed(valid) if row["stage"] == stage) for stage in (1, 2, 3)]
    total = sum(config["updates"])
    screen = [json.loads((args.output / f"validation-{step:04d}.json").read_text(encoding="utf-8"))
              for step in np.cumsum(config["updates"])]
    status(args.output, "validation", total, total, "세 후보의 의복·대형 메시 검증 추가")
    reports = []
    for row in screen:
        path = args.output / f"confirmation-{row['step']:04d}.json"
        if path.is_file():
            report = json.loads(path.read_text(encoding="utf-8"))
        else:
            model = load_optimizer(args.output / f"stage-{row['step']:04d}.pt")
            results = row["cases"] | audit_validation(args.data, model, additional)
            report = row | {"cases": results, "score": validation_score(results)}
            atomic_json(path, report)
        reports.append(report)
    select_checkpoint(args.output, reports, total)


def train(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    source = args.data / "dataset.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    rows = [row for row in manifest["episodes"] if row["split"] == "train"]
    valid = [row for row in manifest["episodes"] if row["split"] == "validation"]
    validation = [next(row for row in valid if row["stage"] == step) for step in (1, 2, 3)]
    total = sum(args.updates)
    continuation = args.initial_checkpoint
    version = "v0.15B" if continuation else "v0.15A"
    groups = CONTINUATION_GROUPS if continuation else GROUPS
    configuration = {"version": version, "initialization": "LiNE v0.15A" if continuation else "random",
                     "seed": args.seed, "updates": args.updates,
                     "dataset_sha256": sha256(source.read_bytes()).hexdigest(), "training": len(rows),
                     "validation": len(valid), "selection_episodes": [row["name"] for row in validation],
                     "teacher_checkpoints": 0, "teacher_position_targets": 0, "dat": False, "calls_per_step": 5,
                     "stage_specs": [list(spec) for spec in groups], "pool_refresh": args.refresh,
                     "accumulation": ACCUMULATION, "inertial_blend": .95}
    if continuation:
        configuration["initial_checkpoint_sha256"] = sha256(continuation.read_bytes()).hexdigest()
    if args.free_flight_weight:
        configuration["free_flight_weight"] = args.free_flight_weight
        configuration["free_flight_start_after"] = sum(args.updates[:2])
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output / "config.json"
    resume = args.output / "resume.pt"
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume.is_file() else {}
    if metadata_path.is_file():
        saved_config = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved_config != configuration:
            continuing_prefix = (args.free_flight_weight and state.get("step", 0) <= sum(args.updates[:2]) and
                                 saved_config == {key: value for key, value in configuration.items()
                                                  if not key.startswith("free_flight_")})
            if not continuing_prefix:
                raise ValueError("The existing output has a different training configuration")
    atomic_json(metadata_path, configuration)
    if continuation and not resume.is_file():
        source_weights = torch.load(continuation, map_location="cpu", weights_only=True)
        if (source_weights.get("version") != "v0.15A" or source_weights.get("dat") is not False
                or source_weights.get("physical_iterations") != LEARNED_REFINEMENTS):
            raise ValueError("v0.15B must start from a five-update, no-DAT LiNE v0.15A checkpoint")
        del source_weights
    initial = resume if resume.is_file() else continuation
    model = load_optimizer(initial) if initial else LearnedOptimizer(**NETWORK).cuda()
    model.physical_iterations = LEARNED_REFINEMENTS
    model.inertial_blend = configuration["inertial_blend"]
    model.minimum_step_m = 0.
    optimizers, _, _ = configure_optimizers(model, energy_weight=1.)
    if state:
        for optimizer, saved in zip(optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
    else:
        save_pt(args.output / "initial.pt", payload(model, version))
    step = state.get("step", 0)
    trim_previous_log(args.output / "train.jsonl", "scratch", step)
    cumulative = state.get("cumulative_loss", 0.)
    for stage, updates in enumerate(args.updates):
        begin, end = sum(args.updates[:stage]), sum(args.updates[:stage + 1])
        validation_path = args.output / f"validation-{end:04d}.json"
        if step > end or (step == end and validation_path.is_file()):
            continue
        name, horizon, _, rate, weight = groups[stage]
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = rate
        pool = []
        for update in range(max(begin, step) + 1, end + 1):
            block = begin + (update - begin - 1) // args.refresh * args.refresh
            if not pool or state.get("pool_block") != block:
                status(args.output, "training", total, step, f"{name} · 자체 롤아웃에서 학습 창 수집")
                reference = (state["pool_weights"] if state.get("pool_block") == block else
                             {key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
                pool = collect_pool(args.data, rows, model, reference, stage, args.seed + block, groups)
                state.update(pool_block=block, pool_weights=reference)
                atomic_json(args.output / f"pool-{block:04d}.json", [{"episode": item.row["name"], "start_max": item.maximum_start,
                            "first_crossing_frames": item.events, "labeled_frames": sorted(item.labels)} for item in pool])
            r = update_step(model, optimizers, pool, horizon, stage, weight, args.seed + update, args.output, update,
                            free_flight_weight=args.free_flight_weight if stage == 2 else 0.)
            cumulative += r["loss"]
            step = update
            state.update(payload(model, version), step=step, cumulative_loss=cumulative,
                         optimizers=[opt.state_dict() for opt in optimizers])
            save_pt(resume, state)
            r.update(step=step, stage=name, horizon=horizon, variant="scratch", cumulative_loss=cumulative)
            with (args.output / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(r) + "\n")
            status(args.output, "training", total, step, f"{name} · 누적 손실 {cumulative:.4g}")
            print(json.dumps(r), flush=True)
        status(args.output, "validation", total, end, f"{name} · 보류한 검증 에피소드 재생")
        results = audit_validation(args.data, model, validation)
        score = validation_score(results)
        save_pt(args.output / f"stage-{end:04d}.pt", payload(model, version))
        atomic_json(validation_path, {"stage": name, "step": end, "score": score, "cases": results})
    confirmed = [args.output / f"confirmation-{step:04d}.json" for step in np.cumsum(args.updates)]
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in
               (confirmed if all(path.is_file() for path in confirmed) else sorted(args.output.glob("validation-*.json")))]
    select_checkpoint(args.output, reports, total)


def payload(model, version="v0.15A"):
    return {"network": model.state_dict(), "config": NETWORK, "physical_iterations": LEARNED_REFINEMENTS,
            "inertial_blend": model.inertial_blend, "minimum_step_m": 0., "dat": False, "version": version}


def update_step(model, optimizers, pool, horizon, stage, weight, seed, output, step, *, free_flight_weight=0.):
    started = perf_counter()
    rng = np.random.default_rng(seed)
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    accepted, rejected, visited = [], 0, set()
    free_pool = [entry for entry in pool if len(entry.free_flight_starts)] if free_flight_weight else []
    for _ in range(ACCUMULATION * 6):
        if not accepted and free_pool:
            entry = free_pool[int(rng.integers(len(free_pool)))]
            start, kind = int(rng.choice(entry.free_flight_starts)), "free_flight"
        else:
            entry, start, kind = choose_window(pool, horizon, rng)
        key = entry.row["name"], start
        if key in visited:
            continue
        visited.add(key)
        labels = {frame: (lambda path, group=group: torch.stack([item(path) for item in group]).mean())
                  for frame, group in entry.labels.items() if start < frame <= start + horizon}
        flight_frames = []
        loss, physical, _ = differentiable_window(
            entry.episode, model, start, horizon, stage > 0, path_objective=labels, path_weight=weight,
            free_flight_weight=free_flight_weight, free_flight_frames=flight_frames)
        raw = float(loss.detach())
        if not np.isfinite(raw) or abs(raw) > 50.:
            rejected += 1
            continue
        (loss / ACCUMULATION).backward()
        accepted.append((raw, float(physical), kind, len(labels),
                         int(torch.stack(flight_frames).sum()) if flight_frames else 0))
        if len(accepted) == ACCUMULATION:
            break
    if len(accepted) != ACCUMULATION:
        raise RuntimeError(f"Only {len(accepted)} usable training windows at step {step} in {output}")
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True))
    for optimizer in optimizers:
        optimizer.step()
    return {"loss": float(np.mean([x[0] for x in accepted])), "physical_loss": float(np.mean([x[1] for x in accepted])),
            "windows": [x[2] for x in accepted], "labeled_frames": sum(x[3] for x in accepted),
            "free_flight_frames": sum(x[4] for x in accepted),
            "rejected": rejected, "gradient_norm": norm, "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=151)
    parser.add_argument("--updates", type=int, nargs=3, default=[48, 40, 40])
    parser.add_argument("--refresh", type=int, default=16)
    parser.add_argument("--initial-checkpoint", type=Path, help="Continue without teacher supervision from a LiNE checkpoint")
    parser.add_argument("--free-flight-weight", type=float, default=0.,
                        help="Weight of the analytic center-of-mass loss in the last stage of v0.15B")
    parser.add_argument("--confirm-selection", action="store_true", help="Add independent garment and resolution validation before held-out evaluation")
    args = parser.parse_args()
    if min(*args.updates, args.refresh) < 1:
        parser.error("Every curriculum stage and the pool refresh interval must be positive")
    if not np.isfinite(args.free_flight_weight) or args.free_flight_weight < 0 or (
            args.free_flight_weight and args.initial_checkpoint is None):
        parser.error("A nonnegative free-flight weight is available for v0.15B continuation")
    if args.confirm_selection:
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        ipc.set_logger_level(ipc.LoggerLevel.error)
        confirm_selection(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
