"""Train and validate the five-update LiNE optimizer with joint contact features."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from check_nedo_fold import ipc
from build_nedo_endtoend import two_fold_controls
from evaluate_nedo_endtoend import archive
from nedo_compact import ROOT, FiveUpdateCloth, LEARNED_REFINEMENTS, load_optimizer
from line_robot_optimizer import JointContactOptimizer
from run_nedo_fold import sheet
from run_nedo_robot_four_layer import blend, rounded_fold
from train_line_v014c import (TrainingEpisode, atomic_json, differentiable_window, load_episode, save_pt,
                             trim_previous_log)
from train_line_v015a import DATA, audit_validation, choose_window, prepare_windows


OUTPUT = ROOT / "outputs/line-v016"
BASE = ROOT / "outputs/line-v014c/stability/multi/selected.pt"
BASE_SHA256 = "58848208dba6bc977c0a7995e9c2b724aa1819f6058fda5ed015fb3f0dc5303b"
ACCUMULATION = 4
STAGES = (
    {"name": "shape", "horizon": 8, "rate": 2e-5, "references": 3, "prefix": 240, "roll_in": 6,
     "contacts": (.22, .18), "position": .08, "path": .08},
    {"name": "contact", "horizon": 12, "rate": 8e-6, "references": 2, "prefix": 520, "roll_in": 12,
     "contacts": (.30, .24), "position": .07, "path": .17},
    {"name": "closed_loop", "horizon": 16, "rate": 4e-6, "references": 2, "prefix": None, "roll_in": 24,
     "contacts": (.32, .28), "position": .06, "path": .22},
)


def model_payload(model, config):
    features = "joint-local" if model.local_contact else "joint-gated" if model.gated_contact else "joint"
    return {"network": model.state_dict(), "config": config, "physical_iterations": LEARNED_REFINEMENTS,
            "minimum_step_m": model.minimum_step_m, "inertial_blend": model.inertial_blend,
            "contact_features": features, "dat": False, "version": "v0.16"}


def initial_model(source):
    if sha256(source.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("Use the published, independently trained LiNE v0.14C checkpoint")
    payload = torch.load(source, weights_only=True, map_location="cpu")
    model = JointContactOptimizer(**payload["config"])
    inherited, unexpected = model.load_state_dict(payload["network"], strict=False)
    if inherited != ["contact_encoder.weight"] or unexpected:
        raise ValueError("The source network parameters are incompatible with the new contact projection")
    model.minimum_step_m, model.inertial_blend = payload["minimum_step_m"], payload["inertial_blend"]
    model.physical_iterations = LEARNED_REFINEMENTS
    model.robot_contact_response = "committed"
    return model.cuda().eval(), payload["config"]


def reference_episodes(data, rows, folder, records, model, horizon):
    if not records or records["config"]["solver"] != "Newton VBD":
        raise ValueError("v0.16 position targets must come from the audited classical physics generator")
    train = {row["name"]: row for row in rows}
    result = []
    for name, detail in records["results"].items():
        if detail["clean_through"] < horizon:
            continue
        sim, cloth, _ = load_episode(data, train[name], model)
        cpu_positions = archive(folder / f"{name}.npz")["positions"]
        if len(cpu_positions) != detail["clean_through"] + 1 or cpu_positions.shape[1:] != sim.rest.shape:
            raise ValueError(f"Invalid clean reference prefix for {name}")
        positions = torch.as_tensor(cpu_positions, device=sim.solver.model.rest.device)
        dt = sim.solver.model.config.dt
        states = {}
        for frame in range(0, len(positions), 8):
            pos = positions[frame]
            velocity = (pos - positions[frame - 1]) / dt if frame else torch.zeros_like(pos)
            states[frame] = (pos, velocity, model.initial_history(pos[None]))
        activity = cloth["active_grasp"]
        events = np.flatnonzero(np.any(activity[1:] != activity[:-1], axis=1)) + 1
        result.append((TrainingEpisode(sim, cloth, states, events, np.empty(0, dtype=int)), positions, name))
    if not result:
        raise ValueError("No collision-free physical reference window is available")
    return result


def on_policy_pool(args, rows, model, stage, rng):
    pool = []
    for family in (1, 2, 3):
        available = [row for row in rows if row["stage"] == family]
        for index in rng.permutation(len(available)):
            row = available[int(index)]
            entry = prepare_windows(args.data, row, model, stage["horizon"], stage["prefix"], True)
            if entry.maximum_start >= 0 and 0 not in entry.events.values():
                pool.append(entry)
                break
    if stage["name"] != "shape":
        resolution = int(rng.choice((11, 13, 15, 19)))
        rest, faces, _ = sheet(resolution, float(rng.uniform(.31, .47)))
        index = int(rng.integers(3))
        time = np.arange(1 + int(rng.integers(750, 836))) / 300.
        masks, targets = two_fold_controls(rest.numpy(), time, index)
        sim = FiveUpdateCloth(rest.numpy(), faces.numpy(), targets, masks, model)
        name = f"procedural-double-fold-{resolution}-{index}"
        fold = prepare_windows(args.data, {"name": name}, model, stage["horizon"], stage["prefix"], True,
                               prepared=(sim, {"active_grasp": masks}, None))
        if fold.maximum_start >= 0 and 0 not in fold.events.values():
            pool.append(fold)
    if stage["name"] == "closed_loop":
        press = folded_contact_probe(args.data, model, stage["horizon"], rng)
        if press.maximum_start >= 0 and 0 not in press.events.values():
            pool.append(press)
    if not pool:
        raise RuntimeError("Could not build any finite free-running training window")
    return pool


def folded_contact_probe(data, model, horizon, rng):
    resolution = int(rng.choice((13, 15, 19)))
    rest, faces, _ = sheet(resolution, float(rng.uniform(.31, .39)))
    rest = rest.numpy()
    allowance = float(rng.uniform(.0042, .0062))
    initial = rounded_fold(rest, 0, np.pi, allowance, 0.).astype(np.float32)
    time = np.arange(181) / 300.
    lower = (rest[:, 0] == rest[:, 0].min()) & (np.abs(rest[:, 2]) > .08)
    upper = (rest[:, 0] == rest[:, 0].max()) & (np.abs(rest[:, 2]) > .08)
    masks = np.broadcast_to(lower | upper, (len(time), len(rest)))
    targets = np.broadcast_to(initial, (len(time), *rest.shape)).copy()
    press = blend(time, .03, .31)
    targets[:, upper, 1] -= (.75 * initial[upper, 1])[None] * press[:, None]
    targets[:, upper, 2] += .010 * blend(time, .23, .54)[:, None]
    sim = FiveUpdateCloth(rest, faces.numpy(), targets, masks, model)
    cloth = {"active_grasp": masks, "initial_positions": initial}
    return prepare_windows(data, {"name": f"folded-layer-press-{resolution}"}, model, horizon, None, True,
                           prepared=(sim, cloth, None))


def select_hard_window(pool, horizon, rng, kind):
    cases = [(item, item.events[kind]) for item in pool if item.events.get(kind) in item.labels]
    if not cases:
        if kind == "self":
            near = [(item, frame) for item in pool for frame in item.near_self_contact
                    if frame <= item.maximum_start + horizon]
            if near:
                item, frame = near[int(rng.integers(len(near)))]
                return item, int(np.clip(frame - horizon // 2, 0, item.maximum_start)), "self_near"
        return choose_window(pool, horizon, rng)
    item, frame = cases[int(rng.integers(len(cases)))]
    return item, int(np.clip(frame - horizon // 2, 0, item.maximum_start)), kind


def training_update(model, optimizer, pool, references, stage, rng):
    begin = perf_counter()
    optimizer.zero_grad(set_to_none=True)
    losses, categories, rejected = [], [], 0
    horizon = stage["horizon"]
    for _ in range(4 * ACCUMULATION):
        slot = len(losses)
        if slot == ACCUMULATION:
            break
        if slot < stage["references"]:
            episode, positions, _ = references[int(rng.integers(len(references)))]
            last = len(positions) - 1 - horizon
            start, kind = int(rng.integers(last + 1)), "physical_reference"
            labels = None
        else:
            expected = "self" if slot == stage["references"] else "robot"
            item, start, kind = select_hard_window(pool, horizon, rng, expected)
            episode, positions = item.episode, None
            labels = {frame: (lambda path, group=group: torch.stack([label(path) for label in group]).mean())
                      for frame, group in item.labels.items() if start < frame <= start + horizon}
        loss, _, _ = differentiable_window(
            episode, model, start, horizon, True, path_objective=labels, path_weight=stage["path"],
            free_flight_weight=.5, targets=positions, position_weight=stage["position"],
            roll_in_steps=stage["roll_in"], contact_weights=stage["contacts"])
        value = float(loss.detach())
        if not np.isfinite(value) or abs(value) > 50:
            rejected += 1
            continue
        (loss / ACCUMULATION).backward()
        losses.append(value)
        categories.append(kind)
    if len(losses) != ACCUMULATION:
        raise RuntimeError(f"Only {len(losses)} usable windows in the v0.16 update")
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True))
    optimizer.step()
    return {"loss": float(np.mean(losses)), "rejected": rejected, "windows": categories,
            "gradient_norm": norm, "seconds": perf_counter() - begin}


def status(output, phase, total, step, parameters, text):
    atomic_json(output / "status.json", {"phase": phase, "total": total, "checkpoint": step,
                                        "parameters": parameters, "variant": "joint", "activity": [text]})


def train(args):
    source = args.data / "dataset.json"
    rows = json.loads(source.read_text(encoding="utf-8"))["episodes"]
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "validation"]
    validation = [next(row for row in val_rows if row["stage"] == stage) for stage in (1, 2, 3)]
    physical = json.loads((args.targets / "manifest.json").read_text(encoding="utf-8"))
    digest = sha256(source.read_bytes()).hexdigest()
    if physical["config"]["dataset_sha256"] != digest:
        raise ValueError("Physical target data does not match the training split")
    config = {"version": "v0.16", "dataset_sha256": digest, "initial_checkpoint_sha256": BASE_SHA256,
              "updates": args.updates, "seed": args.seed, "training": len(train_rows), "validation": len(val_rows),
              "stage_specs": [{**stage, "contacts": list(stage["contacts"])} for stage in STAGES],
              "selection_episodes": [row["name"] for row in validation], "physical_target_config": physical["config"],
              "teacher_checkpoints": 0, "teacher_position_targets": 0, "calls_per_step": LEARNED_REFINEMENTS,
              "dat": False, "pool_refresh": args.refresh, "accumulation": ACCUMULATION}
    args.output.mkdir(parents=True, exist_ok=True)
    config_file = args.output / "config.json"
    resume_file = args.output / "resume.pt"
    config["contact_stage_backbone_lr_factor"] = .25
    config["gate_contact_from_update"] = args.updates[0] + 1
    config["local_contact_from_update"] = sum(args.updates[:2]) + 1
    if config_file.is_file():
        stored = json.loads(config_file.read_text(encoding="utf-8"))
        if stored != config:
            legacy = {key: value for key, value in config.items()
                      if key not in ("contact_stage_backbone_lr_factor", "gate_contact_from_update",
                                     "local_contact_from_update")}
            gated = {key: value for key, value in config.items() if key != "local_contact_from_update"}
            recorded_step = (torch.load(resume_file, weights_only=True, map_location="cpu")["step"]
                             if resume_file.is_file() else -1)
            if not ((stored == legacy and 0 <= recorded_step <= args.updates[0]) or
                    (stored == gated and 0 <= recorded_step <= sum(args.updates[:2]) + 2)):
                raise ValueError("The output contains a v0.16 run with different settings")
    atomic_json(config_file, config)
    if resume_file.is_file():
        resume = torch.load(resume_file, weights_only=True, map_location="cpu")
        model, architecture = load_optimizer(resume_file), resume["config"]
    else:
        resume = {}
        model, architecture = initial_model(args.source)
        save_pt(args.output / "initial.pt", model_payload(model, architecture))
    params = sum(p.numel() for p in model.parameters())
    contact_parameters = list(model.contact_encoder.parameters())
    base_parameters = [p for name, p in model.named_parameters() if not name.startswith("contact_encoder.")]
    optimizer = torch.optim.AdamW([{"params": base_parameters}, {"params": contact_parameters}], weight_decay=1e-6)
    if resume:
        optimizer.load_state_dict(resume["optimizer"])
    step, cumulative = resume.get("step", 0), resume.get("cumulative_loss", 0.)
    total = sum(args.updates)
    contact_end = sum(args.updates[:2])
    if step >= contact_end and not model.local_contact:
        if step > contact_end + 2 or not (args.output / f"validation-{contact_end:04d}.json").is_file():
            raise ValueError("The local contact stage must start from the validated contact milestone")
        save_pt(args.output / f"resume-pre-local-{step:04d}.pt", resume)
        if step > contact_end:
            log = (args.output / "train.jsonl").read_text(encoding="utf-8").splitlines()
            cumulative = next(row["cumulative_loss"] for row in map(json.loads, reversed(log))
                              if row["step"] == contact_end)
        baseline_model, _ = initial_model(args.source)
        model.load_state_dict(baseline_model.state_dict())
        model.gated_contact, model.local_contact = True, True
        step = contact_end
        optimizer.state.clear()
        resume = model_payload(model, architecture) | {"step": step, "cumulative_loss": cumulative,
                                                       "optimizer": optimizer.state_dict()}
        save_pt(resume_file, resume)
    trim_previous_log(args.output / "train.jsonl", "joint", step)
    for stage_index, (stage, count) in enumerate(zip(STAGES, args.updates)):
        begin = sum(args.updates[:stage_index])
        end = begin + count
        validation_file = args.output / f"validation-{end:04d}.json"
        if step > end or step == end and validation_file.is_file():
            continue
        stage_data = args.output / f"physical-stage-{stage_index + 1}.json"
        if stage_data.is_file():
            physical = json.loads(stage_data.read_text(encoding="utf-8"))
        else:
            physical = json.loads((args.targets / "manifest.json").read_text(encoding="utf-8"))
            if physical["config"] != config["physical_target_config"]:
                raise ValueError("Training and cached physical targets have different settings")
            atomic_json(stage_data, physical)
        references = reference_episodes(args.data, train_rows, args.targets, physical, model, stage["horizon"])
        model.gated_contact, model.local_contact = stage_index > 0, stage_index == 2
        if model.local_contact and step < begin:
            baseline_model, _ = initial_model(args.source)
            model.load_state_dict(baseline_model.state_dict())
            optimizer.state.clear()
        for parameter in base_parameters:
            parameter.requires_grad_(not model.local_contact)
        optimizer.param_groups[0]["lr"] = stage["rate"] * (config["contact_stage_backbone_lr_factor"] if stage_index else 1.)
        optimizer.param_groups[1]["lr"] = 4. * stage["rate"]
        for update in range(max(step, begin) + 1, end + 1):
            block = begin + (update - begin - 1) // args.refresh * args.refresh
            if update == max(step, begin) + 1 or (update - begin - 1) % args.refresh == 0:
                status(args.output, "training", total, update - 1, params, f"{stage['name']} · 자체 롤아웃 접촉 채굴")
                collector = JointContactOptimizer(**architecture).cuda().eval()
                collector.load_state_dict(resume["pool_weights"] if resume.get("pool_block") == block else model.state_dict())
                collector.minimum_step_m, collector.inertial_blend = model.minimum_step_m, model.inertial_blend
                collector.physical_iterations = LEARNED_REFINEMENTS
                collector.gated_contact = model.gated_contact
                collector.local_contact = model.local_contact
                pool = on_policy_pool(args, train_rows, collector, stage, np.random.default_rng(args.seed + block))
                if resume.get("pool_block") != block:
                    resume.update(pool_block=block, pool_weights={k: v.detach().cpu().clone()
                                                                 for k, v in collector.state_dict().items()})
                for entry in pool:
                    entry.episode.sim.solver.network = model
                atomic_json(args.output / f"pool-{block:04d}.json",
                            [{"episode": item.row["name"], "first_crossing": item.events} for item in pool])
            result = training_update(model, optimizer, pool, references, stage, np.random.default_rng(args.seed + update))
            cumulative += result["loss"]
            resume.update(model_payload(model, architecture), step=update, cumulative_loss=cumulative,
                          optimizer=optimizer.state_dict())
            save_pt(resume_file, resume)
            result.update(step=update, horizon=stage["horizon"], variant="joint", stage=stage["name"],
                          cumulative_loss=cumulative)
            with (args.output / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result) + "\n")
            status(args.output, "training", total, update, params, stage["name"])
            print(json.dumps(result), flush=True)
        status(args.output, "validation", total, end, params, f"{stage['name']} · 교차와 그립 재생 검증")
        save_pt(args.output / f"stage-{end:04d}.pt", model_payload(model, architecture))
        atomic_json(validation_file, {"step": end, "cases": audit_validation(args.data, model, validation)})
    status(args.output, "evaluation", total, total, params, "학습 완료 · 독립 물리 기준으로 후보 평가")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--targets", type=Path, default=OUTPUT / "physical-targets")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=BASE)
    parser.add_argument("--updates", nargs=3, type=int, default=[32, 64, 96])
    parser.add_argument("--refresh", type=int, default=24)
    parser.add_argument("--seed", type=int, default=160)
    args = parser.parse_args()
    if min(*args.updates, args.refresh) < 1:
        parser.error("All stages and the pool refresh interval must contain at least one update")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    args.output.mkdir(parents=True, exist_ok=True)
    pid_file = args.output / "training-pid.json"
    if pid_file.is_file():
        previous_pid = json.loads(pid_file.read_text(encoding="utf-8"))["pid"]
        if Path(f"/proc/{previous_pid}").exists():
            raise RuntimeError("Another v0.16 training process is active")
        pid_file.unlink()
    with pid_file.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid()}, stream)
    try:
        train(args)
    finally:
        pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
