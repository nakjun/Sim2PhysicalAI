"""Train a randomly initialized LiNE on cloth physics and independent Panda trajectories."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch

from check_nedo_fold import ipc
from nedo_compact import ROOT, LEARNED_REFINEMENTS, load_optimizer
from line_robot_optimizer import JointContactOptimizer
from train_line_v014c import atomic_json, differentiable_window, save_pt, trim_previous_log
from train_line_v015a import DATA, NETWORK, audit_validation
from train_line_v016 import (OUTPUT as V016, model_payload, on_policy_pool, reference_episodes,
                             select_hard_window)


RUN = ROOT / "outputs/line-v016b"
SPECS = (
    {"name": "shape", "horizon": 1, "rate": 1e-4, "position": .12, "roll_in": 0, "prefix": 180,
     "path": 0., "contacts": [.20, .18]},
    {"name": "contact", "horizon": 4, "rate": 3e-5, "position": .08, "roll_in": 6, "prefix": 440,
     "path": .16, "contacts": [.25, .22]},
    {"name": "closed_loop", "horizon": 8, "rate": 1e-5, "position": .06, "roll_in": 12, "prefix": None,
     "path": .20, "contacts": [.30, .27]},
)


def fresh_model():
    model = JointContactOptimizer(**NETWORK)
    torch.nn.init.zeros_(model.direction_head[-1].weight)
    torch.nn.init.zeros_(model.direction_head[-1].bias)
    model.minimum_step_m = 0.
    model.inertial_blend = 1.
    model.physical_iterations = LEARNED_REFINEMENTS
    model.gated_contact = model.local_contact = model.gravity_seed = True
    return model.cuda().eval()


def payload(model):
    return model_payload(model, NETWORK) | {"version": "v0.16B", "gravity_seed": True}


def status(run, phase, total, step, detail):
    atomic_json(run / "status.json", {"phase": phase, "variant": "scratch-robot", "total": total,
                                     "checkpoint": step, "parameters": 30294, "activity": [detail]})


def robot_expansion(args, rows):
    source = args.expansion / "dataset.json"
    limit = perf_counter() + 1800
    while not source.is_file():
        if perf_counter() > limit:
            raise FileNotFoundError(f"Timed out waiting for the expanded Panda trajectories at {source}")
        sleep(5)
    contents = json.loads(source.read_text(encoding="utf-8"))
    extra = contents["episodes"]
    if not extra or any(row["split"] != "train" for row in extra):
        raise ValueError("Robot expansion must contain training episodes exclusively")
    if {row["motion_family"] for row in rows} & {row["motion_family"] for row in extra}:
        raise ValueError("Robot expansion includes an existing motion family")
    normalized = [row | {key: str((args.expansion / row[key]).resolve()) for key in ("episode", "colliders")}
                  for row in extra]
    return normalized, sha256(source.read_bytes()).hexdigest()


def labeled_windows(args, rows, model, stage, extra, snapshot):
    if snapshot.is_file():
        records = json.loads(snapshot.read_text(encoding="utf-8"))
    else:
        records = {"base": json.loads((args.targets / "manifest.json").read_text(encoding="utf-8"))}
        manifest = args.expanded_targets / "manifest.json"
        if extra and manifest.is_file():
            records["expanded"] = json.loads(manifest.read_text(encoding="utf-8"))
        atomic_json(snapshot, records)
    base = records["base"]
    windows = reference_episodes(args.data, rows, args.targets, base, model, stage["horizon"])
    if extra and "expanded" in records:
        expanded = records["expanded"]
        if expanded["config"]["dataset_sha256"] != sha256((args.expansion / "dataset.json").read_bytes()).hexdigest():
            raise ValueError("Expanded targets come from a different robot trajectory manifest")
        if any(record["clean_through"] >= stage["horizon"] for record in expanded["results"].values()):
            windows += reference_episodes(args.data, extra, args.expanded_targets, expanded, model, stage["horizon"])
    return windows


def train_window(episode, model, start, stage, targets=None, labels=None):
    loss, _, _ = differentiable_window(
        episode, model, start, stage["horizon"], True, targets=targets, position_weight=stage["position"],
        path_objective=labels, path_weight=stage["path"], free_flight_weight=.5,
        roll_in_steps=stage["roll_in"], contact_weights=stage["contacts"])
    return loss


def update(model, optimizer, references, pool, stage, rng, step):
    begin = perf_counter()
    horizon = stage["horizon"]
    optimizer.zero_grad(set_to_none=True)
    losses, windows, rejected = [], [], 0
    for _ in range(12):
        if len(losses) == 2:
            break
        if not pool or not losses:
            episode, poses, name = references[int(rng.integers(len(references)))]
            last = len(poses) - 1 - horizon
            start = int(rng.integers(last // 8 + 1)) * 8 if horizon == 1 else int(rng.integers(last + 1))
            loss = train_window(episode, model, start, stage, targets=poses)
            label = f"physics:{name}"
        else:
            kind = "robot" if step % 2 else "self"
            item, start, label = select_hard_window(pool, horizon, rng, kind)
            labels = {frame: (lambda path, group=group: torch.stack([part(path) for part in group]).mean())
                      for frame, group in item.labels.items() if start < frame <= start + horizon}
            loss = train_window(item.episode, model, start, stage, labels=labels)
            label += f":{item.row['name']}"
        value = float(loss.detach())
        if not np.isfinite(value) or abs(value) > 45.:
            rejected += 1
            continue
        (loss / 2).backward()
        losses.append(value)
        windows.append(label)
    if len(losses) != 2:
        raise RuntimeError("The requested v0.16B update has too few finite training windows")
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True))
    optimizer.step()
    return {"loss": float(np.mean(losses)), "windows": windows, "rejected": rejected,
            "gradient_norm": grad, "seconds": perf_counter() - begin}


def train(args):
    source = args.data / "dataset.json"
    records = json.loads(source.read_text(encoding="utf-8"))["episodes"]
    rows = [row for row in records if row["split"] == "train"]
    validation = [next(row for row in records if row["split"] == "validation" and row["stage"] == stage)
                  for stage in (1, 2, 3)]
    split_hash = sha256(source.read_bytes()).hexdigest()
    target_config = json.loads((args.targets / "manifest.json").read_text(encoding="utf-8"))["config"]
    if target_config["dataset_sha256"] != split_hash:
        raise ValueError("Training targets and body-control split do not match")
    manifest = {"version": "v0.16B", "seed": args.seed, "initialization": "random",
                "updates": args.updates, "stage_specs": list(SPECS), "accumulation": 2, "pool_refresh": args.refresh,
                "dataset_sha256": split_hash, "training": len(rows), "validation": len(records) - len(rows),
                "selection_episodes": [row["name"] for row in validation], "gravity_seed": True,
                "physical_target_config": target_config, "teacher_checkpoints": 0, "teacher_position_targets": 0,
                "calls_per_step": LEARNED_REFINEMENTS, "dat": False}
    args.output.mkdir(parents=True, exist_ok=True)
    config_path, resume_path = args.output / "config.json", args.output / "resume.pt"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("The output already contains a run with different training settings")
    atomic_json(config_path, manifest)
    if resume_path.is_file():
        model = load_optimizer(resume_path)
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
    else:
        model, state = fresh_model(), {}
        save_pt(args.output / "initial.pt", payload(model))
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=1e-6)
    if state:
        optimizer.load_state_dict(state["optimizer"])
    step, cumulative = state.get("step", 0), state.get("cumulative_loss", 0.)
    total = sum(args.updates)
    log = args.output / "train.jsonl"
    trim_previous_log(log, "scratch-robot", step)
    for stage_index, (stage, count) in enumerate(zip(SPECS, args.updates)):
        begin = sum(args.updates[:stage_index])
        end = begin + count
        validation_path = args.output / f"validation-{end:04d}.json"
        if step > end or step == end and validation_path.is_file():
            continue
        extra = []
        if stage_index:
            status(args.output, "data", total, step, "추가 Panda 타임라인과 접촉체 입력 확인")
            extra, digest = robot_expansion(args, records)
            atomic_json(args.output / "robot-expansion.json", {"episodes": len(extra), "dataset_sha256": digest})
        references = labeled_windows(args, rows, model, stage, extra,
                                     args.output / f"targets-stage-{stage_index + 1}.json")
        atomic_json(args.output / f"training-split-{stage_index + 1}.json",
                    {"physical_windows": [record[2] for record in references],
                     "robot_episode_count": len(rows) + len(extra)})
        optimizer.param_groups[0]["lr"] = stage["rate"]
        pool = []
        for current in range(max(step, begin) + 1, end + 1):
            block = begin + (current - begin - 1) // args.refresh * args.refresh
            if stage_index and (not pool or state.get("pool_block") != block):
                status(args.output, "training", total, current - 1, f"{stage['name']} · 자체 롤아웃 접촉 후보")
                collector = fresh_model()
                collector.load_state_dict(state["pool_weights"] if state.get("pool_block") == block else model.state_dict())
                # All sampled robot scenes after the first stage come from the new motion families.
                pool = on_policy_pool(args, extra, collector, stage, np.random.default_rng(args.seed + block))
                if state.get("pool_block") != block:
                    state.update(pool_block=block, pool_weights={k: v.detach().cpu().clone()
                                                               for k, v in collector.state_dict().items()})
                for item in pool:
                    item.episode.sim.solver.network = model
                atomic_json(args.output / f"pool-{block:04d}.json",
                            [{"episode": item.row["name"], "first_crossings": item.events} for item in pool])
            record = update(model, optimizer, references, pool, stage, np.random.default_rng(args.seed + current), current)
            cumulative += record["loss"]
            state.update(payload(model), step=current, cumulative_loss=cumulative, optimizer=optimizer.state_dict())
            save_pt(resume_path, state)
            record.update(step=current, stage=stage["name"], variant="scratch-robot", cumulative_loss=cumulative)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            status(args.output, "training", total, current, stage["name"])
            if current % 8 == 0 or current == end:
                print(json.dumps(record), flush=True)
        status(args.output, "validation", total, end, f"{stage['name']} · 별도 로봇 장면 재생")
        save_pt(args.output / f"stage-{end:04d}.pt", payload(model))
        atomic_json(validation_path, {"step": end, "cases": audit_validation(args.data, model, validation)})
    status(args.output, "evaluation", total, total, "스크래치 학습 완료 · 독립 검증 대기")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--targets", type=Path, default=V016 / "physical-targets")
    parser.add_argument("--expansion", type=Path, default=RUN / "robot-expansion")
    parser.add_argument("--expanded-targets", type=Path, default=RUN / "physical-targets")
    parser.add_argument("--updates", type=int, nargs=3, default=[384, 384, 256])
    parser.add_argument("--refresh", type=int, default=48)
    parser.add_argument("--seed", type=int, default=1616)
    args = parser.parse_args()
    if min(args.refresh, *args.updates) < 1:
        parser.error("The curriculum and refresh intervals must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    args.output.mkdir(parents=True, exist_ok=True)
    pid_file = args.output / "training-pid.json"
    if pid_file.is_file():
        pid = json.loads(pid_file.read_text(encoding="utf-8"))["pid"]
        if Path(f"/proc/{pid}").exists():
            raise RuntimeError("Another v0.16B training process is active")
        pid_file.unlink()
    with pid_file.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid()}, stream)
    try:
        train(args)
    finally:
        pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
