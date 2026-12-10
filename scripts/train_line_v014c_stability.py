"""Compare guarded, teacher-free LiNE training on audited robot episodes."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
import json
from math import isfinite
from pathlib import Path
from shutil import copy2
from time import perf_counter

import numpy as np
import torch

from build_line_v014c_robot import STAGES
from check_nedo_fold import ipc
from nedo_compact import load_optimizer
from prepare_line_v014c_stability import DATA
from train_line_v014c import (SOURCE, WINDOWS, TrainingEpisode, atomic_json, differentiable_window, report_status,
                             roll_in_episode, save_pt, terminal_consistency, trim_previous_log, validate, validation_score)


ROOT = DATA.parent
START_RATES = {"lr-1e-6": 1e-6, "lr-3e-6": 3e-6}
PHYSICAL_LIMIT = 5.
RAW_LOSS_LIMIT = 50.
TERM_NAMES = ("physical", "robot_contact", "self_contact", "stretch", "acceleration")


class UnsafeTrainingBatch(RuntimeError):
    """The independent trial stopped before applying a failed optimizer update."""


@dataclass
class EligibleEpisode:
    name: str
    episode: TrainingEpisode
    maximum_start: int


def stable_prefix(episode, horizon):
    solver = episode.sim.solver
    rest = solver.model.rest
    edges = solver.model.edges
    reference = (rest[edges[:, 0]] - rest[edges[:, 1]]).norm(dim=-1)
    frames = np.array(tuple(episode.state))
    positions, velocity, _ = zip(*episode.state.values())
    points = torch.stack(positions)
    speeds = torch.stack(velocity).norm(dim=-1).amax(1)
    length = (points[:, edges[:, 0]] - points[:, edges[:, 1]]).norm(dim=-1)
    ratio = length / reference.clamp_min(.001)
    # Screen gross damage while retaining physically recoverable contact and folding.
    bad = (~points.isfinite().all(dim=(1, 2)) | (speeds > 5.) |
           ((ratio > 2.4) & (length - reference > .010)).any(1) |
           (torch.quantile(ratio, .99, dim=1) > 1.65)).cpu().numpy()
    invalid = np.flatnonzero(bad)
    end = int(frames[max(0, invalid[0] - 1)]) if len(invalid) else int(frames[-1])
    maximum_start = min(end, len(episode.sim.controls)) - horizon
    return maximum_start, None if not len(invalid) else int(frames[invalid[0]])


def fill_pool(data, rows, model, horizon, rng, count, *, balance_geometry):
    pool, screened = [], []
    shuffled = [rows[index] for index in rng.permutation(len(rows))]
    if balance_geometry:
        square = [row for row in shuffled if str(row["asset"]).isdigit()]
        garment = [row for row in shuffled if not str(row["asset"]).isdigit()]
        order = [row for group in zip_longest(garment, square) for row in group if row is not None]
    else:
        order = shuffled
    for row in order:
        try:
            example = roll_in_episode(data, row, model, clean_contact_sampling=True)
        except RuntimeError as error:
            if not str(error).startswith("Nonfinite LiNE roll-in"):
                raise
            screened.append({"episode": row["name"], "nonfinite": True})
            continue
        maximum, first_bad = stable_prefix(example, horizon)
        if first_bad is not None:
            screened.append({"episode": row["name"], "first_unsafe_sample": first_bad})
        if maximum >= 0:
            pool.append(EligibleEpisode(row["name"], example, maximum))
        if len(pool) == count:
            break
    if not pool:
        raise UnsafeTrainingBatch(f"No usable {horizon}-step rollout in the selected training split")
    return pool, screened


def window_start(entry, horizon, rng):
    kind = rng.choice(("normal", "contact", "grasp"), p=(.50, .25, .25))
    event = entry.episode.contacts if kind == "contact" else entry.episode.events if kind == "grasp" else np.empty(0)
    starts = event - horizon // 2
    valid = starts[(starts >= 0) & (starts <= entry.maximum_start)]
    return int(rng.choice(valid)) if len(valid) else int(rng.integers(entry.maximum_start + 1))


def run_trial(args, key, base_path, stages, rows, validation_rows, updates, offset=0, learning_rate=None):
    run = args.output / key
    run.mkdir(parents=True, exist_ok=True)
    state_path = run / "resume.pt"
    resume = torch.load(state_path, map_location="cpu", weights_only=True) if state_path.is_file() else None
    if resume is not None and resume["run_signature"] != args.signature:
        raise ValueError(f"Training or audit configuration differs for {key}")
    total = updates * len(stages)
    if resume is not None and resume["step"] == total and (run / "validation.json").is_file() and (run / "candidate.pt").is_file():
        return json.loads((run / "validation.json").read_text(encoding="utf-8"))
    model = load_optimizer(state_path if resume is not None else base_path)
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    learning_rate = START_RATES.get(key, learning_rate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-6)
    params = sum(p.numel() for p in model.parameters())
    rng = np.random.default_rng(args.seed + offset)
    completed = resume["step"] if resume is not None else 0
    cumulative = resume["cumulative_loss"] if resume is not None else 0.
    rejected_total = resume["rejected"] if resume is not None else 0
    seen = set(resume["seen"]) if resume is not None else set()
    if resume is not None:
        optimizer.load_state_dict(resume["optimizer"])
        rng.bit_generator.state = resume["rng"]
    trim_previous_log(args.output / "train.jsonl", key, completed)
    report_status(args.output, "training", key, total, completed or None, params, "품질 검사를 통과한 롤인 준비")
    pool = []
    for step in range(completed + 1, total + 1):
        started = perf_counter()
        stage = stages[(step - 1) // updates]
        horizon = WINDOWS[stage - 1]
        if not pool or (step - 1) % updates == 0:
            pool, rejected_episodes = fill_pool(args.data, rows[stage], model, horizon, rng, args.pool,
                                                 balance_geometry=len(stages) > 1)
            atomic_json(run / f"roll-in-{step}.json", {"usable": [e.name for e in pool], "screened": rejected_episodes})
        optimizer.zero_grad(set_to_none=True)
        accepted = []
        rejected = []
        visited = set()
        for _ in range(args.accumulate * 4):
            example = pool[int(rng.integers(len(pool)))]
            start = window_start(example, horizon, rng)
            window_id = (example.name, start)
            if window_id in visited:
                continue
            visited.add(window_id)
            diagnostics = []
            target, perturbation = None, None
            if not accepted and args.repeatability_weight:
                with torch.no_grad():
                    _, _, target = differentiable_window(example.episode, model, start, horizon, False)
                perturbation = rng.normal(0., 5e-6, target.shape).astype(np.float32)
            loss, physical, final = differentiable_window(example.episode, model, start, horizon, True,
                                                          perturbation, diagnostics=diagnostics)
            if target is not None:
                free = ~example.episode.sim.controls[start + horizon - 1][0]
                loss = loss + args.repeatability_weight * args.accumulate * terminal_consistency(final, target, free)
            parts = torch.stack(diagnostics)
            values = torch.cat((torch.stack((loss.detach(), physical, parts[:, 0].amax())), parts.mean(0))).cpu().numpy()
            if not np.isfinite(values).all() or values[0] > RAW_LOSS_LIMIT or values[2] > PHYSICAL_LIMIT:
                rejected.append({"episode": example.name, "start": start, "loss": float(values[0]) if isfinite(values[0]) else None,
                                 "physical_peak": float(values[2]) if isfinite(values[2]) else None})
                continue
            (loss / args.accumulate).backward()
            accepted.append(values)
            seen.add(example.name)
            if len(accepted) == args.accumulate:
                break
        rejected_total += len(rejected)
        if rejected:
            atomic_json(run / f"rejected-{step}.json", rejected)
        if len(accepted) < args.accumulate:
            raise UnsafeTrainingBatch(f"Only {len(accepted)} valid windows for {key} update {step}; checkpoint preserved")
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), .5))
        if not isfinite(norm):
            raise UnsafeTrainingBatch(f"Nonfinite gradient for {key} update {step}; checkpoint preserved")
        optimizer.step()
        values = np.mean(accepted, axis=0).astype(float)
        cumulative += values[0]
        record = {"variant": key, "step": step, "stage": STAGES[stage - 1], "horizon": horizon,
                  "loss": values[0], "physical_loss": values[1], "cumulative_loss": cumulative,
                  "components": dict(zip(TERM_NAMES, values[3:])), "rejected": len(rejected),
                  "gradient_norm": norm, "seconds": perf_counter() - started}
        with (args.output / "train.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if state_path.is_file():
            # Keep a backup in case an interruption falls between the two atomic publications.
            pending = run / "resume-previous.tmp"
            copy2(state_path, pending)
            pending.replace(run / "resume-previous.pt")
        save_pt(state_path, base | {"network": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                                    "cumulative_loss": cumulative, "rng": rng.bit_generator.state, "seen": sorted(seen),
                                    "rejected": rejected_total, "run_signature": args.signature})
        report_status(args.output, "training", key, total, step, params, f"{STAGES[stage - 1]} · 학습 창 {args.accumulate}개 · 제외 누계 {rejected_total}개")
    save_pt(run / "candidate.pt", base | {"network": model.state_dict(), "training_steps": total})
    report_status(args.output, "validation", key, total, total, params, "분리한 로봇 조작의 전체 재생과 반복 편차 검사")
    result = validate(args.data, validation_rows, model, check_repeatability=True)
    report = {"score": validation_score(result), "steps": total, "validation": result, "learning_rate": learning_rate,
              "rejected": rejected_total, "seen": sorted(seen), "cumulative_loss": cumulative}
    atomic_json(run / "validation.json", report)
    return report


def try_trial(*args, **kwargs):
    try:
        return run_trial(*args, **kwargs)
    except UnsafeTrainingBatch as error:
        print(str(error), flush=True)
        return {"failure": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path, default=SOURCE)
    parser.add_argument("--stage-updates", type=int, default=4)
    parser.add_argument("--stages", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--pool", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1137)
    parser.add_argument("--repeatability-weight", type=float, default=.02)
    args = parser.parse_args()
    if min(args.stage_updates, args.accumulate, args.pool) < 1 or not isfinite(args.repeatability_weight) or args.repeatability_weight < 0:
        parser.error("Invalid training budget or repeatability weight")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    args.output.mkdir(parents=True, exist_ok=True)
    data_file = args.data / "dataset.json"
    dataset = json.loads(data_file.read_text(encoding="utf-8"))["episodes"]
    train = {stage: [r for r in dataset if r["stage"] == stage and r["split"] == "train"] for stage in range(1, 4)}
    val = {stage: [r for r in dataset if r["stage"] == stage and r["split"] == "validation"] for stage in range(1, 4)}
    stages = tuple(stage for stage in train if stage in args.stages and train[stage] and val[stage])
    if not stages:
        parser.error("No stage has both clean training and validation episodes")
    # Factor shape and motion into the fixed independent validation set before running any variant.
    validation = [row for stage in stages for row in (val[stage][0], val[stage][-1])]
    args.signature = {"source_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
                      "dataset_sha256": sha256(data_file.read_bytes()).hexdigest(), "stages": list(stages),
                      "validation": [r["name"] for r in validation], "stage_updates": args.stage_updates,
                      "accumulate": args.accumulate, "pool": args.pool, "seed": args.seed,
                      "repeatability_weight": args.repeatability_weight, "rates": START_RATES,
                      "physical_limit": PHYSICAL_LIMIT, "raw_loss_limit": RAW_LOSS_LIMIT}
    saved_search = args.output / "search.json"
    prior = json.loads(saved_search.read_text(encoding="utf-8")) if saved_search.is_file() else {}
    if prior and prior["config"] != args.signature:
        raise ValueError("Choose a new output folder for a changed stability search")
    if prior.get("selected") and (args.output / "selected.pt").is_file():
        print(f"The finished search selected {prior['selected']}", flush=True)
        return
    atomic_json(args.output / "config.json", args.signature)
    try:
        results = prior.get("results", {})
        if "baseline" not in results:
            report_status(args.output, "validation", "시작 체크포인트", args.stage_updates * len(stages), None, 29142,
                          "같은 독립 검증 장면에서 초기 모델 기준 측정")
            base = validate(args.data, validation, load_optimizer(args.checkpoint), check_repeatability=True)
            results["baseline"] = {"validation": base, "score": validation_score(base), "steps": 0}
        atomic_json(args.output / "search.json", {"config": args.signature, "results": results})
        for key in START_RATES:
            results[key] = try_trial(args, key, args.checkpoint, stages, train, validation, args.stage_updates)
            atomic_json(args.output / "search.json", {"config": args.signature, "results": results})
        trained = [key for key in START_RATES if "score" in results[key]]
        ranked = min(trained, key=lambda key: tuple(results[key]["score"])) if trained else None
        if ranked is not None:
            continuation = args.output / ranked / "candidate.pt"
            results["extended"] = try_trial(args, "extended", continuation, stages, train, validation,
                                            args.stage_updates, offset=1, learning_rate=START_RATES[ranked] * .5)
        selected = min((key for key in results if "score" in results[key]), key=lambda key: tuple(results[key]["score"]))
        weights = args.checkpoint if selected == "baseline" else args.output / selected / "candidate.pt"
        save_pt(args.output / "selected.pt", torch.load(weights, map_location="cpu", weights_only=True))
        report = {"config": args.signature, "results": results, "extended_from": ranked, "selected": selected,
                  "checkpoint_sha256": sha256((args.output / "selected.pt").read_bytes()).hexdigest()}
        atomic_json(args.output / "search.json", report)
        last = results[selected]["steps"]
        report_status(args.output, "evaluation", selected, args.stage_updates * len(stages), last, 29142,
                      "초기 가중치와 검증 점수를 비교해 보류 평가에 사용할 가중치 고정")
    except (RuntimeError, OSError, ValueError) as error:
        path = args.output / "status.json"
        status = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        atomic_json(path, status | {"phase": "error", "error": str(error)[:220]})
        raise


if __name__ == "__main__":
    main()
