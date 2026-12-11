"""Reproducible, teacher-free v0.14C shape/contact ablations with five neural calls."""

import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from shutil import copy2
from time import perf_counter, sleep

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import warp

from check_line_reproducibility import BASE, compare
from evaluate_line_v015b import deformed_rmse, geometry, inspect_trajectory
from nedo_compact import load_optimizer
from nedo.state import History
from train_line_v014c import (TrainingEpisode, atomic_json, differentiable_window, load_episode,
                             report_status, roll_in_episode, save_pt, trim_previous_log)
from train_line_v014c_stability import PHYSICAL_LIMIT, RAW_LOSS_LIMIT, stable_prefix
from train_line_v015a import DATA
from train_nedo_startup import capture_rollout

OUTPUT = DATA.parents[2] / "line-v014c-refinement"
VARIANTS = {"A": {"position_weight": .02, "contact_weights": (.20, .12), "robot_proposal_weight": 0.},
            "B": {"position_weight": 0., "contact_weights": (.40, .12), "robot_proposal_weight": .05},
            "AB": {"position_weight": .02, "contact_weights": (.40, .12), "robot_proposal_weight": .05}}


def cpu_states(episode):
    return {frame: [p.cpu(), v.cpu(), [h.last_gradient.cpu(), h.last_update.cpu(), h.log_scale.cpu()]]
            for frame, (p, v, h) in episode.state.items()}


def load_pool(args, rows, model, folder, block):
    path = folder / f"pool-{block:03d}.pt"
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        pool = []
        for item in saved:
            row = next(row for row in rows if row["name"] == item["name"])
            sim, cloth, _ = load_episode(DATA, row, model)
            state = {k: (p.cuda(), v.cuda(), History(*(t.cuda() for t in h))) for k, (p, v, h) in item["state"].items()}
            episode = TrainingEpisode(sim, cloth, state, np.array(item["events"]), np.array(item["contacts"]))
            pool.append((row, episode, np.array(item["starts"])))
        return pool
    pool, saved, coverage = [], [], []
    for stage in (1, 2, 3):
        candidates = [row for row in rows if row["stage"] == stage]
        row = candidates[block % len(candidates)]
        reference_path = args.output / "references" / f"{row['name']}.npz"
        deadline = perf_counter() + 3600
        while not reference_path.is_file():
            if perf_counter() > deadline:
                raise RuntimeError(f"Reference preparation did not finish: {row['name']}")
            sleep(10)
        episode = roll_in_episode(DATA, row, model, clean_contact_sampling=True)
        maximum, first_bad = stable_prefix(episode, args.horizon)
        with np.load(args.output / "references" / f"{row['name']}.npz") as ref:
            valid = ref["valid"]
        starts = np.arange(maximum + 1, dtype=int)
        shape_starts = np.array([start for start in starts if valid[start:start + args.horizon + 1].all()], dtype=int)
        coverage.append({"episode": row["name"], "eligible_windows": len(starts), "shape_windows": len(shape_starts), "first_unsafe": first_bad,
                         "earliest": int(starts.min()) if len(starts) else None,
                         "latest": int(starts.max()) if len(starts) else None,
                         "shape_earliest": int(shape_starts.min()) if len(shape_starts) else None,
                         "shape_latest": int(shape_starts.max()) if len(shape_starts) else None})
        if not len(starts):
            continue
        pool.append((row, episode, starts))
        saved.append({"name": row["name"], "state": cpu_states(episode), "events": episode.events.tolist(),
                      "contacts": episode.contacts.tolist(), "starts": starts.tolist()})
    atomic_json(folder / f"coverage-{block:03d}.json", coverage)
    if not pool:
        raise RuntimeError("No independently audited reference window survived the roll-in screen")
    save_pt(path, saved)
    return pool


def evaluate(args, key, checkpoint, rows, repeats=5, progress=None):
    folder = args.output / "validation" / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "summary.json"
    signature = {"sha256": sha256(checkpoint.read_bytes()).hexdigest(), "repeats": repeats,
                 "cases": [row["name"] for row in rows]}
    report = json.loads(path.read_text()) if path.is_file() else {"config": signature, "cases": {}}
    if report["config"] != signature:
        raise ValueError("Validation checkpoint or protocol changed")
    model = load_optimizer(checkpoint)
    for row in rows:
        name = row["name"]
        if name in report["cases"]:
            continue
        suffix = key.rsplit("-", 1)[-1]
        variant = key.rsplit("-", 1)[0] if suffix.isdigit() else key
        checkpoint_step = int(suffix) if suffix.isdigit() else None
        if progress is not None:
            progress(name)
        else:
            report_status(args.output, "validation", variant, args.updates, checkpoint_step, 29142, f"5회 반복·IPC·RMSE 검사 · {name}")
        inputs, robot = geometry(DATA, row)
        with np.load(args.output / "references" / f"{name}.npz") as ref:
            reference, valid = ref["positions"], ref["valid"]
        poses, differences, audits = None, [], []
        for index in range(repeats):
            sim, _, _ = load_episode(DATA, row, model)
            current = capture_rollout(sim, model, 5, capture_update=True)
            if poses is None:
                poses = current
                audits.append(inspect_trajectory(poses, inputs, robot))
            deviation = compare(poses, current)
            differences.append(deviation)
            if deviation["max_mm"]:
                audits.append(inspect_trajectory(current, inputs, robot))
        metric = deformed_rmse(poses, reference, inputs["masks"])
        free = ~inputs["masks"] & valid[:, None]
        squared = np.square(poses.astype(np.float64) - reference).sum(-1)
        metric["audited_rmse_mm"] = float(1000. * np.sqrt(squared[free].mean())) if free.any() else None
        metric["audited_frames"] = int(valid.sum())
        metric["reference_frames"] = len(valid)
        metric["final_reference_valid"] = bool(valid[-1])
        metric["full_reference_valid"] = bool(valid.all())
        metric.update({field: max(a[field] for a in audits) for field in audits[0]})
        metric["repeatability"] = differences
        metric["jitter_acceleration_rms_m_s2"] = float(np.sqrt(np.square(np.diff(poses.astype(np.float64), n=2, axis=0)).sum(-1).mean()) / np.diff(inputs["time_s"]).mean() ** 2)
        metric["metric_note"] = "Full-rollout RMSE is relative to VBD; only audited_rmse_mm excludes unconverged/contact-invalid reference frames. Acceleration RMS includes commanded motion."
        np.savez_compressed(folder / f"{name}.npz", positions=poses)
        report["cases"][name] = metric
        atomic_json(path, report)
        baseline_path = args.output / "validation/baseline/summary.json"
        if key != "baseline" and baseline_path.is_file():
            before = json.loads(baseline_path.read_text())["cases"]
            board = args.output / "rmse-validation"
            board.mkdir(exist_ok=True)
            atomic_json(board / "summary.json", {"trial": key, "cases": {
                scene: {"methods": {"before": before.get(scene), "line": value}}
                for scene, value in report["cases"].items()}})
        print("validation", key, name, {k: v for k, v in metric.items() if k not in ("repeatability", "metric_note")}, flush=True)
    return report["cases"]


def gate(cases, baseline):
    reasons = []
    for name, row in cases.items():
        old = baseline[name]
        fields = ["self_paths", "robot_paths", "self_poses"]
        if row["audited_rmse_mm"] is not None and old["audited_rmse_mm"] is not None:
            fields.append("audited_rmse_mm")
        else:
            reasons.append(f"{name}: no audited reference frames")
        if row["final_reference_valid"]:
            fields.append("final_mm")
        if row["full_reference_valid"]:
            fields.append("rollout_mm")
        for key in fields:
            if row[key] > old[key] + 1e-6:
                reasons.append(f"{name}: {key} {old[key]:.6g} -> {row[key]:.6g}")
        if row["grasp_peak_mm"] > .1 or max(d["max_mm"] for d in row["repeatability"]) > 1.:
            reasons.append(f"{name}: grasp/repeatability gate")
    return reasons


def train(args, variant, rate, rows, validation, baseline):
    key = f"{variant}-lr{rate:g}"
    folder = args.output / key
    folder.mkdir(parents=True, exist_ok=True)
    initial, resume = folder / "initial.pt", folder / "resume.pt"
    base = torch.load(args.output / "initial.pt", map_location="cpu", weights_only=True)
    base["robot_contact_response"] = "candidate-midpoint" if variant in ("B", "AB") else "committed"
    if not initial.is_file():
        save_pt(initial, base)
    model = load_optimizer(resume if resume.is_file() else initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-6)
    rng = np.random.default_rng(args.seed)
    completed, cumulative = 0, 0.
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        completed, cumulative = state["step"], state["cumulative_loss"]
    trim_previous_log(args.output / "train.jsonl", key, completed)
    validation_path = folder / "validation.json"
    validations = json.loads(validation_path.read_text()) if validation_path.is_file() else {}
    if completed and (completed % 12 == 0 or completed == args.updates):
        checkpoint = folder / f"step-{completed:04d}.pt"
        if not checkpoint.is_file():
            save_pt(checkpoint, base | {"network": model.state_dict(), "training_steps": completed})
        if str(completed) not in validations:
            result = evaluate(args, f"{key}-{completed:04d}", checkpoint, validation)
            validations[str(completed)] = {"cases": result, "regressions": gate(result, baseline)}
            atomic_json(validation_path, validations)
        if validations[str(completed)]["regressions"]:
            return validations
    pool, targets, target_masks, shape_starts, block_previous = [], {}, {}, {}, -1
    for step in range(completed + 1, args.updates + 1):
        started = perf_counter()
        block = (step - 1) // 12
        if block != block_previous:
            report_status(args.output, "training", key, args.updates, step - 1, 29142, "LiNE 자체 롤인과 검증된 물리 목표 결합")
            pool = load_pool(args, rows, model, folder, block)
            targets = {row["name"]: torch.as_tensor(np.load(args.output / "references" / f"{row['name']}.npz")["positions"], device="cuda") for row, _, _ in pool}
            target_masks = {row["name"]: np.load(args.output / "references" / f"{row['name']}.npz")["valid"] for row, _, _ in pool}
            shape_starts = {row["name"]: np.array([start for start in starts if target_masks[row["name"]][start:start + args.horizon + 1].all()], dtype=int)
                            for row, _, starts in pool}
            block_previous = block
        optimizer.zero_grad(set_to_none=True)
        accepted, rejected = [], []
        for attempt in range(args.accumulate * 8):
            row, episode, starts = pool[int(rng.integers(len(pool)))]
            kind = rng.choice(("normal", "contact", "grasp"), p=(.5, .25, .25))
            events = episode.contacts if kind == "contact" else episode.events if kind == "grasp" else np.array([])
            preferred = np.intersect1d(starts, events - args.horizon // 2)
            if kind == "normal":
                preferred = shape_starts[row["name"]]
            start = int(rng.choice(preferred if len(preferred) else starts))
            diagnostics = []
            calls = []
            hook = model.register_forward_hook(lambda *_: calls.append(torch.is_grad_enabled()))
            try:
                loss, physical, _ = differentiable_window(episode, model, start, args.horizon, True,
                    diagnostics=diagnostics, targets=targets[row["name"]] if variant in ("A", "AB") else None,
                    target_valid=target_masks[row["name"]],
                    **VARIANTS[variant])
            finally:
                hook.remove()
            if sum(calls) != 5 * args.horizon:
                raise RuntimeError(f"Training called the network {sum(calls)} times in {args.horizon} steps")
            terms = torch.stack(diagnostics)
            value, peak = float(loss.detach()), float(terms[:, 0].max())
            window = {"episode": row["name"], "start": start, "kind": kind,
                      "loss": value if isfinite(value) else None, "peak": peak if isfinite(peak) else None,
                      "shape_target_frames": (int((target_masks[row["name"]][start:start + args.horizon] &
                                                    target_masks[row["name"]][start + 1:start + args.horizon + 1]).sum())
                                               if variant in ("A", "AB") else 0)}
            if not isfinite(value) or not isfinite(peak) or value > RAW_LOSS_LIMIT or peak > PHYSICAL_LIMIT:
                rejected.append(window)
                continue
            (loss / args.accumulate).backward()
            accepted.append(window | {"terms": terms.mean(0).tolist()})
            if len(accepted) == args.accumulate:
                break
        if len(accepted) != args.accumulate:
            atomic_json(folder / f"rejected-{step}.json", rejected)
            raise RuntimeError(f"Insufficient safe windows at {key} update {step}")
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), .5))
        if not isfinite(norm):
            raise RuntimeError("Nonfinite gradient; the previous checkpoint is intact")
        optimizer.step()
        loss_value = float(np.mean([window["loss"] for window in accepted]))
        cumulative += loss_value
        state = base | {"network": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                        "cumulative_loss": cumulative, "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}
        if resume.is_file():
            copy2(resume, folder / "resume-previous.tmp")
            (folder / "resume-previous.tmp").replace(folder / "resume-previous.pt")
        save_pt(resume, state)
        record = {"variant": key, "step": step, "loss": loss_value, "cumulative_loss": cumulative,
                  "gradient_norm": norm, "seconds": perf_counter() - started, "windows": accepted,
                  "rejected": len(rejected), "rejected_windows": rejected, "calls_per_step": 5}
        with (args.output / "train.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        report_status(args.output, "training", key, args.updates, step, 29142, f"형상·로봇 접촉 미세조정 · 전체 평균 손실 {cumulative / step:.6g}")
        print(key, step, "loss", loss_value, "seconds", record["seconds"], flush=True)
        if step % 12 == 0 or step == args.updates:
            checkpoint = folder / f"step-{step:04d}.pt"
            save_pt(checkpoint, base | {"network": model.state_dict(), "training_steps": step})
            result = evaluate(args, f"{key}-{step:04d}", checkpoint, validation)
            validations[str(step)] = {"cases": result, "regressions": gate(result, baseline)}
            atomic_json(folder / "validation.json", validations)
            # Extend only a jointly non-regressing candidate beyond the initial pilot.
            if validations[str(step)]["regressions"]:
                break
    return json.loads((folder / "validation.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--updates", type=int, default=48)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1137)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=("A", "B"))
    parser.add_argument("--rates", nargs="+", type=float, default=(1e-6, 3e-7))
    args = parser.parse_args()
    if min(args.updates, args.horizon, args.accumulate) < 1 or any(not isfinite(rate) or rate <= 0 for rate in args.rates):
        parser.error("Positive update, rollout, accumulation and learning rate values are required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    from check_nedo_fold import ipc
    ipc.set_logger_level(ipc.LoggerLevel.error)
    replay = json.loads((args.output / "reproducibility.json").read_text())
    if len(replay) != 3 or any(row["max_difference_mm"] for row in replay.values()):
        raise ValueError("Complete the three-scene replay gate first")
    reference = json.loads((args.output / "references/manifest.json").read_text())
    metadata = reference["config"]
    rows = json.loads((DATA / "dataset.json").read_text())["episodes"]
    training = [row for row in rows if row["name"] in metadata["training"]]
    validation = [row for row in rows if row["name"] in metadata["selection"]]
    config = {"version": "v0.14C-refinement", "source_sha256": sha256(BASE.read_bytes()).hexdigest(),
              "parameters": 29142, "training": len(training), "validation": 6, "reference": metadata,
              "updates": args.updates, "horizon": args.horizon, "accumulate": args.accumulate, "seed": args.seed,
              "variants": args.variants, "rates": args.rates, "losses": VARIANTS,
              "calls_per_step": 5, "teacher_checkpoints": 0, "teacher_position_targets": 0,
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "warp": warp.__version__,
              "deterministic_energy": True, "matmul_precision": "highest", "cublas_workspace": ":4096:8"}
    config["shape_supervision_policy"] = "Only consecutive audited reference frames; physical/contact losses retain recoverable late rollout windows"
    path = args.output / "config.json"
    if path.is_file() and json.loads(path.read_text()) != json.loads(json.dumps(config)):
        raise ValueError("Refinement configuration changed; use a separate run directory")
    atomic_json(path, config)
    initial = args.output / "initial.pt"
    if not initial.is_file():
        save_pt(initial, torch.load(BASE, map_location="cpu", weights_only=True) | {"deterministic_energy": True})
    baseline = evaluate(args, "baseline", initial, validation)
    results = {"baseline": baseline, "trials": {}, "adopted": False}
    for variant in args.variants:
        for rate in args.rates:
            key = f"{variant}-lr{rate:g}"
            results["trials"][key] = train(args, variant, rate, training, validation, baseline)
            atomic_json(args.output / "search.json", results)
    completed_trials = {name: max(map(int, checkpoints)) for name, checkpoints in results["trials"].items()}
    last = next(reversed(completed_trials))
    report_status(args.output, "complete", last, completed_trials[last], completed_trials[last], 29142,
                  f"A/B {len(completed_trials)}조건 · 총 {sum(completed_trials.values())}업데이트 검증 완료 · 새 모델 채택 전 장면별 회귀 확인")


if __name__ == "__main__":
    main()
