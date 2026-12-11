"""Compare LiNE and NeDO with a non-neural reference on held-out robot controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch
import warp

from benchmark_nedo_robot_compact import audit_solver_updates
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import archive
from nedo_compact import IterativeCloth, LEARNED_REFINEMENTS, load_optimizer
from robot_cloth_contact import audit_robot_contact
from run_nedo_fold import WEIGHTS
from run_nedo_robot_four_layer import audit_reference
from train_line_v014c import atomic_json, load_episode
from train_line_v015a import DATA, OUTPUT
from train_nedo_startup import capture_rollout


RUN = OUTPUT.with_name("line-v015b")
NATIVE_EVALUATION = OUTPUT.with_name("line-v016b-native-evaluation")
REFERENCE_ITERATIONS = 32
CHECK_ITERATIONS = 16
SUBSTEPS = 2
NEURAL_BASELINE_ITERATIONS = 10


def deformed_rmse(positions, reference, masks):
    if positions.shape != reference.shape or positions.shape[:2] != masks.shape:
        raise ValueError("RMSE requires matching vertex indices, masks and control timesteps")
    distance_sq = np.square(positions.astype(np.float64) - reference).sum(axis=-1)[1:]
    free = ~masks[1:]
    if not free[-1].any() or not np.isfinite(distance_sq).all():
        raise ValueError("RMSE requires finite poses with at least one free vertex in the final pose")
    return {"rollout_mm": float(1000. * np.sqrt(distance_sq[free].mean())),
            "final_mm": float(1000. * np.sqrt(distance_sq[-1, free[-1]].mean()))}


def geometry(data, row):
    cloth = archive(data / row["episode"])
    robot = archive(data / row["colliders"])
    np.testing.assert_array_equal(cloth["time_s"], robot["time_s"])
    faces = cloth["faces"]
    sides = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(sides, axis=1), axis=0)
    return cloth | {"edges": edges, "body_positions": robot["body_positions"], "body_faces": robot["body_faces"],
                    "body_surface_contacts": True}, robot


def save_reference(path, positions, coarse):
    pending = path.with_suffix(".tmp.npz")
    np.savez_compressed(pending, positions=positions, coarse=coarse)
    pending.replace(path)


def physical_reference(data, path):
    if path.is_file():
        saved = archive(path)
        return saved["positions"], saved["coarse"]
    from cloth_benchmark.newton_backend import replay

    steps = len(data["time_s"]) - 1
    _, positions = replay(data, "vbd", REFERENCE_ITERATIONS, SUBSTEPS, steps, capture=True)
    _, coarse = replay(data, "vbd", CHECK_ITERATIONS, SUBSTEPS, steps, capture=True)
    save_reference(path, positions, coarse)
    return positions, coarse


def inspect_trajectory(positions, inputs, robot):
    cloth = audit_reference(positions, inputs["rest"], inputs["faces"], inputs["edges"])
    contact = audit_robot_contact(positions, inputs["faces"], inputs["edges"], robot, inputs["masks"])
    pin_error = np.linalg.norm((positions - inputs["targets"])[inputs["active_grasp"]], axis=-1)
    return {"self_poses": len(cloth["pose_intersections_frames"]),
            "self_paths": len(cloth["unsafe_committed_frame_segments"]),
            "robot_paths": len(contact["unsafe_frame_paths"]),
            "grasp_peak_mm": float(pin_error.max(initial=0) * 1000)}


def measure_line(data, row, model, inputs, robot, reference, *, full=False):
    sim, _, _ = load_episode(data, row, model)
    result = measure(sim, model, LEARNED_REFINEMENTS, inputs, robot, reference)
    if full:
        _, (traced, updates) = sim.run(model, trace=True, capture_update=True)
        result["self_accepted_paths"] = len(audit_solver_updates(updates, sim.rest, sim.faces, sim.edges)
                                            ["unsafe_accepted_paths"])
        result["accepted_paths_checked"] = len(updates)
        result["traced_final_mm"] = deformed_rmse(traced, reference, sim.masks)["final_mm"]
    return result


def measure_timings(sim, model, iterations):
    controls = sim.controls
    sim.controls = controls[:60]
    sim.run(model, iterations, capture_update=True)
    sim.controls = controls
    samples, totals = [], []
    for _ in range(3):
        elapsed, _ = sim.run(model, iterations, capture_update=True)
        samples.append(float(np.quantile(elapsed, .95)))
        totals.append(float(elapsed.sum()))
    return {"p95_ms": float(np.median(samples)), "p95_ms_replays": samples, "total_ms_replays": totals}


def measure(sim, model, iterations, inputs, robot, reference):
    positions = capture_rollout(sim, model, iterations, capture_update=True)
    return deformed_rmse(positions, reference, sim.masks) | inspect_trajectory(positions, inputs, robot)


def nedo_baseline(inputs):
    motion = inputs["body_positions"], inputs["body_faces"]
    return IterativeCloth(*(inputs[key] for key in ("rest", "faces", "targets", "masks")),
                          body_motion=motion, body_surface_contacts=True)


def validation_split(rows):
    validation = [row for row in rows if row["split"] == "validation"]
    groups = [[row for row in validation if row["stage"] == stage] for stage in (1, 2, 3)]
    return [items[0] for items in groups], [items[-1] for items in groups]


def score(cases):
    return [sum(row["grasp_peak_mm"] > .1 for row in cases),
            sum(row["self_paths"] for row in cases),
            float(np.mean([row["rollout_mm"] for row in cases])),
            float(np.mean([row["final_mm"] for row in cases]))]


def joint_score(cases, baseline):
    metrics = ("rollout_mm", "final_mm", "self_paths", "robot_paths")
    values = np.array([np.mean([row[key] for row in cases]) for key in metrics])
    before = np.array([np.mean([row[key] for row in baseline]) for key in metrics])
    relative = (values - before) / np.maximum(before, 1.)
    return [sum(row["grasp_peak_mm"] > .1 for row in cases),
            int((relative > 0).sum()), float(max(relative)), float(relative.mean())]


def prepare_case(args, row, evaluation, split):
    name = row["name"]
    inputs, robot = geometry(args.data, row)
    local_path = evaluation / f"{name}-vbd.npz"
    reuse = args.reference_cache / local_path.name if args.reference_cache is not None else None
    reference, coarse = physical_reference(inputs, reuse if reuse is not None and reuse.is_file() else local_path)
    np.testing.assert_array_equal(reference[0], inputs["rest"].astype(reference.dtype))
    return (inputs, robot, reference), {"split": split, "vertices": row["vertices"], "steps": row["steps"],
            "vbd_resolution_difference": deformed_rmse(coarse, reference, inputs["masks"]),
            "vbd_audit": inspect_trajectory(reference, inputs, robot), "methods": {}}


def prepare_native_run(args):
    from export_line_v014b_five import export_checkpoint

    source = args.native_run
    metadata = json.loads((source / "checkpoint-status.json").read_text(encoding="utf-8"))
    steps = sorted(set(args.native_steps or (200000, 350000, 500000)))
    if not steps or steps[0] <= 0 or metadata["step"] < steps[-1]:
        raise ValueError("All requested native checkpoints must be saved before candidate selection")
    robot_manifest = (source / "robot-data.json").read_bytes()
    controls = (args.data / "dataset.json").read_bytes()
    rows = json.loads(controls)["episodes"]
    selection, _ = validation_split(rows)
    args.run.mkdir(parents=True, exist_ok=True)
    config = {"version": "v0.16B", "parameters": 29142, "updates": np.diff([0, *steps]).tolist(),
              "native_training_steps": metadata["step"],
              "dataset_sha256": sha256(controls).hexdigest(),
              "robot_training_manifest_sha256": sha256(robot_manifest).hexdigest(),
              "selection_episodes": [row["name"] for row in selection], "teacher_checkpoints": 0,
              "teacher_position_targets": 0, "calls_per_step": LEARNED_REFINEMENTS, "dat": False}
    path = args.run / "config.json"
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise ValueError("The output contains a different native evaluation")
    atomic_json(path, config)
    for step in steps:
        weights = source / f"weights_{step:06d}.pt"
        candidate = args.run / f"stage-{step:04d}.pt"
        if not candidate.is_file():
            export_checkpoint(weights, candidate, step)


def evaluate(args):
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    version = config["version"]
    if version not in ("v0.15B", "v0.16", "v0.16B") or config["teacher_position_targets"] or config["teacher_checkpoints"]:
        raise ValueError("This evaluation expects LiNE weights trained without NeDO supervision")
    joint = version.startswith("v0.16")
    manifest = args.data / "dataset.json"
    if sha256(manifest.read_bytes()).hexdigest() != config["dataset_sha256"]:
        raise ValueError("Training and validation dataset manifests differ")
    selection, confirmation = validation_split(json.loads(manifest.read_text(encoding="utf-8"))["episodes"])
    if [row["name"] for row in selection] != config["selection_episodes"]:
        raise ValueError("The checkpoint selection split has changed")
    steps = [int(step) for step in np.cumsum(config["updates"])]
    checkpoints = {step: args.run / f"stage-{step:04d}.pt" for step in steps}
    if not all(path.is_file() for path in checkpoints.values()):
        raise FileNotFoundError("All planned training milestones must be present before final validation")
    evaluation = args.run / "rmse-validation"
    evaluation.mkdir(parents=True, exist_ok=True)
    references = {}
    metadata = {"config": config, "reference": {"solver": "Newton VBD", "iterations": REFERENCE_ITERATIONS,
                "check_iterations": CHECK_ITERATIONS, "substeps": SUBSTEPS}, "gpu": torch.cuda.get_device_name(),
                "torch_version": torch.__version__, "warp_version": warp.__version__,
                "nedo10_sha256": sha256(WEIGHTS.read_bytes()).hexdigest(),
                "candidate_sha256": {str(step): sha256(checkpoint.read_bytes()).hexdigest()
                                     for step, checkpoint in checkpoints.items()}}
    args.reference_cache = None
    previous_summary = RUN / "rmse-validation" / "summary.json"
    if joint and previous_summary.is_file():
        previous_eval = json.loads(previous_summary.read_text(encoding="utf-8"))
        if (previous_eval["config"]["dataset_sha256"] == config["dataset_sha256"] and
                previous_eval["reference"] == metadata["reference"]):
            args.reference_cache = previous_summary.parent
    path = evaluation / "summary.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else metadata | {"selection": {}, "cases": {}}
    if any(report[key] != value for key, value in metadata.items()):
        raise ValueError("Existing evaluation artifacts use a different protocol or checkpoint")
    cases = report["cases"]
    baseline_path = args.run / "initial.pt"
    if joint:
        from train_line_v016 import BASE

        baseline_path = BASE
    before = load_optimizer(baseline_path)
    parameters = config.get("parameters", 30294 if joint else 29142)
    variant = "scratch-robot" if version == "v0.16B" else "joint" if joint else "scratch"

    def status(phase, activity):
        trained_steps = config.get("native_training_steps", steps[-1])
        atomic_json(args.run / "status.json", {"phase": phase, "variant": variant, "total": trained_steps,
                    "checkpoint": steps[-1], "parameters": parameters, "activity": [activity]})

    for row in selection:
        name = row["name"]
        status("validation", f"독립 VBD 기준 궤적 · {name}")
        references[name], details = prepare_case(args, row, evaluation, "selection")
        cases.setdefault(name, details)
        atomic_json(path, report)

    if joint and "selection_baseline" not in report:
        report["selection_baseline"] = {row["name"]: measure_line(args.data, row, before, *references[row["name"]])
                                        for row in selection}
        atomic_json(path, report)
    for step, checkpoint in checkpoints.items():
        if str(step) in report["selection"]:
            continue
        status("validation", f"{step} 업데이트 후보 · VBD 기준 RMSE 검증")
        model = load_optimizer(checkpoint)
        scores = {row["name"]: measure_line(args.data, row, model, *references[row["name"]])
                  for row in selection}
        ranking = joint_score(scores.values(), report["selection_baseline"].values()) if joint else score(scores.values())
        report["selection"][str(step)] = {"cases": scores, "score": ranking}
        atomic_json(path, report)
        print(f"Selection after {step} updates: {ranking}", flush=True)
    chosen = min(steps, key=lambda step: report["selection"][str(step)]["score"])
    report["selected_step"] = chosen
    report["checkpoint_sha256"] = sha256(checkpoints[chosen].read_bytes()).hexdigest()
    line = load_optimizer(checkpoints[chosen])
    for row in selection + confirmation:
        name = row["name"]
        if cases.get(name, {}).get("methods"):
            continue
        status("evaluation", f"LiNE 및 NeDO 10회 · 최종 비교 · {name}")
        started = perf_counter()
        if name in references:
            inputs, robot, reference = references[name]
        else:
            (inputs, robot, reference), cases[name] = prepare_case(args, row, evaluation, "confirmation")
        earlier = measure_line(args.data, row, before, inputs, robot, reference)
        current = measure_line(args.data, row, line, inputs, robot, reference, full=True)
        baseline = measure(nedo_baseline(inputs), None, NEURAL_BASELINE_ITERATIONS, inputs, robot, reference)
        cases[name]["methods"] = {"before": earlier, "line": current, "nedo10": baseline}
        cases[name]["meets_nedo_rmse"] = all(current[key] <= baseline[key] for key in ("rollout_mm", "final_mm"))
        if joint:
            cases[name]["meets_joint_baseline"] = all(current[key] <= earlier[key] for key in (
                "rollout_mm", "final_mm", "self_paths", "robot_paths"))
        atomic_json(path, report)
        print(f"{name}: LiNE {current['rollout_mm']:.2f} mm, NeDO {baseline['rollout_mm']:.2f} mm "
              f"({perf_counter() - started:.0f} seconds)", flush=True)
    report["passes"] = {split: sum(row["meets_nedo_rmse"] for row in cases.values() if row["split"] == split)
                        for split in ("selection", "confirmation")}
    report["quality_complete"] = True
    atomic_json(path, report)
    if args.quality_only:
        status("validation", "독립 품질 계측 완료 · 단독 GPU 지연시간 계측 대기")
        return
    def training_is_active():
        for folder in ("line-v016", "line-v016b"):
            other_run = RUN.with_name(folder)
            if other_run.resolve() == args.run.resolve():
                continue
            try:
                pid = json.loads((other_run / "training-pid.json").read_text(encoding="utf-8"))["pid"]
            except (OSError, ValueError):
                continue
            if Path(f"/proc/{pid}").exists():
                return True
        return False

    while training_is_active():
        status("validation", "품질 계측 완료 · 다른 학습 종료 뒤 지연시간 측정")
        sleep(15)
    for row in selection + confirmation:
        name = row["name"]
        methods = cases[name]["methods"]
        if "p95_ms" in methods["line"] and "p95_ms" in methods["nedo10"]:
            continue
        status("evaluation", f"단독 GPU 스텝 지연시간 · {name}")
        inputs, _ = geometry(args.data, row)
        sim, _, _ = load_episode(args.data, row, line)
        methods["line"].update(measure_timings(sim, line, LEARNED_REFINEMENTS))
        methods["nedo10"].update(measure_timings(nedo_baseline(inputs), None, NEURAL_BASELINE_ITERATIONS))
        atomic_json(path, report)
    status("complete", f"학습 {config.get('native_training_steps', steps[-1])}회 · 검증 후보 {chosen}회")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--quality-only", action="store_true", help="Skip GPU timing while training is running")
    parser.add_argument("--native-run", type=Path, help="Select among 200k, 350k and 500k native LiNE checkpoints")
    parser.add_argument("--native-steps", type=int, nargs="+", help="Explicit saved native checkpoints to evaluate")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    if args.run is None:
        args.run = NATIVE_EVALUATION if args.native_run else RUN
    if args.native_run:
        prepare_native_run(args)
    evaluate(args)


if __name__ == "__main__":
    main()
