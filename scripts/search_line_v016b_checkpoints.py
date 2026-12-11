"""Search saved native LiNE weights using the existing three selection episodes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

import torch

from check_nedo_fold import ipc
from evaluate_line_v015b import (CHECK_ITERATIONS, REFERENCE_ITERATIONS, RUN, SUBSTEPS,
                                joint_score, measure_line, prepare_case, validation_split)
from export_line_v014b_five import export_checkpoint
from nedo_compact import LEARNED_REFINEMENTS, load_optimizer
from train_line_v014c import atomic_json
from train_line_v015a import DATA
from train_line_v016 import BASE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-run", required=True, type=Path)
    parser.add_argument("--run", type=Path, default=RUN.with_name("line-v016b-checkpoint-search"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--extra-steps", type=int, nargs="+", default=[], help="Additional saved candidates to refine")
    parser.add_argument("--refine-radius", type=int, default=20000)
    parser.add_argument("--refine-stride", type=int, default=5000)
    parser.add_argument("--verify-top", type=int, default=0, help="Repeat the top candidates before final selection")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    steps = sorted(set(args.steps))
    if steps[0] <= 0 or args.refine_radius < 0 or args.refine_stride <= 0 or args.verify_top < 0 or args.repeats < 2:
        parser.error("Checkpoint steps and refinement stride must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    args.run.mkdir(parents=True, exist_ok=True)
    manifest = (args.data / "dataset.json").read_bytes()
    selection, _ = validation_split(json.loads(manifest)["episodes"])
    config = {"dataset_sha256": sha256(manifest).hexdigest(),
              "robot_training_manifest_sha256": sha256((args.native_run / "robot-data.json").read_bytes()).hexdigest(),
              "baseline_sha256": sha256(BASE.read_bytes()).hexdigest(),
              "selection_episodes": [row["name"] for row in selection], "calls_per_step": LEARNED_REFINEMENTS,
              "coarse_steps": steps, "refine_radius": args.refine_radius, "refine_stride": args.refine_stride,
              "reference": {"solver": "Newton VBD", "iterations": REFERENCE_ITERATIONS,
                            "check_iterations": CHECK_ITERATIONS, "substeps": SUBSTEPS},
              "ranking": "grasp failures, worst relative regression, mean relative regression, regressed metric count"}
    path = args.run / "search.json"
    report = json.loads(path.read_text()) if path.is_file() else {"config": config, "candidates": {}}
    if report["config"] != config:
        raise ValueError("The saved search uses different checkpoints, inputs or selection rules")
    extra_steps = sorted(set(report.get("extra_steps", []) + args.extra_steps))
    if any(step <= 0 or step > steps[-1] for step in extra_steps):
        parser.error("Additional candidates must be within the planned training range")
    report["extra_steps"] = extra_steps
    report.pop("complete", None)
    cached = RUN / "rmse-validation" / "summary.json"
    prior = json.loads(cached.read_text()) if cached.is_file() else {}
    cache_matches = (prior.get("config", {}).get("dataset_sha256") == config["dataset_sha256"] and
                     prior.get("reference") == config["reference"])
    args.reference_cache = cached.parent if cache_matches else None
    references = {}
    for row in selection:
        references[row["name"]], _ = prepare_case(args, row, args.run, "selection")
    if "baseline" not in report:
        model = load_optimizer(BASE)
        report["baseline"] = {row["name"]: measure_line(args.data, row, model, *references[row["name"]])
                              for row in selection}
        atomic_json(path, report)

    def evaluate_step(step):
        key = str(step)
        source = args.native_run / f"weights_{step:06d}.pt"
        while True:
            saved = json.loads((args.native_run / "checkpoint-status.json").read_text())
            if saved["step"] >= step:
                break
            atomic_json(args.run / "status.json", {"phase": "waiting", "step": step,
                                                   "completed": len(report["candidates"]),
                                                   "selected_step": report.get("selected_step")})
            sleep(15)
        digest = sha256(source.read_bytes()).hexdigest()
        if key in report["candidates"]:
            if report["candidates"][key]["source_sha256"] != digest:
                raise ValueError(f"Checkpoint {step} changed after evaluation")
            return
        atomic_json(args.run / "status.json", {"phase": "selection", "step": step,
                                               "completed": len(report["candidates"])})
        target = args.run / f"stage-{step:06d}.pt"
        export_checkpoint(source, target, step)
        model = load_optimizer(target)
        cases = {row["name"]: measure_line(args.data, row, model, *references[row["name"]])
                 for row in selection}
        grasp, count, worst, average = joint_score(cases.values(), report["baseline"].values())
        ranking = [grasp, worst, average, count]
        report["candidates"][key] = {"source_sha256": digest, "cases": cases, "score": ranking}
        report["selected_step"] = int(min(report["candidates"], key=lambda k: report["candidates"][k]["score"]))
        atomic_json(path, report)
        print(json.dumps({"step": step, "score": ranking, "best": report["selected_step"]}), flush=True)

    def refine(center):
        report.setdefault("refinement_centers", [])
        if center not in report["refinement_centers"]:
            report["refinement_centers"].append(center)
        refinements = range(max(1000, center - args.refine_radius),
                            min(steps[-1], center + args.refine_radius) + 1, args.refine_stride)
        for step in refinements:
            if (args.native_run / f"weights_{step:06d}.pt").is_file():
                evaluate_step(step)

    for step in steps:
        available = [s for s in steps if str(s) in report["candidates"]]
        if available and not (args.native_run / f"weights_{step:06d}.pt").is_file():
            refine(min(available, key=lambda s: report["candidates"][str(s)]["score"]))
            for extra_step in extra_steps:
                evaluate_step(extra_step)
        evaluate_step(step)
    refine(min(steps, key=lambda s: report["candidates"][str(s)]["score"]))
    for step in extra_steps:
        evaluate_step(step)
    chosen = int(min(report["candidates"], key=lambda k: report["candidates"][k]["score"]))
    verified_count = len(report.get("verification", {}).get("config", {}).get("finalists", []))
    if args.verify_top or verified_count:
        finalists = sorted(report["candidates"], key=lambda k: report["candidates"][k]["score"])[
            :args.verify_top or verified_count]
        spec = {"finalists": finalists, "repeats": args.repeats, "aggregation": "worst per scene and metric"}
        verification = report.setdefault("verification", {"config": spec, "runs": {}, "scores": {}})
        if verification["config"] != spec:
            raise ValueError("Repeat verification settings changed")
        for key in ["baseline", *finalists]:
            runs = verification["runs"].setdefault(key, [])
            while len(runs) < args.repeats:
                atomic_json(args.run / "status.json", {"phase": "repeat-validation", "candidate": key,
                                                       "repeat": len(runs) + 1,
                                                       "completed": len(report["candidates"])})
                model = load_optimizer(BASE if key == "baseline" else args.run / f"stage-{int(key):06d}.pt")
                runs.append({row["name"]: measure_line(args.data, row, model, *references[row["name"]])
                             for row in selection})
                atomic_json(path, report)
                print(json.dumps({"repeat_candidate": key, "repeat": len(runs), "cases": runs[-1]}), flush=True)
        worst = {}
        for key, runs in verification["runs"].items():
            worst[key] = {name: {metric: max(run[name][metric] for run in runs) for metric in runs[0][name]}
                          for name in runs[0]}
        for key in finalists:
            grasp, count, maximum, average = joint_score(worst[key].values(), worst["baseline"].values())
            verification["scores"][key] = [grasp, maximum, average, count]
        verification["worst"] = worst
        report["single_selected_step"] = chosen
        chosen = int(min(finalists, key=lambda k: verification["scores"][k]))
    report["selected_step"] = chosen
    export_checkpoint(args.native_run / f"weights_{chosen:06d}.pt", args.run / "selected.pt", chosen)
    report["complete"] = True
    atomic_json(path, report)
    atomic_json(args.run / "status.json", {"phase": "complete", "selected_step": chosen,
                                           "completed": len(report["candidates"])})
    print(f"Selected checkpoint {chosen} from {len(report['candidates'])} evaluated candidates", flush=True)


if __name__ == "__main__":
    main()
