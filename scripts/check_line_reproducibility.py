"""Compare fixed-input gradients and complete five-call LiNE replays."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from nedo_compact import load_optimizer
from train_line_v014c import atomic_json, configure_step, load_episode
from train_line_v015a import DATA
from train_nedo_startup import capture_rollout
from nedo.state import State

BASE = DATA.parents[2] / "line-v014c/stability/multi/selected.pt"


def compare(a, b):
    delta = np.linalg.norm(a.astype(np.float64) - b, axis=-1)
    changed = np.flatnonzero(delta.reshape(len(delta), -1).max(1) > 0)
    return {"first_different": int(changed[0]) if len(changed) else None,
            "max_mm": float(delta.max(initial=0) * 1000),
            "final_rmse_mm": float(np.sqrt(np.square(delta[-1]).mean()) * 1000)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case", default="sequential-fold-validation-00-00")
    parser.add_argument("--data", default=DATA, type=Path)
    parser.add_argument("--checkpoint", default=BASE, type=Path)
    parser.add_argument("--replays", default=2, type=int)
    parser.add_argument("--steps", default=0, type=int)
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument("--deterministic-torch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.deterministic_torch:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)
    row = next(r for r in json.loads((args.data / "dataset.json").read_text())["episodes"] if r["name"] == args.case)
    model = load_optimizer(args.checkpoint)
    model.deterministic_energy = args.ordered
    sim, _, _ = load_episode(args.data, row, model)
    solver = sim.solver
    _, control = configure_step(solver, sim.controls[0])
    state = State(solver.model.rest.clone(), torch.zeros_like(solver.model.rest))
    solver.prepare(state, control)
    gradients = []
    with torch.no_grad():
        for _ in range(30):
            gradients.append(solver.network_inputs(state, state.candidate)["gradient"].cpu().numpy().copy())
        inputs = solver.network_inputs(state, state.candidate)
        updates = [model(**inputs)[0].cpu().numpy().copy() for _ in range(30)]
    report = {"case": args.case, "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
              "ordered_energy": args.ordered, "deterministic_torch": args.deterministic_torch,
              "torch_version": torch.__version__, "calls_per_step": 5,
              "gradient_max_difference": float(np.max(np.abs(np.stack(gradients) - gradients[0]))),
              "gradient_peak": float(np.max(np.abs(gradients[0]))),
              "network_max_difference": float(np.max(np.abs(np.stack(updates) - updates[0]))), "replays": {}}
    print(json.dumps(report), flush=True)
    first_details = None
    report["first_step_differences"] = []
    for index in range(3):
        trial, _, _ = load_episode(args.data, row, model)
        local = trial.solver
        _, control = configure_step(local, trial.controls[0])
        state = State(local.model.rest.clone(), torch.zeros_like(local.model.rest))
        local.prepare(state, control)
        detail = {key: getattr(local.model, key).cpu().numpy().copy()
                  for key in ("vertex_mass", "dm_inverse", "face_area", "bending_weight")}
        detail.update({key: getattr(state.body_contact, key).cpu().numpy().copy()
                       for key in ("collision_points", "collision_normals", "collision_displacement")})
        with torch.no_grad():
            for iteration in range(5):
                gradient = local.network_inputs(state, state.candidate)["gradient"]
                detail[f"gradient_{iteration}"] = gradient.cpu().numpy().copy()
                local.accept(state, local.iterate(state, control, compute_energy=False))
                detail[f"candidate_{iteration}"] = state.candidate.cpu().numpy().copy()
        if first_details is None:
            first_details = detail
        difference = {key: float(np.abs(value - first_details[key]).max(initial=0)) for key, value in detail.items()}
        report["first_step_differences"].append(difference)
        print("first_step", index, difference, flush=True)
    first = None
    for captured in (False, True):
        for index in range(args.replays):
            sim, _, _ = load_episode(args.data, row, model)
            if args.steps:
                sim.controls = sim.controls[:args.steps]
            positions = capture_rollout(sim, model, 5, capture_update=captured)
            key = f"{'captured' if captured else 'eager'}-{index}"
            np.savez_compressed(args.output / f"{key}.npz", positions=positions)
            if first is None:
                first = positions
            report["replays"][key] = compare(first, positions)
            atomic_json(args.output / "summary.json", report)
            print(key, report["replays"][key], flush=True)


if __name__ == "__main__":
    main()
