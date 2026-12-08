"""Compare NeDO and one-pass Students on public garment validation and held-out folds."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from audit_cloth_pins import committed_guides
from build_public_double_folds import layer_check
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import archive, rollout
from nedo_endtoend import ClothStep
from run_nedo_robot_four_layer import audit_reference, write_json
from train_nedo_endtoend import ROOT
from train_public_cloth import DESTINATION, PUBLIC, START


CASES = ("diffcloth-flag-cross", "diffcloth-flag-offset", "vto-dress")


@torch.no_grad()
def time_teacher(data):
    from run_nedo_fold import make_fold_problem
    from nedo.state import Control, State

    dev = "cuda"
    rest = torch.as_tensor(data["rest"], dtype=torch.float32)
    faces = torch.as_tensor(data["faces"], dtype=torch.long)
    solver, _, _, _, _, _ = make_fold_problem(
        SimpleNamespace(device=dev, iterations=10, max_scale=0.0015),
        surface=(rest, faces, torch.as_tensor(data["pinned"][0].copy())),
    )
    solver.trace_enabled = False
    commands = torch.as_tensor(data["pin_targets"], dtype=torch.float32, device=dev)
    state = State(solver.model.rest.clone(), torch.zeros_like(solver.model.rest))
    empty = state.positions.new_empty((0, 3))
    timings, previous = [], None
    snapshots = [state.positions.cpu().numpy()]
    torch.cuda.synchronize()
    for frame, mask in enumerate(data["pinned"][1:], 1):
        begin = perf_counter()
        if not np.array_equal(mask, previous):
            previous = mask
            solver.model.pinned.copy_(torch.from_numpy(mask.copy()))
            solver.pin_indices = solver.model.pinned.nonzero().flatten()
            solver.has_pins = bool(solver.pin_indices.numel())
        control = Control(empty, empty, commands[frame, solver.pin_indices])
        solver.prepare(state, control)
        for _ in range(10):
            solver.accept(state, solver.iterate(state, control, compute_energy=False))
        solver.finish(state)
        torch.cuda.synchronize()
        timings.append((perf_counter() - begin) * 1000)
        snapshots.append(state.positions.cpu().numpy())
    return np.asarray(snapshots), np.asarray(timings)


def summarize(positions, data, timings, audit):
    error = np.square(positions - data["positions"]).sum(-1)
    free = ~data["pinned"]
    unsafe = audit["unsafe_committed_frame_segments"]
    pose = audit["pose_intersections_frames"]
    pins = np.linalg.norm(positions - data["pin_targets"], axis=-1)[data["pinned"]]
    summary = {"intersecting_poses": len(pose), "unsafe_frame_paths": len(unsafe),
               "free_rmse_mm": float(1000 * np.sqrt(error[free].mean())),
               "final_free_rmse_mm": float(1000 * np.sqrt(error[-1, free[-1]].mean())),
               "prescribed_pin_peak_error_mm": float(1000 * pins.max(initial=0)),
               "step_p50_ms": float(np.median(timings[12:])), "step_p95_ms": float(np.quantile(timings[12:], 0.95))}
    if "phase" in data:
        phase = data["phase"]
        summary["unsafe_by_phase"] = {str(label): int(np.count_nonzero(phase[unsafe] == n))
                                      for n, label in enumerate(data["phase_names"])}
        summary["final_stack"] = layer_check(data["rest"], data["faces"], data["guide_reference"][-1],
                                             positions[-1], True)
    return summary


def model_from(checkpoint):
    state = torch.load(checkpoint, map_location="cuda", weights_only=True)
    model = ClothStep(**state["config"]).cuda().eval()
    model.load_state_dict(state["model"])
    return model


def evaluate(entry, directory, models, cuda_graph=False, align_guides=False):
    data = archive(ROOT / entry["path"])
    data["pinned"] = np.broadcast_to(data["pinned"], data["positions"].shape[:2]).copy()
    aligned = align_guides and "phase" in data and "grip_ids" in data
    if aligned:
        data["pin_targets"] = committed_guides(data)
    folder = directory / entry["name"]
    folder.mkdir(parents=True, exist_ok=True)
    timed_teacher, teacher_ms = time_teacher(data)
    replay_delta = float(np.linalg.norm(timed_teacher - data["positions"], axis=-1).max() * 1000)
    reference_audit = audit_reference(data["positions"], data["rest"], data["faces"], data["edges"])
    summary = {"split": entry["split"], "reference_path": entry["path"], "vertices": len(data["rest"]),
               "virtual_guide_policy": "teacher_committed" if aligned else "nominal",
               "frames": len(data["positions"]), "teacher_timing_replay_max_error_mm": replay_delta,
               "gt": summarize(data["positions"], data, teacher_ms, reference_audit)}
    output = {"gt": data["positions"], "gt_timing_ms": teacher_ms}
    audits = {"gt": reference_audit}
    for name, model in models.items():
        pred, timing = rollout(model, data, data["pinned"], data["pin_targets"], robot=False,
                               device="cuda", floor=float(data["floor_m"]), cuda_graph=cuda_graph)
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite {name} rollout in {entry['name']}")
        audit = audit_reference(pred, data["rest"], data["faces"], data["edges"])
        output[name] = pred
        output[name + "_timing_ms"] = timing
        audits[name] = audit
        summary[name] = summarize(pred, data, timing, audit)
        summary[name]["p95_ratio_to_nedo10"] = summary[name]["step_p95_ms"] / summary["gt"]["step_p95_ms"]
        summary[name]["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    for key in ("rest", "faces", "time_s", "phase", "phase_names"):
        if key in data:
            output[key] = data[key]
    np.savez_compressed(folder / "comparison.npz", **output)
    write_json(folder / "ccd.json", audits)
    write_json(folder / "metrics.json", summary)
    print(entry["name"], json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PUBLIC / "dataset.json")
    parser.add_argument("--output", type=Path, default=DESTINATION / "comparison")
    parser.add_argument("--before", type=Path, default=START)
    parser.add_argument("--after", type=Path, default=DESTINATION / "student.pt")
    parser.add_argument("--cases", nargs="+", default=CASES)
    parser.add_argument("--cuda-graph", action="store_true", help="Capture the Student forward step on CUDA")
    parser.add_argument("--align-guides", action="store_true",
                        help="Replay audited teacher guide positions while preserving the original gripper commands")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    source = json.loads(args.dataset.read_text(encoding="utf-8"))["episodes"]
    eligible = {r["name"]: r for r in source if r.get("eligible") and r["split"] != "train"}
    if missing := set(args.cases) - eligible.keys():
        parser.error(f"Cases must be eligible and outside the training split: {sorted(missing)}")
    models = {"before": model_from(args.before), "after": model_from(args.after)}
    for case in args.cases:
        evaluate(eligible[case], args.output, models, args.cuda_graph, args.align_guides)
    summary = {case: json.loads((args.output / case / "metrics.json").read_text(encoding="utf-8")) for case in args.cases}
    write_json(args.output / "metrics.json", {"gpu": torch.cuda.get_device_name(), "warmup_steps_excluded": 12,
                                             "student_cuda_graph": args.cuda_graph,
                                             "virtual_guide_policy": "teacher_committed" if args.align_guides else "nominal",
                                             "before_checkpoint": str(args.before), "after_checkpoint": str(args.after),
                                             "cases": summary})


if __name__ == "__main__":
    main()
