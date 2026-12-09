"""Run held-out one-shot cloth rollouts and independently audit the output paths."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from build_nedo_endtoend import OUTPUT, ROOT
from nedo_endtoend import ClothGraph, ClothStep
from run_nedo_robot_demo import support_clearance
from run_nedo_robot_four_layer import OUTPUT as ROBOT, blend, probe_columns, stack_summary, write_json


HARD = ROOT / "outputs" / "nedo-contact-student" / "hard-tests" / "ground-truth"
BASELINE = ROOT / "outputs" / "nedo-acceleration" / "results.json"
DENSE = BASELINE.parent / "dense-holdout"
CASES = ("diagonal_slide", "delayed_twist", "reopen_refold", "sequential_robot_33", "stagger_and_sweep_41")


def archive(path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def control_data(case):
    if case == "sequential_robot_33":
        from run_nedo_four_layer_cloth import fixture_layout, robot_targets

        data = archive(ROBOT / "fixed10" / "fold_trajectory.npz")
        ref = archive(ROBOT / "fold_reference.npz")
        motion = archive(ROBOT / "robot_motion.npz")
        targets, actual = robot_targets(ref, motion)
        masks = np.array([np.logical_or.reduce(fixture_layout(data["rest"], data["grip_ids"], 4, t)) for t in data["time_s"]])
        metrics = json.loads((ROBOT / "timing" / "fixed10" / "cloth_metrics.json").read_text(encoding="utf-8"))
        return data, masks, targets, actual, -0.01, metrics["rollout_solve_p95_ms"]
    if case == "stagger_and_sweep_41":
        data = archive(DENSE / "traces" / case / "fixed10" / "fold_trajectory.npz")
        baseline = DENSE / "results.json"
    else:
        data = archive(HARD / case / "fold_trajectory.npz")
        baseline = BASELINE
    mask = data["pinned"]
    targets = np.zeros_like(data["positions"])
    targets[:, mask] = data["pin_targets"]
    old = json.loads(baseline.read_text(encoding="utf-8"))["cases"]["warm6"][case]
    return data, np.broadcast_to(mask, targets.shape[:2]).copy(), targets, None, -10.0, old["gt_timing"]["p95_ms"]


class CapturedClothRollout:
    """Replay the same one-pass Student step with fixed-shape CUDA buffers."""

    def __init__(self, model, initial, target, mask, cloth, dt, support):
        self.previous = initial[None].clone()
        self.current = initial[None].clone()
        self.target = target.clone()
        self.mask = mask.clone()
        device = initial.device
        stream = torch.cuda.current_stream(device)
        warmup = torch.cuda.Stream(device=device)
        warmup.wait_stream(stream)
        with torch.cuda.stream(warmup):
            for _ in range(3):
                model(self.previous, self.current, self.target, self.mask, cloth, dt, support)
        stream.wait_stream(warmup)
        self.step_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.step_graph):
            result, _ = model(self.previous, self.current, self.target, self.mask, cloth, dt, support)
            self.previous.copy_(self.current)
            self.current.copy_(result)
        self.previous.copy_(initial[None])
        self.current.copy_(initial[None])

    def step(self, target, mask):
        self.target.copy_(target)
        self.mask.copy_(mask)
        self.step_graph.replay()
        return self.current[0]


@torch.inference_mode()
def rollout(model, data, masks, commands, *, robot, device, floor, cuda_graph=False, collect_positions=True):
    rest, edges, time = (data[key] for key in ("rest", "edges", "time_s"))
    graph = ClothGraph.build(torch.as_tensor(rest, device=device, dtype=torch.float32),
                             torch.as_tensor(edges, device=device, dtype=torch.long),
                             torch.as_tensor(data["faces"], device=device, dtype=torch.long))
    target = torch.as_tensor(commands, dtype=torch.float32, device=device)
    pinned = torch.tensor(masks, dtype=torch.bool, device=device)
    dt = torch.tensor(float(np.median(np.diff(time))), device=device)
    support = torch.tensor(floor, device=device)
    previous = current = torch.as_tensor(data["positions"][0], device=device, dtype=torch.float32)
    captured = None
    if cuda_graph:
        captured = CapturedClothRollout(model, current, target[1:2], pinned[1:2], graph, dt, support)
    else:
        for _ in range(12):
            model(previous[None], current[None], target[1:2], pinned[1:2], graph, dt, support)
    if device == "cuda":
        torch.cuda.synchronize()
    output, timings = [current.cpu().numpy()] if collect_positions else None, []
    prior_mask = None
    offset = torch.zeros_like(current)
    began = 0.0
    for i, t in enumerate(time[1:], 1):
        start = perf_counter()
        command = target[i]
        if robot:
            if not np.array_equal(masks[i], prior_mask):
                prior_mask = masks[i]
                offset = current - target[i-1]
                began = time[i-1]
            command = command + offset * (1 - blend(t, began, began + 0.17))
        if captured is None:
            next_position, _ = model(previous[None], current[None], command[None], pinned[i:i+1], graph, dt, support)
            previous, current = current, next_position[0]
        else:
            current = captured.step(command[None], pinned[i:i+1])
        if device == "cuda":
            torch.cuda.synchronize()
        timings.append((perf_counter() - start) * 1000)
        if output is not None:
            output.append(current.cpu().numpy())
    return (np.asarray(output) if output is not None else None), np.asarray(timings)


def evaluate(output, checkpoint, cases, device, cuda_graph=False):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = ClothStep(**state["config"]).to(device).eval()
    model.load_state_dict(state["model"])
    for case in cases:
        reference, mask, targets, actual, floor, baseline = control_data(case)
        robot = actual is not None
        poses, milliseconds = rollout(model, reference, mask, targets, robot=robot, device=device, floor=floor,
                                      cuda_graph=cuda_graph)
        if not np.isfinite(poses).all():
            raise RuntimeError(f"{case} became non-finite in closed loop")
        path = output / "evaluation" / case
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path / "rollout.npz", positions=poses, rest=reference["rest"], faces=reference["faces"],
                            edges=reference["edges"], time_s=reference["time_s"], gt=reference["positions"], timing_ms=milliseconds)
        err = np.square(poses - reference["positions"]).sum(-1)
        p95_ms = float(np.quantile(milliseconds, 0.95))
        metrics = {"checkpoint_update": state["update"], "steps": len(milliseconds), "vertices": len(reference["rest"]),
                   "student_p50_ms": float(np.median(milliseconds)), "student_p95_ms": p95_ms,
                   "reference_nedo10_p95_ms_previously_measured": baseline,
                   "p95_ratio_to_previously_measured_nedo10": p95_ms / baseline if device == "cuda" else None,
                   "free_vertex_rollout_rmse_mm": float(1000 * np.sqrt(err[~mask].mean())),
                   "free_vertex_final_rmse_mm": float(1000 * np.sqrt(err[-1, ~mask[-1]].mean())),
                   "device": torch.cuda.get_device_name() if device == "cuda" else device,
                   "student_passes_per_step": 1, "runtime_projection": False, "cuda_graph": cuda_graph}
        if "fine_tune_updates" in state:
            metrics["fine_tune_updates"] = state["fine_tune_updates"]
        if robot:
            metrics["stack"] = stack_summary(poses[-1], reference["faces"], False)
            corners = metrics["stack"]["probe_corners_cloth_xz_m"]
            face_centers = reference["rest"][reference["faces"]].mean(axis=1)
            quadrant = 2 * (face_centers[:, 0] > 0) + (face_centers[:, 2] > 0)
            counts = [[len(column) for column in probe_columns(poses[-1], reference["faces"][quadrant == part], *corners)]
                      for part in range(4)]
            metrics["stack"]["probes_with_four_distinct_material_layers"] = int(np.all(np.asarray(counts) == 1, axis=0).sum())
            fixture = json.loads((ROBOT / "robot_metrics.json").read_text(encoding="utf-8"))
            metrics["table_clearance"] = support_clearance({"positions": poses}, fixture)
            active = reference["active_arm"]
            joint_error = np.linalg.norm(poses[:, reference["grip_ids"][:2]] - actual, axis=-1)
            metrics["grip_peak_error_mm"] = [1000 * float(joint_error[active == arm + 1, arm].max()) for arm in range(2)]
        write_json(path / "metrics.json", metrics)
        print(case, json.dumps(metrics), flush=True)


def audit(output, cases):
    from check_nedo_fold import ipc
    from run_nedo_robot_four_layer import audit_reference

    ipc.set_logger_level(ipc.LoggerLevel.error)
    summary = {}
    for case in cases:
        directory = output / "evaluation" / case
        rollout = archive(directory / "rollout.npz")
        fields = (rollout[k] for k in ("positions", "rest", "faces", "edges"))
        result = audit_reference(*fields)
        write_json(directory / "ccd.json", result)
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        metrics.update({"crossing_poses": len(result["pose_intersections_frames"]),
                        "unsafe_swept_steps": len(result["unsafe_committed_frame_segments"])})
        summary[case] = metrics
        print(case, "IPC", metrics["crossing_poses"], "poses /", metrics["unsafe_swept_steps"], "steps", flush=True)
    write_json(output / "evaluation.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cuda-graph", action="store_true", help="Capture each one-pass Student step on CUDA")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.cuda_graph and args.device != "cuda":
        parser.error("--cuda-graph requires --device cuda")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.audit_only:
        audit(args.output, args.cases)
    else:
        evaluate(args.output, args.checkpoint or args.output / "student.pt", args.cases, args.device, args.cuda_graph)


if __name__ == "__main__":
    main()
