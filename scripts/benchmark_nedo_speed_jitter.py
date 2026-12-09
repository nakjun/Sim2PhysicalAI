"""Measure matched compact-cloth step latency and offline motion residuals."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import torch

from analyze_nedo_jitter import high_pass, rest_area_weights, rms
from benchmark_nedo_compact import HOLDOUT, PUBLIC, PUBLIC_TEST, make_case, rollout_quality, timing
from check_nedo_fold import ipc
from nedo_compact import OUTPUT, load_optimizer
from run_nedo_fold import WEIGHTS
from run_nedo_robot_four_layer import audit_reference, write_json
from train_nedo_startup import capture_rollout


DEFAULT_OUTPUT = OUTPUT / "startup-stability" / "speed-jitter"
CASES = HOLDOUT + PUBLIC_TEST
CUTOFFS_HZ = (15, 20, 30)
STARTUP_END_S = 1 / 3
PIN_MARGIN_S = .05
SETTLE_EXCLUSION_S = .05
END_TRIM_S = .02


def configuration(dataset, previous, checkpoint, baseline_five=False):
    label, count = ("baseline5", 5) if baseline_five else ("compact6", 6)
    weights = {"teacher10": WEIGHTS, label: previous, "compact5": checkpoint}
    models = {"teacher10": (None, 10, True), label: (load_optimizer(previous), count, True),
              "compact5": (load_optimizer(checkpoint), 5, True)}
    if models["compact5"][0].physical_iterations != 5:
        raise ValueError("Expected the checkpoint trained for five iterations")
    if baseline_five and models[label][0].physical_iterations != 5:
        raise ValueError("Expected a baseline checkpoint trained for five iterations")
    entries = {row["name"]: row for row in json.loads(dataset.read_text(encoding="utf-8"))["episodes"]
               if row.get("eligible")}
    metadata = {"gpu": torch.cuda.get_device_name(), "pytorch": str(torch.__version__), "cuda_build": torch.version.cuda,
                "python": platform.python_version(), "kernel": platform.release(),
                "dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
                "methods": {label: {"iterations": count, "sha256": sha256(weights[label].read_bytes()).hexdigest(),
                                    "parameters": (sum(p.numel() for p in model.parameters()) if model is not None
                                                   else sum(p.numel() for p in torch.load(weights[label], map_location="cpu",
                                                                                        weights_only=True)["network"].values()))}
                            for label, (model, count, _) in models.items()},
                "native_dat": True, "cuda_graph_neural_update": True}
    return models, entries, metadata


def measure_latency(models, entries, metadata, output, repeats, warmup_frames=None):
    report = metadata | {"repeats": repeats, "warmup_frames": warmup_frames, "cases": {}}
    for case in CASES:
        sim, geometry = make_case(case, entries)
        measurements = timing(sim, models, repeats, capture=True, recovery={}, warmup_frames=warmup_frames)
        report["cases"][case] = {"vertices": len(sim.rest), "steps": len(geometry["time_s"]) - 1,
                                 "methods": measurements}
        write_json(output / "timing.json", report)
        print(case, {label: round(result["p95_ms"], 3) for label, result in measurements.items()}, flush=True)


def evaluation_windows(geometry, *, startup_end_s=STARTUP_END_S):
    time = geometry["time_s"]
    if "phase_names" in geometry:
        phase = geometry["phase_names"][geometry["phase"]]
        end = float(time[np.flatnonzero(phase == "settle")[0]])
    else:
        end = geometry["spec"]["duration_s"]
    bounds = {"startup": (0., startup_end_s), "manipulation": (startup_end_s, end),
              "settling": (end + SETTLE_EXCLUSION_S, float(time[-1] - END_TRIM_S))}
    windows = {key: (time >= a - 1e-9) & (time < b - 1e-9) for key, (a, b) in bounds.items()}
    if not all(w.any() for w in windows.values()):
        raise ValueError("A comparison window contains no frames")
    return bounds, windows


def stable_free_area(rest, faces, masks, margin_frames):
    area = rest_area_weights(rest, faces, np.ones(len(rest), dtype=bool))
    frame = np.arange(len(masks))
    history = np.pad(np.cumsum(masks, axis=0, dtype=np.int32), ((1, 0), (0, 0)))
    lo, hi = np.maximum(frame - margin_frames, 0), np.minimum(frame + margin_frames + 1, len(masks))
    weights = (history[hi] == history[lo]) * area
    amount = weights.sum(axis=1, keepdims=True)
    if np.any(amount <= 0):
        raise ValueError("A frame lacks free cloth area for jitter measurement")
    return weights / amount


def spatial_rms(vectors, weights):
    return np.sqrt(np.einsum("tvc,tvc,tv->t", vectors, vectors, weights, optimize=True))


def motion_metrics(positions, windows, weights, sample_hz):
    mm = positions.astype(np.float64) * 1000
    by_cutoff = {}
    for hz in CUTOFFS_HZ:
        residual = spatial_rms(high_pass(mm, sample_hz, hz), weights)
        by_cutoff[str(hz)] = {k: {"rms_mm": rms(residual[window]),
                                   "p95_mm": float(np.quantile(residual[window], .95))}
                              for k, window in windows.items()}
    settling_speed = spatial_rms(np.diff(mm, axis=0) * sample_hz, weights[1:])[windows["settling"][1:]]
    return {"by_cutoff_hz": by_cutoff, "settling_speed_rms_mm_s": rms(settling_speed)}


def quality_metrics(positions, reference, sim, geometry, windows, weights, sample_hz):
    shape = spatial_rms((positions - reference).astype(np.float64) * 1000, weights)
    grasp = geometry["active_grasp"]
    grasp_error = np.linalg.norm(positions[grasp] - sim.targets[grasp], axis=-1) * 1000
    final_error = np.linalg.norm(positions[-1, sim.masks[-1]] - sim.targets[-1, sim.masks[-1]], axis=-1) * 1000
    return motion_metrics(positions, windows, weights, sample_hz) | {
        "shape_error_p95_mm": float(np.quantile(shape, .95)),
        "peak_active_grip_error_mm": float(grasp_error.max(initial=0)),
        "final_pin_error_mm": float(final_error.max(initial=0)),
    }


def summarize(runs):
    first = runs[0]
    if isinstance(first, dict):
        return {key: summarize([run[key] for run in runs]) for key in first}
    return {"median": float(np.median(runs)), "min": float(min(runs)), "max": float(max(runs))}


def measure_jitter(models, entries, metadata, output, repeats, audit_once=False):
    if audit_once:
        from benchmark_nedo_robot_compact import audit_solver_updates

        ipc.set_logger_level(ipc.LoggerLevel.error)
    report = metadata | {"repeats": repeats, "cutoffs_hz": CUTOFFS_HZ, "pin_margin_s": PIN_MARGIN_S, "cases": {}}
    for case in CASES:
        sim, geometry = make_case(case, entries)
        time = geometry["time_s"]
        dt = np.diff(time)
        if not np.allclose(dt, dt[0], atol=1e-10, rtol=1e-10):
            raise ValueError(f"Expected a uniform physical time grid in {case}")
        sample_hz = 1 / dt[0]
        bounds, windows = evaluation_windows(geometry)
        weights = stable_free_area(sim.rest, sim.faces, sim.masks, round(PIN_MARGIN_S * sample_hz))
        trials = {label: [] for label in models}
        for repeat in range(repeats):
            for label, (model, iterations, _) in models.items():
                audit = audit_once and repeat == 0 and label == "compact5"
                if audit:
                    _, (positions, trace) = sim.run(model, iterations, trace=True, capture_update=True)
                else:
                    positions = capture_rollout(sim, model, iterations, capture_update=True)
                if label == "teacher10":
                    reference = positions
                row = quality_metrics(positions, reference, sim, geometry, windows, weights, sample_hz)
                if "guide_reference" in geometry:
                    row["final_stack_match_ratio"] = rollout_quality(sim, geometry, positions, reference)["final_stack"]["match_ratio"]
                trials[label].append(row)
                if audit:
                    rest, faces, edges = sim.rest.astype(np.float64), sim.faces, sim.edges
                    paths = audit_reference(positions.astype(np.float64), rest, faces, edges)
                    accepted = audit_solver_updates(trace, rest, faces, edges)
                    del trace
        methods = {label: summarize(rows) | {"runs": rows} for label, rows in trials.items()}
        report["cases"][case] = {"sample_hz": float(sample_hz), "windows_s": bounds,
                                 "window_frames": {key: int(v.sum()) for key, v in windows.items()},
                                 "free_vertex_count_min": int((weights > 0).sum(axis=1).min()),
                                 "free_vertex_count_max": int((weights > 0).sum(axis=1).max()), "methods": methods}
        if audit_once:
            report["cases"][case]["candidate_ipc"] = paths | accepted
        write_json(output / "jitter.json", report)
        print(case, {label: round(row["by_cutoff_hz"]["20"]["manipulation"]["rms_mm"]["median"], 4)
                     for label, row in methods.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "jitter"))
    parser.add_argument("--dataset", type=Path, default=PUBLIC / "dataset.json")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--baseline-five", action="store_true", help="Compare the v0.10 five-update model instead of compact6")
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT / "startup-stability" / "trained5" / "student.pt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmup-frames", type=int)
    parser.add_argument("--audit-once", action="store_true", help="Independently audit one candidate trace per case")
    args = parser.parse_args()
    repeats = args.repeats if args.repeats is not None else (5 if args.phase == "timing" else 3)
    if repeats < 1 or (args.warmup_frames is not None and args.warmup_frames < 1):
        parser.error("The repeat count must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    previous = args.previous or (OUTPUT / "startup-stability" / "trained5" / "student.pt" if args.baseline_five
                                 else OUTPUT / "width48" / "student.pt")
    models, entries, metadata = configuration(args.dataset, previous, args.checkpoint, args.baseline_five)
    if args.phase == "timing":
        measure_latency(models, entries, metadata, args.output, repeats, args.warmup_frames)
    else:
        measure_jitter(models, entries, metadata, args.output, repeats, args.audit_once)


if __name__ == "__main__":
    main()
