"""Run fixed held-out cloth manipulations for a NeDO student checkpoint."""

import argparse
from collections import Counter
from functools import partial
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from build_nedo_contact_dataset import read_json, write_json
from check_nedo_fold import check
from nedo_contact_student import load_student
from run_nedo_fold import run
from run_nedo_multires import CONDITIONS
from run_nedo_student_fold import projector_for
from train_nedo_contact_student import OUTPUT


SUITE = {
    "diagonal_slide": {"title": "Diagonal fold and slide", "resolution": 17, "grips_cm": [[30, -7.5]],
                       "duration_s": 1.5},
    "delayed_twist": {"title": "Asynchronous two-point twist", "resolution": 25,
                      "grips_cm": [[30, -15], [30, 15]], "duration_s": 1.5},
    "reopen_refold": {"title": "Reopen and refold", "resolution": 21, "grips_cm": [[30, 6]],
                      "duration_s": 1.5},
}
SUITE_VERSION = 1
HOLD_S = 0.35
FILES = ("fold_trajectory.npz", "fold_dat_trace.npz", "fold_summary.json", "fold_ccd_summary.json")
ROUTES = ("proposal", "student", "teacher", "held")


def ease(t, lo, hi):
    u = min(max((t - lo) / (hi - lo), 0.0), 1.0)
    return u**3 * (10 - 15 * u + 6 * u * u)


def hard_targets(case, rest, grip, pinned, t, duration, final_gap):
    commands = rest[pinned].clone()
    rows = grip[pinned].nonzero().flatten().tolist()
    angles = []
    for k, row in enumerate(rows):
        radius = float(commands[row, 0])
        max_angle = math.pi - math.asin((final_gap + 0.002 * k) / radius)
        side = shift_x = lift = 0.0
        if case == "diagonal_slide":
            slide = ease(t, 1.08, duration)
            angle = max_angle * ease(t, 0, 1.12)
            side = 0.068 * ease(t, 0.42, 1.05) + 0.050 * slide
            shift_x = 0.056 * slide
            lift = 0.003 * math.sin(math.pi * slide)
        elif case == "delayed_twist":
            progress = ease(t, 0.23 * k, 1.13 + 0.31 * k)
            angle = max_angle * progress
            side = (1 - 2 * k) * (0.079 * math.sin(math.pi * progress) + 0.017 * progress)
        else:
            reopen = ease(t, 0.84, 1.11) - ease(t, 1.11, duration)
            angle = max_angle * ease(t, 0, 0.84) - math.radians(38) * reopen
            side = 0.038 * ease(t, 0.43, 0.82) - 0.102 * ease(t, 0.88, duration)
        commands[row, 0] = radius * math.cos(angle) + shift_x
        commands[row, 1] = radius * math.sin(angle) + lift
        commands[row, 2] += side
        angles.append(angle)
    return commands, sum(angles) / len(angles)


def indices(spec):
    axis = np.linspace(-30, 30, spec["resolution"])
    result = []
    for x, z in spec["grips_cm"]:
        i, j = (int(np.abs(axis - coord).argmin()) for coord in (x, z))
        if not np.allclose([axis[i], axis[j]], [x, z]):
            raise ValueError(f"Grip {(x, z)} misses mesh vertices")
        result.append(i * len(axis) + j)
    return result


def simulate(case, spec, folder, *, networks=None, checkpoint=None):
    manifest = folder / "hard_run.json"
    config = {"suite_version": SUITE_VERSION, "case": case, "spec": spec, "checkpoint_sha256": checkpoint}
    if manifest.is_file() and all((folder / name).is_file() for name in FILES):
        existing = read_json(manifest)
        if existing["config"] == config:
            return
        raise ValueError(f"Cached simulation has different settings in {folder}")
    settings = SimpleNamespace(**(CONDITIONS | {"device": "cuda", "resolution": spec["resolution"],
                                                "duration": spec["duration_s"], "hold": HOLD_S}))
    decisions = []
    factory = projector_for(networks, decisions) if networks is not None else None
    run(settings, folder, grip_vertex=indices(spec), target_fn=partial(hard_targets, case), projector_factory=factory)
    check(folder, label_candidates=False)
    metadata = {"config": config}
    if networks is not None:
        with np.load(folder / "fold_dat_trace.npz") as trace:
            frames = trace["frame"]
        if len(frames) != len(decisions):
            raise ValueError("Projection decisions do not match the saved rollout")
        counts = Counter(decisions)
        metadata["decisions"] = {route: counts[route] for route in ROUTES}
        metadata["decision_frames"] = {route: frames[np.array(decisions) == route].tolist() for route in ROUTES[1:]}
    write_json(manifest, metadata)


def compare(case, spec, gt, pred):
    with np.load(gt / "fold_trajectory.npz") as teacher, np.load(pred / "fold_trajectory.npz") as student:
        for key in ("time_s", "faces", "rest", "pin_targets"):
            np.testing.assert_array_equal(teacher[key], student[key])
        free = ~teacher["pinned"]
        diff = (student["positions"] - teacher["positions"])[:, free].astype(float)
        rmse = 1000 * np.sqrt(np.square(diff).sum(axis=-1).mean(axis=1))
    metrics = {"case": case, "spec": spec, "gt": str(gt), "pred": str(pred),
               "free_vertex_rmse_mm": {"mean": float(rmse.mean()), "max": float(rmse.max()), "end": float(rmse[-1])},
               "pred_projection": read_json(pred / "hard_run.json")}
    for name, folder in (("gt", gt), ("pred", pred)):
        ccd = read_json(folder / "fold_ccd_summary.json")
        info = read_json(folder / "fold_summary.json")
        metrics[f"{name}_ccd"] = {key: len(value) for key, value in ccd.items() if isinstance(value, list)}
        metrics[f"{name}_p95_step_ms"] = info["instrumented_loop_p95_ms_excluding_first_step"]
        metrics[f"{name}_final_pin_error_mm"] = info["final_max_pin_error_mm"]
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT / "contact_student.pt")
    parser.add_argument("--output", type=Path, default=OUTPUT / "hard-tests")
    parser.add_argument("--cases", nargs="+", choices=SUITE, default=list(SUITE))
    args = parser.parse_args()
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    run_output = args.output / "predictions" / digest[:12]
    run_output.mkdir(parents=True, exist_ok=True)
    networks = load_student(args.checkpoint, "cuda")
    manifest = run_output / "comparison.json"
    results = read_json(manifest)["cases"] if manifest.is_file() else {}
    print(f"Hard-test checkpoint: {digest[:12]}", flush=True)
    for case in args.cases:
        spec = SUITE[case]
        gt, pred = args.output / "ground-truth" / case, run_output / case
        simulate(case, spec, gt)
        simulate(case, spec, pred, networks=networks, checkpoint=digest)
        results[case] = compare(case, spec, gt, pred)
        write_json(manifest, {"checkpoint_sha256": digest, "suite_version": SUITE_VERSION, "cases": results})
        print(f"{case}: {results[case]['pred_projection']['decisions']}, RMSE {results[case]['free_vertex_rmse_mm']}",
              flush=True)


if __name__ == "__main__":
    main()
