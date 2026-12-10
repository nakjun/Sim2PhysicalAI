"""Compare cloth methods with common controls and a 60 Hz frame budget."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/nedo-endtoend/nedo15-mixed/v0.13"
OUT = Path(os.environ.get("LINE_BENCHMARK_OUTPUT", ROOT / "outputs/cloth-benchmark"))
ARCHIVE = Path(os.environ.get("LINE_BENCHMARK_ARCHIVE", RUN / "trained/evaluation"))
CHECKPOINT = Path(os.environ.get("LINE_BENCHMARK_CHECKPOINT", RUN / "selected.pt"))
ROBOT_COLLIDERS = Path(os.environ.get("LINE_BENCHMARK_ROBOT_COLLIDERS", ROOT / "outputs/nedo-robot-demo/colliders"))
sys.path.insert(0, str(ROOT / "scripts"))
from robot_cloth_contact import PANDA_CONTACT_STIFFNESS, load_colliders, refine_robot_controls

DEFAULT_CASES = ("square-21", "square-41", "square-61", "square-81", "square-101", "robot-tshirt", "robot-skirt")
CASES = DEFAULT_CASES + ("robot-square", "robot-dangle")
DEFAULT_METHODS = ("mss", "xpbd", "vbd", "nedo10", "line5")
SHARED_METHODS = ("vbd-shared5", "vbd-shared20")
METHODS = DEFAULT_METHODS + ("nedo5", "nedo20") + SHARED_METHODS
STEPS_PER_FRAME = 5
FRAME_BUDGET_MS = 1000 / 60
REPEATS = 3
REFINED_ROBOT_CONTACT = os.environ.get("LINE_BENCHMARK_REFINED_ROBOT_CONTACT", "true") == "true"


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def timed(operation):
    start = utc_timestamp()
    elapsed = operation()
    return elapsed, start, utc_timestamp()


def square_geometry(resolution):
    import torch

    from run_nedo_fold import sheet
    from run_nedo_hard_tests import HOLD_S, SUITE, hard_targets, indices

    spec = SUITE["reopen_refold"] | {"resolution": resolution}
    rest, faces, grip = sheet(resolution, side=.6)
    grip.zero_()
    grip[indices(spec)] = True
    pinned = (rest[:, 0] <= 0.) | grip
    duration = spec["duration_s"]
    ticks = np.arange(round((duration + HOLD_S) * 300) + 1) / 300
    rest_array, triangles = rest.numpy(), faces.numpy()
    targets = np.broadcast_to(rest_array, (len(ticks), len(rest), 3)).copy()
    targets[1:, pinned.numpy()] = torch.stack([
        hard_targets("reopen_refold", rest, grip, pinned, tick, duration, .002)[0] for tick in ticks[1:]
    ]).numpy()
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    return {"rest": rest_array, "faces": triangles, "edges": np.unique(np.sort(edges, axis=1), axis=0),
            "targets": targets, "time_s": ticks, "masks": np.broadcast_to(pinned.numpy(), targets.shape[:2]).copy()}


def scene(case):
    if case.startswith("square-"):
        return square_geometry(int(case.split("-")[1]))
    path = ROBOT_COLLIDERS / f"{case}.npz"
    if case == "robot-dangle":
        from benchmark_nedo_robot_compact import shared_controls
        from run_nedo_robot_dangle import SCENE

        reference, robot, _, targets, masks, active = shared_controls(SCENE, 4)
        data = {key: reference[key] for key in ("rest", "faces", "edges", "time_s", "grip_ids")}
        data.update(load_colliders(path, data["time_s"], robot["qpos"]), targets=targets, masks=masks)
        if REFINED_ROBOT_CONTACT:
            data["masks"], _, data["guide_report"] = refine_robot_controls(targets, masks, active, data)
            data["body_surface_contacts"] = True
        return data
    with np.load(ARCHIVE / case / "rollout.npz") as archived:
        data = {name: archived[name] for name in ("rest", "faces", "edges", "targets", "masks", "time_s")}
        data.update(load_colliders(path, data["time_s"], archived["qpos"]))
        if REFINED_ROBOT_CONTACT:
            sites = None
            if case == "robot-skirt":
                from run_nedo_robot_skirt import SCENE

                with np.load(SCENE / "skirt_reference.npz") as reference:
                    np.testing.assert_array_equal(data["rest"], reference["rest"])
                    sites = reference["top_grip"]
            data["masks"], _, data["guide_report"] = refine_robot_controls(
                data["targets"], data["masks"], archived["active_grasp"], data, grasp_sites=sites)
            data["body_surface_contacts"] = True
        return data


def newton_config(case, data, method):
    if method == "vbd":
        return 1, 5
    body_steps = 0
    if case.startswith("square-"):
        xpbd_steps = (int(case.split("-")[1]) - 1) // 5
    else:
        corners = data["rest"][data["faces"]]
        area = .5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        masses = np.zeros(len(data["rest"]))
        np.add.at(masses, data["faces"].ravel(), np.repeat(area * .2 / 3, 3))
        min_mass = masses[masses > 0].min()
        xpbd_steps = max(4, int(np.ceil(4 * np.sqrt(3e-5 / min_mass))))
        if "body_positions" in data:
            dt = data["time_s"][1] - data["time_s"][0]
            body_steps = int(np.ceil(dt * np.sqrt(PANDA_CONTACT_STIFFNESS / min_mass)))
    return (max(2 * xpbd_steps, body_steps), 1) if method == "mss" else (xpbd_steps, 5)


def run_newton(case, method, data):
    from newton_backend import replay
    substeps, iterations = newton_config(case, data, method)
    steps = len(data["time_s"]) - 1
    def run(count, capture=False):
        return replay(data, method, iterations, substeps, count, capture, steps_per_sample=STEPS_PER_FRAME)

    (warm_timing, warm_poses), warm_start, warm_end = timed(lambda: run(90, True))
    if is_diverged(warm_poses, data["rest"]):
        return [(warm_timing, warm_start, warm_end)], warm_poses, substeps, iterations, "warmup_diverged"
    runs = [timed(lambda: run(steps)[0]) for _ in range(REPEATS)]
    return runs, run(steps, True)[1], substeps, iterations, None


class FrameDelivery:
    def __init__(self, finish, synchronize):
        self.finish = finish
        self.synchronize = synchronize
        self.frames_ms = []
        self.steps = 0
        self.last_frame = perf_counter()

    def collects(self, frame, iteration):
        return False

    def finish_step(self, state):
        self.finish(state)
        self.steps += 1
        if self.steps % STEPS_PER_FRAME == 0:
            self.synchronize()
            now = perf_counter()
            self.frames_ms.append((now - self.last_frame) * 1000)
            self.last_frame = now


def run_neural(method, data):
    import torch
    from nedo_compact import FiveUpdateCloth, IterativeCloth, load_optimizer
    from train_nedo_startup import capture_rollout

    line = method == "line5"
    shared = method in SHARED_METHODS
    iterations = (int(method.removeprefix("vbd-shared")) if shared else
                  5 if line else int(method.removeprefix("nedo")))
    model = load_optimizer(CHECKPOINT) if line else None
    args = data["rest"], data["faces"], data["targets"], data["masks"]
    body = (data["body_positions"], data["body_faces"]) if "body_positions" in data else None
    colliders = {"body_motion": body, "body_surface_contacts": data.get("body_surface_contacts", False)}
    sim = (FiveUpdateCloth(*args, model, body_parts=data.get("body_parts"), **colliders) if line else
           IterativeCloth(*args, **colliders))
    if shared:
        from shared_vbd import attach_shared_vbd
        attach_shared_vbd(sim)
    controls = sim.controls

    def run():
        torch.cuda.synchronize()
        delivery = FrameDelivery(sim.solver.finish, torch.cuda.synchronize)
        sim.solver.finish = delivery.finish_step
        try:
            IterativeCloth.run(sim, model, iterations, dat=not line, capture=delivery, capture_update=not shared)
        finally:
            sim.solver.finish = delivery.finish
        return delivery.frames_ms

    sim.controls = controls[:90]
    run()
    sim.controls = controls
    runs = [timed(run) for _ in range(REPEATS)]
    poses = capture_rollout(sim, model, iterations, capture_update=not shared)
    return runs, poses, 1, iterations, None


def is_diverged(poses, rest):
    distance_limit = 10 * np.linalg.norm(np.ptp(rest, axis=0))
    return not np.isfinite(poses).all() or float(np.abs(poses - rest).max()) > distance_limit


def measure(case, method, data):
    stem = OUT / f"{case}--{method}"
    if stem.with_suffix(".json").exists():
        return
    started = perf_counter()
    started_at = utc_timestamp()
    try:
        result = run_newton(case, method, data) if method in ("mss", "xpbd", "vbd") else run_neural(method, data)
    except RuntimeError as error:
        if "nonfinite state" not in str(error):
            raise
        info = {"case": case, "method": method, "vertices": len(data["rest"]), "started_at_utc": started_at,
                "triangles": len(data["faces"]), "status": "diverged", "reason": str(error), "runs": []}
        write_json(stem.with_suffix(".json"), info)
        print(json.dumps(info), flush=True)
        return
    runs, poses, substeps, iterations, issue = result
    failed = is_diverged(poses, data["rest"])
    trials = []
    for elapsed, start_time, end_time in runs:
        elapsed = np.asarray(elapsed)
        trials.append({"frames": len(elapsed), "p95_ms": float(np.quantile(elapsed, .95)),
                       "rtf": float(len(elapsed) * FRAME_BUDGET_MS / elapsed.sum()),
                       "missed_deadlines": int((elapsed > FRAME_BUDGET_MS).sum()),
                       "started_at_utc": start_time, "ended_at_utc": end_time})
    info = {"case": case, "method": method, "vertices": len(data["rest"]), "triangles": len(data["faces"]),
            "substeps": substeps, "iterations_per_substep": iterations,
            "robot_contact_shapes": len(data["body_parts"]) if "body_parts" in data else 0,
            "robot_surface_contacts": data.get("body_surface_contacts", False),
            "status": "diverged" if failed else "completed", "reason": issue,
            "p95_ms": float(np.median([run["p95_ms"] for run in trials])),
            "rtf": float(np.median([run["rtf"] for run in trials])), "runs": trials,
            "realtime_all_runs": not failed and all(run["p95_ms"] <= FRAME_BUDGET_MS and run["rtf"] >= 1. for run in trials)}
    if "guide_report" in data:
        info["robot_guides"] = data["guide_report"]
    if not failed:
        np.savez(stem.with_suffix(".npz"), positions=poses, frame_ms=np.stack([run[0] for run in runs]))
    info["started_at_utc"] = started_at
    info["measurement_wall_s"] = perf_counter() - started
    write_json(stem.with_suffix(".json"), info)
    print(json.dumps(info), flush=True)


def write_json(path, value):
    pending = path.with_suffix(".tmp.json")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def input_manifest(cases, methods, metadata):
    sources = {}
    if "line5" in methods:
        sources["line_checkpoint"] = CHECKPOINT
    if any(method.startswith("nedo") or method in SHARED_METHODS for method in methods):
        from run_nedo_fold import WEIGHTS
        sources["nedo_checkpoint"] = WEIGHTS
    for case in cases:
        if case == "robot-dangle":
            from run_nedo_robot_dangle import SCENE

            sources[f"{case}_trace"] = SCENE / "robot_motion.npz"
            sources[f"{case}_cloth"] = SCENE / "suspension_reference.npz"
            sources[f"{case}_fixture"] = SCENE / "source_metrics.json"
            sources[f"{case}_colliders"] = ROBOT_COLLIDERS / f"{case}.npz"
        elif not case.startswith("square-"):
            sources[f"{case}_trace"] = ARCHIVE / case / "rollout.npz"
            sources[f"{case}_fixture"] = ARCHIVE / case / "metrics.json"
            sources[f"{case}_colliders"] = ROBOT_COLLIDERS / f"{case}.npz"
            if REFINED_ROBOT_CONTACT and case == "robot-skirt":
                from run_nedo_robot_skirt import SCENE

                sources["robot_skirt_grasp_sites"] = SCENE / "skirt_reference.npz"
    source_paths = (
        "scripts/run_cloth_benchmark.sh", "scripts/cloth_benchmark/runner.py",
        "scripts/cloth_benchmark/newton_backend.py", "scripts/cloth_benchmark/shared_vbd.py", "scripts/cloth_benchmark/audit.py",
        "scripts/nedo_compact.py", "scripts/train_nedo_startup.py", "scripts/run_nedo_fold.py",
        "scripts/run_nedo_hard_tests.py", "scripts/robot_cloth_contact.py", "scripts/run_nedo_robot_dangle.py",
    )
    code = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in source_paths}
    identities = {}
    for name, path in sources.items():
        with path.open("rb") as stream:
            digest = sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        identities[name] = {"path": str(path.resolve()), "sha256": digest.hexdigest()}
    return {"cases": cases, "methods": methods, "inputs": identities, "code_sha256": code, "physics_hz": 300, "output_hz": 60,
            "timing_repeats": REPEATS, "refined_robot_contact": REFINED_ROBOT_CONTACT, **metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=CASES, default=DEFAULT_CASES)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=DEFAULT_METHODS)
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.manifest:
        manifest = input_manifest(args.case, args.methods, {
            "repo_commit": os.environ.get("LINE_BENCHMARK_REPO_COMMIT"),
            "newton_commit": os.environ.get("LINE_BENCHMARK_NEWTON_COMMIT"),
            "gpu_and_driver": os.environ.get("LINE_BENCHMARK_GPU_INFO"),
            "shared_runtime": os.environ.get("LINE_BENCHMARK_SHARED_RUNTIME") == "true",
        })
        path = OUT / "manifest.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
            parser.error(f"{path} records different settings; choose a new output directory")
        if not path.exists() and any(OUT.glob("*--*.json")):
            parser.error(f"{OUT} contains results with no run manifest; choose a new output directory")
        write_json(path, manifest)
        return
    for case in args.case:
        data = scene(case)
        for method in args.methods:
            measure(case, method, data)


if __name__ == "__main__":
    main()
