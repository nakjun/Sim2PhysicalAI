"""Reproduce the selected LiNE weights on the three reserved robot sequences."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np

from line_validation_assets import file_digest
from line_v017_common import DATA, PRIOR, ROOT, atomic

OUT = ROOT / "outputs/line-v014c-confirmation"
COMPARISON = ROOT / "outputs/line-v014c-initialization"
MODES = {"A": "inertial", "B": "gravity", "C": "adaptive"}
STABLE = ROOT / "outputs/line-v014c/stability"
WEIGHTS = PRIOR / "initial.pt"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs():
    config = read(PRIOR / "references/manifest.json")["config"]
    names = config["confirmation"]
    assert len(set(names)) == 3 and not set(names).intersection(config["training"] + config["selection"])
    assert file_digest(DATA / "dataset.json") == config["dataset_sha256"]
    rows = {r["name"]: r for r in read(DATA / "dataset.json")["episodes"]}
    return [rows[name] for name in names]


def select():
    import torch
    from train_line_refinement import gate
    base = STABLE / "multi/selected.pt"
    digest = file_digest(base)
    for folder, key in [(STABLE, "lr-1e-6"), (STABLE / "multi", "baseline")]:
        ranking = read(folder / "search.json")
        assert ranking["selected"] == key and ranking["checkpoint_sha256"] == digest
    assert read(PRIOR / "config.json")["source_sha256"] == digest
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    assert state["deterministic_energy"] and state["physical_iterations"] == 5 and not state["dat"]
    for path in (base, STABLE / "lr-1e-6/candidate.pt"):
        network = torch.load(path, map_location="cpu", weights_only=True)["network"]
        assert network.keys() == state["network"].keys()
        assert all(torch.equal(network[k], state["network"][k]) for k in network)
    baseline = read(PRIOR / "validation/baseline/summary.json")
    assert baseline["config"]["sha256"] == file_digest(WEIGHTS)
    candidates = {}
    for path in sorted((PRIOR / "validation").glob("*/summary.json")):
        report = read(path)
        assert set(report["cases"]) == set(baseline["cases"])
        regressions = gate(report["cases"], baseline["cases"])
        candidates[path.parent.name] = {"regressions": regressions, "sha256": report["config"]["sha256"],
            "selection": {name: [row["audited_rmse_mm"], row["self_paths"], row["robot_paths"]]
                          for name, row in report["cases"].items()}}
    assert [key for key, row in candidates.items() if not row["regressions"]] == ["baseline"]
    return {"selected_sha256": digest, "deterministic_sha256": file_digest(WEIGHTS),
            "selection_columns": ["audited_rmse_mm", "self_paths", "robot_paths"], "candidates": candidates}


def set_initialization(sim, mode):
    solver = sim.solver
    assert solver.inertial_blend == 1 and not getattr(solver.network, "gravity_seed", False)
    solver.config = replace(solver.config, initialization=mode)


def replay(mode="inertial", out=OUT):
    import torch
    from nedo_compact import load_optimizer
    from train_line_v014c import load_episode
    from train_nedo_startup import capture_rollout
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    selection = select()
    model = load_optimizer(WEIGHTS)
    selection["parameters"] = sum(p.numel() for p in model.parameters())
    atomic(out / "selection.json", selection)
    for row in inputs():
        name = row["name"]
        print("Replaying", name, flush=True)
        sim, _, _ = load_episode(DATA, row, model)
        set_initialization(sim, mode)
        poses = capture_rollout(sim, model, 5, capture_update=True)
        sim, _, _ = load_episode(DATA, row, model)
        set_initialization(sim, mode)
        _, (repeat, records) = sim.run(model, trace=True, capture_update=True)
        assert np.array_equal(poses, repeat) and np.isfinite(poses).all()
        assert [(int(r[0]), int(r[1])) for r in records] == [
            (f, i) for f in range(1, len(poses)) for i in range(-1, 5)]
        np.savez(out / f"{name}.npz", positions=poses,
                 starts=np.stack([r[2] for r in records]), ends=np.stack([r[5] for r in records]))
        atomic(out / f"{name}-source.json", {"episode": file_digest(DATA / row["episode"]),
               "colliders": file_digest(DATA / row["colliders"]), "checkpoint": file_digest(WEIGHTS),
               "rollout": file_digest(out / f"{name}.npz"), "repeat_max_mm": 0., "initialization": mode,
               "frames": len(poses), "model_calls_per_step": 5, "dat": False})
        print(name, poses.shape, "exact repeat", flush=True)


def audit(mode="inertial", out=OUT):
    from evaluate_line_v015b import geometry, audit_reference, audit_robot_contact, audit_solver_updates, ipc
    ipc.set_logger_level(ipc.LoggerLevel.error)
    results = {}
    for row in inputs():
        name = row["name"]
        source = read(out / f"{name}-source.json")
        assert source.get("initialization", "inertial") == mode
        assert source["checkpoint"] == file_digest(WEIGHTS)
        assert source["rollout"] == file_digest(out / f"{name}.npz")
        for k in ("episode", "colliders"):
            assert source[k] == file_digest(DATA / row[k])
        cloth, robot = geometry(DATA, row)
        with np.load(out / f"{name}.npz") as data:
            pos, starts, ends = data["positions"], data["starts"], data["ends"]
        args = cloth["rest"], cloth["faces"], cloth["edges"]
        own = audit_reference(pos, *args)
        arm = audit_robot_contact(pos, args[1], args[2], robot, cloth["masks"])
        trace = [(i//6+1, i%6-1, a, None, b, b) for i, (a,b) in enumerate(zip(starts, ends))]
        internal = audit_solver_updates(trace, *args)
        path = PRIOR / "references" / f"{name}.npz"
        with np.load(path) as ref:
            valid = ref["valid"]
            cells = valid[:,None] & ~cloth["masks"]
            delta = pos[cells].astype(float) - ref["positions"][cells]
        grip = cloth["active_grasp"]
        error = np.linalg.norm((pos-cloth["targets"])[grip], axis=1)
        metrics = dict(source, vertices=len(pos[0]), reference_sha256=file_digest(path),
            valid_frames=int(valid.sum()), final_reference_valid=bool(valid[-1]),
            audited_rmse_mm=float(1000*np.sqrt((delta**2).sum(-1).mean())) if cells.any() else None,
            grip_peak_mm=float(error.max(initial=0)*1000), self_poses=len(own["pose_intersections_frames"]),
            self_paths=len(own["unsafe_committed_frame_segments"]), robot_poses=len(arm["penetrating_frames"]),
            robot_paths=len(arm["unsafe_frame_paths"]), internal_checked=len(trace),
            internal_unsafe=len(internal["unsafe_accepted_paths"]))
        atomic(out / f"{name}-audit.json", {"self": own, "robot": arm, "updates": internal})
        results[name] = metrics
        atomic(out / "summary.json", {"selection": read(out / "selection.json"), "cases": results})
        print(name, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["replay", "audit"])
    parser.add_argument("--variants", nargs="+", choices=MODES)
    args = parser.parse_args()
    for variant in args.variants or [None]:
        mode, out = (MODES[variant], COMPARISON / variant) if variant else ("inertial", OUT)
        print(args.action, mode, flush=True)
        {"replay": replay, "audit": audit}[args.action](mode, out)
