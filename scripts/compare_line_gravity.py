"""Measure mass-weighted drops and verify recorded first iterates for the LiNE ablation."""

import argparse
import math

import numpy as np

from replay_line_v014c_confirmation import (
    COMPARISON, DATA, MODES, OUT, WEIGHTS, atomic, file_digest, inputs, read, set_initialization,
)

STEPS = 72


def drop(model, mode, rest, faces, start, velocity):
    import torch
    from nedo_compact import FiveUpdateCloth
    from nedo.state import State

    sim = FiveUpdateCloth(rest, faces, np.repeat(start[None], STEPS+1, axis=0),
                          np.zeros((STEPS+1, len(rest)), bool), model)
    set_initialization(sim, mode)
    solver = sim.solver
    solver.trace_enabled = False
    assert not solver.has_pins and solver.dat is None and solver.body_query is None
    cfg = solver.model.config
    physics = dict(dt=cfg.dt, gravity=cfg.gravity, damping_rate=cfg.damping_rate)
    w = solver.model.vertex_mass.double().cpu().numpy()
    w /= w.sum()
    state = State(torch.tensor(start, device="cuda"), torch.tensor(velocity, device="cuda"))
    speed = float(velocity[:, 1] @ w)
    distance = 0.
    reference, actual = [0.], [0.]
    for _, _, control in sim.controls:
        speed = math.exp(-cfg.damping_rate*cfg.dt)*speed - cfg.gravity*cfg.dt
        distance -= speed * cfg.dt
        reference.append(1000*distance)
        solver.prepare(state, control)
        for _ in range(5):
            solver.accept(state, solver.iterate(state, control, compute_energy=False))
        solver.finish(state)
        actual.append(float(1000*((start[:, 1]-state.positions[:, 1].cpu().numpy()) @ w)))
    assert len(actual) == STEPS+1 and np.isfinite(actual).all()
    return physics, w, dict(drop_mm=actual[-1], reference_mm=reference[-1],
        absolute_error_mm=abs(actual[-1]-reference[-1]),
        trajectory_rmse_mm=float(np.sqrt(np.mean(np.square(np.subtract(actual[1:], reference[1:]))))),
        trajectory_mm=actual, reference_trajectory_mm=reference)


def isolated():
    import torch
    from nedo_compact import load_optimizer
    from run_nedo_fold import sheet

    torch.set_num_threads(1)
    model = load_optimizer(WEIGHTS)
    flat, triangles, _ = sheet(9, .32)
    row = inputs()[0]
    name = row["name"]
    assert name.startswith("hang-release")
    source = read(OUT / f"{name}-source.json")
    assert file_digest(OUT / f"{name}.npz") == source["rollout"]
    assert source["checkpoint"] == file_digest(WEIGHTS) and source["episode"] == file_digest(DATA/row["episode"])
    with np.load(OUT / f"{name}.npz") as saved, np.load(DATA / row["episode"]) as cloth:
        pos, rest, faces = saved["positions"], cloth["rest"], cloth["faces"]
        t = int(np.flatnonzero(cloth["masks"].any(axis=1))[-1]+1)
        assert len(pos)-1-t == STEPS and t > 0
    result = {"source": source, "release_frame": t, "steps": STEPS, "isolated": {}}
    with torch.no_grad():
        for variant, mode in MODES.items():
            cfg, _, square = drop(model, mode, flat.numpy(), triangles.numpy(), flat.numpy(), np.zeros_like(flat.numpy()))
            v = (pos[t]-pos[t-1])/np.float32(cfg["dt"])
            physics, weights, shirt = drop(model, mode, rest, faces, pos[t], v)
            assert cfg == physics
            result["physics"] = cfg
            result["isolated"][variant] = {"square": square, "shirt": shirt}
            print(variant, [(item["drop_mm"], item["reference_mm"]) for item in (square, shirt)], flush=True)
    COMPARISON.mkdir(parents=True, exist_ok=True)
    np.save(COMPARISON / "shirt_weights.npy", weights)
    atomic(COMPARISON / "drops.json", result)


def verify(data, cloth, mode, dt, gravity, damping_rate):
    pos = data["positions"]
    ends = data["ends"].reshape(len(pos)-1, 6, *pos.shape[1:])
    np.testing.assert_array_equal(ends[:, -1], pos[1:])
    velocity = np.zeros_like(pos[:-1])
    velocity[1:] = np.diff(pos[:-1], axis=0)/np.float32(dt)
    expected = pos[:-1] + np.float32(dt*math.exp(-damping_rate*dt))*velocity
    if mode == "gravity":
        expected[:, :, 1] -= gravity*dt**2
    elif mode == "adaptive":
        expected[1:, :, 1] -= np.clip(-np.diff(velocity[:, :, 1], axis=0)*dt, 0., gravity*dt**2)
    pins = cloth["masks"][1:]
    expected[pins] = cloth["targets"][1:][pins]
    error = float(abs(ends[:, 0]-expected).max())
    assert error < 1e-6, (mode, error)
    return error * 1000


def stretch(pos, rest, edges):
    a, b = edges.T
    lengths = np.linalg.norm(rest[a]-rest[b], axis=-1)
    assert lengths.min() > 0
    return np.linalg.norm(pos[:, a]-pos[:, b], axis=-1)/lengths


def report():
    result = read(COMPARISON / "drops.json")
    weights = np.load(COMPARISON / "shirt_weights.npy")
    t = result["release_frame"]
    result["robot"] = {}
    for variant, mode in MODES.items():
        folder = COMPARISON / variant
        summary = read(folder / "summary.json")
        assert summary["selection"]["deterministic_sha256"] == file_digest(WEIGHTS)
        result["parameters"] = summary["selection"]["parameters"]
        cases = result["robot"][variant] = summary["cases"]
        for row in inputs():
            name = row["name"]
            metrics = cases[name]
            assert metrics["initialization"] == mode and not metrics["dat"] and metrics["model_calls_per_step"] == 5
            assert metrics["rollout"] == file_digest(folder / f"{name}.npz")
            for key in ("episode", "colliders", "reference_sha256", "checkpoint", "valid_frames"):
                assert metrics[key] == result["robot"]["A"][name][key]
            with np.load(folder / f"{name}.npz") as data, np.load(DATA / row["episode"]) as cloth:
                metrics["max_seed_error_mm"] = verify(data, cloth, mode, **result["physics"])
                pos = data["positions"]
                ratio = stretch(pos, cloth["rest"], cloth["edges"])
                metrics.update(edge_ratio_p99=float(np.quantile(ratio, .99)), edge_ratio_max=float(ratio.max()),
                               max_stretch_frame=int(ratio.max(axis=1).argmax()),
                               frames_over_2x=int((ratio.max(axis=1)>2).sum()))
                if variant == "A":
                    with np.load(OUT / f"{name}.npz") as earlier:
                        np.testing.assert_array_equal(pos, earlier["positions"])
                if name.startswith("hang-release"):
                    metrics["release_drop_mm"] = float(1000*((pos[t,:,1]-pos[-1,:,1]) @ weights))
                    metrics["last_gripped_edge_ratio_max"] = float(ratio[t-1].max())
                    metrics["release_velocity_y_m_s"] = float(
                        (pos[t,:,1]-pos[t-1,:,1]) @ weights / result["physics"]["dt"])
            print(variant, name, *(metrics[k] for k in ("audited_rmse_mm", "self_paths", "robot_paths")),
                  metrics.get("release_drop_mm", ""))
    atomic(COMPARISON / "comparison.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["isolated", "report"])
    {"isolated": isolated, "report": report}[parser.parse_args().action]()
