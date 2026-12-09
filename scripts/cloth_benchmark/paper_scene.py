"""Compare the solvers on the public NeDO two-layer garment scene."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import ipctk as ipc
import torch
import warp as wp
import yaml

from audit import audit_sample_steps
from runner import CHECKPOINT, ROOT, write_json
from run_nedo_fold import FoldTrace, WEIGHTS
from infer import reorder_scene, with_scene_constraints
from nedo_compact import CapturedUpdate
from nedo.config import inference_weights, load_checkpoint, load_config
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.scene import Scene
from nedo.solver.solver import Solver
from nedo.state import Control, State
from shared_vbd import attach_shared_vbd_solver


METHODS = ("nedo5", "vbd-shared5", "line5", "nedo20", "vbd-shared20")
CONFIG = ROOT / "nedo/examples/configs/two-layers.yaml"


class LiNE(FoldTrace, Solver):
    pass


def make_solver(method, scene, plan, config):
    line = method == "line5"
    shared = method.startswith("vbd-shared")
    iterations = 20 if method.endswith("20") else 5
    settings = replace(config.solver, iterations=iterations, cuda_graph=False, dat=not line)
    weights = (torch.load(CHECKPOINT, map_location="cpu", weights_only=True) if line else
               inference_weights(load_checkpoint(WEIGHTS)))
    net_args = weights["config"] if line else weights["config"]["network"]
    network = LearnedOptimizer(**net_args).to(scene.rest.device).eval()
    network.load_state_dict(weights["network"])
    model = ModelBuilder(scene.rest, scene.faces, pinned=scene.pin_mask,
                         stitches=(scene.stitch_indices, scene.stitch_ratios)).build(
        config.material, config.physics, filter_rings=settings.filter_rings)
    if line:
        solver = LiNE(model, network, settings, .0015, body_faces=scene.body_faces,
                      prescribe_pins=scene.prescribe_before_step)
        solver.trace_enabled = False
        solver.start_from_committed = True
        solver.inertial_blend = float(weights["inertial_blend"])
        solver.network_update = CapturedUpdate(solver.inference_network(), float(np.log(weights["minimum_step_m"])))
    else:
        solver = Solver(model, network, scene.body_faces, config=settings, prescribe_pins=scene.prescribe_before_step)
        if not shared:
            solver.network_update = CapturedUpdate(solver.inference_network())
    solver.energy = with_scene_constraints(solver.energy, scene, plan)
    if shared:
        attach_shared_vbd_solver(solver)
    return solver


@torch.no_grad()
def replay(scene, solver, count, *, record=False, sample_steps=()):
    state = State(scene.positions.clone(), scene.velocity.clone())
    dt = solver.model.config.dt
    previous = scene.body_at(0)
    frames = []
    poses = {0: state.positions.cpu().numpy()} if 0 in sample_steps else {}
    torch.cuda.synchronize()
    start = perf_counter()
    for step in range(1, count + 1):
        body = scene.body_at(step * dt)
        pins = scene.pins_at(step * dt) if solver.has_pins else None
        control = Control(previous, body, pins)
        solver.prepare(state, control)
        for _ in range(solver.config.iterations):
            solver.accept(state, solver.iterate(state, control, compute_energy=False))
        solver.finish(state)
        previous = body
        if step in sample_steps:
            poses[step] = state.positions.cpu().numpy()
        if record and step % 5 == 0:
            torch.cuda.synchronize()
            now = perf_counter()
            frames.append((now - start) * 1000)
            start = now
    torch.cuda.synchronize()
    if not torch.isfinite(state.positions).all():
        raise RuntimeError("The paper scene produced a nonfinite state")
    return state, previous, frames, poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Directory containing two-layers/garment.npz and body.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30, help="Physical steps to test, in groups of five")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS[:3])
    args = parser.parse_args()
    if args.steps < 5 or args.steps % 5:
        parser.error("--steps must be a positive multiple of five")
    plan = yaml.safe_load(CONFIG.read_text())
    base = load_config((CONFIG.parent / plan["base_config"]).resolve())
    config = replace(base, physics=replace(base.physics, **plan["physics"]),
                     material=replace(base.material, **plan["material"]), solver=replace(base.solver, **plan["solver"]))
    scene = Scene.from_dir(args.assets / "two-layers", "cuda")
    if float(scene.times[-1] - scene.times[0]) + 1e-7 < args.steps * config.physics.dt:
        parser.error("--steps exceeds the recorded body trajectory")
    if scene.stitch_indices.numel() or plan.get("attachment_stiffness"):
        parser.error("The shared comparison requires two-layer assets without active stitch or attachment terms")
    reorder_scene(scene)
    faces = scene.faces.cpu().numpy().astype(np.int32)
    sides = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.unique(np.sort(sides, axis=1), axis=0)
    collision_mesh = ipc.CollisionMesh(scene.rest.cpu().numpy(), edges, faces)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    sample = np.unique(np.r_[np.arange(0, args.steps, 15), args.steps])
    checked = set(np.r_[sample, sample[1:] - 1])
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"scene": "NeDO public two-layers", "vertices": len(scene.rest), "triangles": len(scene.faces),
              "steps": args.steps, "physics_dt": config.physics.dt,
              "gpu": torch.cuda.get_device_name(), "warp": wp.__version__, "methods": {}}
    for method in args.methods:
        solver = make_solver(method, scene, plan, config)
        replay(scene, solver, 5)
        _, _, timing, _ = replay(scene, solver, args.steps, record=True)
        state, body, _, poses = replay(scene, solver, args.steps, sample_steps=checked)
        planes = solver.body_query.query(state.positions, body)
        clearance = ((state.positions[:, None] - planes.collision_points) * planes.collision_normals).sum(-1)
        result = {"iterations": solver.config.iterations, "dat": solver.dat is not None,
                  "p95_frame_ms": float(np.quantile(timing, .95)), "mean_frame_ms": float(np.mean(timing)),
                  "final_body_plane_max_depth_mm": float((-clearance).clamp_min(0).max() * 1000),
                  "cloth_ipc": audit_sample_steps(collision_mesh, poses, sample)}
        np.savez(args.output / f"{method}-final.npz", positions=state.positions.cpu().numpy(),
                 faces=faces, body_positions=body.cpu().numpy(), body_faces=scene.body_faces.cpu().numpy())
        report["methods"][method] = result
        write_json(args.output / "summary.json", report)
        print(json.dumps({"method": method, **result}), flush=True)


if __name__ == "__main__":
    main()
