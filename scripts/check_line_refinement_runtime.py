"""Verify force equivalence, five calls and training/inference contact parity."""

import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from check_line_reproducibility import BASE
from nedo_compact import load_optimizer
from nedo.energy.physical import Energy
from nedo.state import State
from train_line_refinement import OUTPUT
from train_line_v014c import (TrainingEpisode, atomic_json, configure_step, differentiable_window, load_episode)
from train_line_v015a import DATA
from train_nedo_startup import capture_rollout


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    rows = json.loads((DATA / "dataset.json").read_text())["episodes"]
    row = next(row for row in rows if row["name"] == "sequential-fold-validation-00-00")
    poses = np.load(OUTPUT / "repro-fold-full/captured-0.npz")["positions"]
    model = load_optimizer(BASE)
    model.deterministic_energy = True
    report = {"gradient": [], "parity": {}}
    sim, cloth, _ = load_episode(DATA, row, model)
    solver = sim.solver
    original = Energy(solver.model, solver.config)
    for frame in (0, 120, 300, 600, len(sim.controls) - 1):
        pos = torch.as_tensor(poses[frame], device="cuda")
        vel = (pos - torch.as_tensor(poses[max(frame - 1, 0)], device="cuda")) / solver.model.config.dt
        state = State(pos, vel)
        _, control = configure_step(solver, sim.controls[frame])
        solver.prepare(state, control)
        arguments = (state.candidate, state.inertial, state.positions, state.body_contact)
        pairs = state.collision_snapshot.contacts
        ordered = solver.energy.gradient(*arguments, cloth_pairs=pairs)
        old = original.gradient(*arguments, cloth_pairs=pairs)
        torch.testing.assert_close(ordered, old, rtol=1e-4, atol=2e-6)
        report["gradient"].append({"frame": frame, "absolute_max": float((ordered-old).abs().max()),
                                    "relative_norm": float((ordered-old).norm() / old.norm().clamp_min(1e-12)),
                                    "vt_pairs": pairs.vertex_ids.numel(), "ee_pairs": pairs.edge_a.numel()})
    for mode in ("committed", "candidate-midpoint"):
        model.robot_contact_response = mode
        sim, cloth, _ = load_episode(DATA, row, model)
        sim.controls = sim.controls[:8]
        counts = []
        hook = model.register_forward_hook(lambda *_: counts.append(1))
        inferred = capture_rollout(sim, model, 5, capture_update=False)
        hook.remove()
        assert len(counts) == 40, len(counts)
        rest = sim.solver.model.rest
        history = model.initial_history(rest[None])
        episode = TrainingEpisode(sim, cloth, {0: (rest.clone(), torch.zeros_like(rest), history)}, np.array([]), np.array([]))
        counts = []
        hook = model.register_forward_hook(lambda *_: counts.append(1))
        loss, _, final = differentiable_window(episode, model, 0, 8, True, robot_proposal_weight=.05)
        hook.remove()
        assert len(counts) == 40, len(counts)
        error = float((final.detach() - torch.as_tensor(inferred[-1], device="cuda")).norm(dim=-1).max() * 1000)
        torch.testing.assert_close(final.detach(), torch.as_tensor(inferred[-1], device="cuda"), rtol=0, atol=1e-6)
        loss.backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
        model.zero_grad(set_to_none=True)
        report["parity"][mode] = {"network_calls": len(counts), "steps": 8, "max_mm": error, "backward_finite": True}
    invalid = torch.full((9, *rest.shape), torch.nan, device="cuda")
    masked_loss, _, masked_final = differentiable_window(
        episode, model, 0, 8, True, robot_proposal_weight=.05, targets=invalid,
        target_valid=np.zeros(9, dtype=bool), position_weight=.02)
    torch.testing.assert_close(masked_loss.detach(), loss.detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(masked_final.detach(), final.detach(), rtol=0, atol=0)
    masked_loss.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    report["invalid_targets_excluded"] = True
    atomic_json(OUTPUT / "runtime-check.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
