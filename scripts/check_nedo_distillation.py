"""CPU feasibility probe for one-iteration NeDO distillation on procedural cloth."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType

import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "nedo" / "nedo"
CHECKPOINT = SOURCE.parent / "checkpoints" / "2026-12-05.pt"

# Import upstream PyTorch modules without initializing the CUDA-only solver.
for name in ("", ".nn", ".collision"):
    package = ModuleType("nedo" + name)
    package.__path__ = [str(SOURCE / name.lstrip("."))]
    sys.modules[package.__name__] = package

from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.state import History


class ClothPatch:
    def __init__(self, resolution, side=0.4, *, flip_diagonals=False):
        axis = torch.linspace(-0.5, 0.5, resolution)
        u, v = torch.meshgrid(axis, axis, indexing="ij")
        self.coordinates = torch.stack((u.flatten(), v.flatten()), dim=-1)
        rest = side * torch.stack((u, torch.zeros_like(u), v), dim=-1).reshape(-1, 3)
        ids = torch.arange(len(rest)).reshape(resolution, resolution)
        a, b = ids[:-1, :-1].flatten(), ids[1:, :-1].flatten()
        c, d = ids[:-1, 1:].flatten(), ids[1:, 1:].flatten()
        triangles = ((a, c, b), (b, c, d)) if flip_diagonals else ((a, c, d), (a, d, b))
        faces = torch.cat([torch.stack(triangle, dim=1) for triangle in triangles])
        pinned = torch.zeros(len(rest), dtype=torch.bool)
        pinned[ids[0]] = True
        self.model = ModelBuilder(rest, faces, pinned=pinned).build()
        loops = torch.arange(len(rest)).expand(2, -1)
        edges = self.model.edges.T
        self.edges = torch.cat((edges, edges.flip(0), loops), dim=1)
        self.graphs = {}

    def graph(self, batch):
        if batch not in self.graphs:
            count = len(self.model.rest)
            offsets = torch.arange(batch) * count
            edges = self.edges[:, None, :] + offsets[None, :, None]
            self.graphs[batch] = MeshGraph.build(edges.flatten(1), count * batch)
        return self.graphs[batch]

    def initial_state(self, count, seed):
        rng = torch.Generator().manual_seed(seed)
        u, v = self.coordinates.T
        basis = torch.stack([(u + 0.5) * torch.sin(math.pi * (i * u + j * v))
                             for i, j in ((1, 0), (0, 1), (1, 1), (2, -1), (3, 2))])
        displacement = basis.T @ torch.randn(count, len(basis), 3, generator=rng)
        displacement = displacement * torch.tensor([0.002, 0.012, 0.002])
        velocity = 0.07 * (basis.T @ torch.randn(count, len(basis), 3, generator=rng))
        return self.model.rest + displacement, velocity

    def potential(self, positions, inertial):
        # Contact-free PyTorch form of the terms in upstream energy/kernels.py.
        model = self.model
        mass = model.vertex_mass
        inertia = (0.5 / model.config.dt**2) * ((positions - inertial).square().sum(-1) * mass)
        gravity = model.config.gravity * mass * positions[..., 1]

        a, b, c = positions[:, model.faces].unbind(dim=2)
        f0, f1 = (torch.stack((b - a, c - a), dim=-1) @ model.dm_inverse).unbind(dim=-1)
        invariant = f0.square().sum(-1) + f1.square().sum(-1)
        determinant = torch.linalg.cross(f0, f1).square().sum(-1)
        ratio = determinant.clamp_min(1e-20).sqrt()
        mu = model.material.tri_ke
        bulk = model.material.tri_ka + mu
        density = 0.5 * mu * (invariant - 2 * ratio) + 0.5 * bulk * (ratio - 1).square()
        slope = (bulk * (1e-10 - 1) - mu) / 2e-10
        stretch = model.face_area * (density + slope * (determinant - 1e-20).clamp_max(0))

        a, b, c, d = positions[:, model.bending_indices].unbind(dim=2)
        vectors = (torch.linalg.cross(c - a, d - a), torch.linalg.cross(d - b, c - b), d - c)
        lengths = [vector.norm(dim=-1, keepdim=True) for vector in vectors]
        first, second, tangent = [vector / length.clamp_min(1e-6)
                                  for vector, length in zip(vectors, lengths)]
        valid = torch.cat(lengths, dim=-1).amin(dim=-1) >= 1e-6
        sine = (torch.linalg.cross(first, second) * tangent).sum(-1)
        cosine = (first * second).sum(-1)
        angle = torch.atan2(sine.masked_fill(~valid, 0), cosine.masked_fill(~valid, 1))
        bending = 0.5 * model.bending_weight * angle.square()
        return (inertia + gravity).sum(-1) + stretch.sum(-1) + bending.sum(-1)

    def gradient(self, candidate, inertial):
        with torch.enable_grad():
            candidate = candidate.detach().requires_grad_(True)
            return torch.autograd.grad(self.potential(candidate, inertial).sum(), candidate)[0]

    def constrain(self, candidate):
        return torch.where(self.model.pinned[:, None], self.model.rest, candidate)


@torch.no_grad()
def solve(network, patch, positions, velocity, previous_velocity, history, iterations, samples=None):
    dt = patch.model.config.dt
    inertial = positions + dt * velocity
    candidate = inertial.clone()
    candidate[..., 1] -= ((previous_velocity[..., 1] - velocity[..., 1]) * dt).clamp(
        0, patch.model.config.gravity * dt * dt)
    candidate = patch.constrain(candidate)
    graph = patch.graph(len(candidate))
    pinned = patch.model.pinned
    initial_gradient = patch.gradient(candidate, inertial)
    gradient = initial_gradient
    for _ in range(iterations):
        proposal, next_history = network(gradient=gradient, history=history, pinned=pinned, graph=graph)
        accepted = patch.constrain(candidate + proposal)
        update = accepted - candidate
        if samples is not None:
            samples.append((gradient, history.last_gradient, history.last_update, history.log_scale,
                            update, next_history.log_scale))
        history = History(next_history.last_gradient, update, next_history.log_scale)
        candidate = accepted
        gradient = patch.gradient(candidate, inertial)
    return candidate, history, initial_gradient, gradient


def trajectory_data(network, patch, count, seed, frames, iterations):
    positions, velocity = patch.initial_state(count, seed)
    previous_velocity = velocity.clone()
    history = network.initial_history(positions)
    samples = []
    for _ in range(frames):
        next_positions, history, _, _ = solve(
            network, patch, positions, velocity, previous_velocity, history, iterations, samples)
        previous_velocity, velocity = velocity, (next_positions - positions) / patch.model.config.dt
        positions = next_positions
    return tuple(torch.cat(values) for values in zip(*samples))


def imitation(network, patch, samples):
    gradient, previous_gradient, previous_update, previous_scale, target, target_scale = samples
    pinned = patch.model.pinned
    before = History(previous_gradient, previous_update, previous_scale)
    update, history = network(gradient=gradient, history=before,
                              pinned=pinned, graph=patch.graph(len(gradient)))
    error = (update[:, ~pinned] - target[:, ~pinned]).square().mean(dim=(1, 2))
    target_power = target[:, ~pinned].square().mean(dim=(1, 2)).clamp_min(1e-14)
    scale_error = (history.log_scale - target_scale).square().mean()
    return (error / target_power).mean(), scale_error


def fit(student, patch, samples, steps, seed):
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.002)
    for _ in range(steps):
        ids = torch.randint(len(samples[0]), (12,), generator=rng)
        update_error, scale_error = imitation(student, patch, tuple(values[ids] for values in samples))
        loss = update_error + 0.2 * scale_error
        if not loss.isfinite():
            raise RuntimeError("Nonfinite student training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
        optimizer.step()
    return student.eval()


@torch.no_grad()
def evaluate(network, patch, validation, seed, reference=None, *, frames=60, iterations=5):
    errors, scales = [], []
    for start in range(0, len(validation[0]), 24):
        batch = tuple(values[start : start + 24] for values in validation)
        update_error, scale_error = imitation(network, patch, batch)
        errors.append(update_error)
        scales.append(scale_error)
    positions, velocity = patch.initial_state(12, seed)
    previous_velocity = velocity.clone()
    history = network.initial_history(positions)
    residuals = []
    trajectory = []
    free = ~patch.model.pinned
    for _ in range(frames):
        next_positions, history, initial_gradient, final_gradient = solve(
            network, patch, positions, velocity, previous_velocity, history, iterations)
        start_norm = initial_gradient[:, free].flatten(1).norm(dim=1)
        end_norm = final_gradient[:, free].flatten(1).norm(dim=1)
        ratio = end_norm / start_norm.clamp_min(1e-9)
        if not next_positions.isfinite().all() or not ratio.isfinite().all():
            break
        residuals.append(ratio)
        trajectory.append(next_positions[:, free])
        previous_velocity, velocity = velocity, (next_positions - positions) / patch.model.config.dt
        positions = next_positions
    ratio = torch.cat(residuals) if residuals else torch.empty(0)
    metrics = {
        "teacher_state_normalized_update_rmse": float(torch.stack(errors).mean().sqrt()),
        "teacher_state_log_scale_rmse": float(torch.stack(scales).mean().sqrt()),
        "free_rollout_finite_steps": len(residuals),
        "free_rollout_final_initial_gradient_ratio_median": float(ratio.median()) if len(ratio) else None,
        "free_rollout_final_initial_gradient_ratio_p95": float(ratio.quantile(0.95)) if len(ratio) else None,
    }
    if reference is not None and len(reference) == len(trajectory) == frames:
        rms_distance = (torch.stack(trajectory) - torch.stack(reference)).square().sum(-1).mean().sqrt()
        metrics["free_rollout_position_rms_distance_to_teacher_mm"] = 1000 * float(rms_distance)
    return metrics, trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "nedo-distillation" / "cpu_probe.json")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(807)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    teacher = LearnedOptimizer(**checkpoint["config"]["network"]).eval()
    teacher.load_state_dict(checkpoint["network"])
    teacher.requires_grad_(False)
    patch = ClothPatch(10)
    other_patch = ClothPatch(14, flip_diagonals=True)
    train = trajectory_data(teacher, patch, 64, 401, frames=12, iterations=5)
    checks = [("held_out_10x10", patch, trajectory_data(teacher, patch, 24, 402, 8, 5), 404),
              ("held_out_14x14_flipped", other_patch, trajectory_data(teacher, other_patch, 24, 403, 8, 5), 405)]
    result = {"torch": str(torch.__version__), "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
              "training_samples": len(train[0]), "optimizer_steps": args.steps, "rollout_frames": 60,
              "rollout_iterations": 5, "rollout_batch": 12, "models": {}}
    teacher_trajectories = {}
    for width in (96, 32, 48):
        model = teacher if width == 96 else fit(LearnedOptimizer(width=width), patch, train, args.steps, width)
        metrics = {"parameters": sum(parameter.numel() for parameter in model.parameters())}
        for name, mesh, inputs, seed in checks:
            metrics[name], trajectory = evaluate(model, mesh, inputs, seed, teacher_trajectories.get(name))
            if width == 96:
                teacher_trajectories[name] = trajectory
        result["models"][str(width)] = metrics
        print(width, json.dumps(metrics), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
