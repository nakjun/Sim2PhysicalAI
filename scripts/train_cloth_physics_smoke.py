"""Check teacher-free cloth training with upstream solvers unavailable."""

import argparse
from importlib.abc import MetaPathFinder
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from nedo_endtoend import ClothGraph, ClothStep


class NoTeacherEngine(MetaPathFinder):
    blocked = {"nedo", "run_nedo_fold", "warp", "ipctk", "xpbd_cuda"}

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.blocked:
            raise ModuleNotFoundError(f"{fullname} is disabled in the teacher-free check")


def sheet(device):
    side = torch.linspace(-0.3, 0.3, 9, device=device)
    x, z = torch.meshgrid(side, side, indexing="ij")
    rest = torch.stack((x.flatten(), torch.zeros(x.numel(), device=device), z.flatten()), -1)
    ids = torch.arange(len(rest), device=device).reshape(x.shape)
    a, b, c, d = ids[:-1, :-1], ids[1:, :-1], ids[:-1, 1:], ids[1:, 1:]
    faces = torch.stack((torch.stack((a, c, d), -1), torch.stack((a, d, b), -1)), -2).reshape(-1, 3)
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).sort(-1).values.unique(dim=0)
    edge_faces = {}
    hinges = []
    for i, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            edge = tuple(sorted((u, v)))
            if edge in edge_faces:
                hinges.append((edge_faces[edge], i))
            edge_faces[edge] = i
    return ClothGraph.build(rest, edges), faces, torch.tensor(hinges, device=device)


def sample(graph, rng):
    shape = (8, len(graph.rest), 1)
    amp = torch.rand((8, 1, 1), device=graph.rest.device, generator=rng) * 0.01
    x, _, z = graph.rest.unbind(-1)
    current = graph.rest.expand(8, -1, -1).clone()
    current[..., 1:2] += amp * (1 - (x / 0.3).square())[None, :, None] * (0.8 + z)[None, :, None]
    previous = current.clone()
    previous[..., 1:2] -= torch.rand(shape, device=current.device, generator=rng) * 0.0006
    pinned = (x <= -0.2999)[None].expand(8, -1)
    target = current.clone()
    target[..., 1:2] += 0.12 * amp
    return previous, current, target, pinned


def potential(model, graph, faces, hinges, batch):
    prior, current, target, pinned = batch
    dt = current.new_tensor(1 / 300)
    floor = current.new_tensor(-0.04)
    next_position, _ = model(prior, current, target, pinned, graph, dt, floor)
    rest, scale = graph.rest, graph.length
    inertial = 2 * current - prior + current.new_tensor([0.0, -9.81, 0.0]) * dt.square()
    kinetic = ((next_position[~pinned] - inertial[~pinned]) / scale).square().mean()
    a, b = graph.edges.T
    strain = ((next_position[:, a] - next_position[:, b]).norm(dim=-1)
              - (rest[a] - rest[b]).norm(dim=-1)) / scale
    triangles = next_position[:, faces]
    normals = F.normalize(torch.linalg.cross(triangles[:, :, 1] - triangles[:, :, 0],
                                             triangles[:, :, 2] - triangles[:, :, 0]), dim=-1)
    h0, h1 = hinges.T
    bend = (normals[:, h0] - normals[:, h1]).square().mean()
    contact = (F.relu(floor - next_position[..., 1]) / scale).square().mean()
    return kinetic + 2.0 * strain.square().mean() + 0.05 * bend + 2.0 * contact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/nedo-endtoend/physics-only")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if NoTeacherEngine.blocked.intersection(sys.modules):
        raise RuntimeError("Start the experiment with no teacher engines loaded")
    sys.meta_path.insert(0, NoTeacherEngine())
    torch.manual_seed(12)
    torch.set_num_threads(1)
    graph, faces, hinges = sheet(args.device)
    train_rng = torch.Generator(device=args.device).manual_seed(13)
    validation = sample(graph, torch.Generator(device=args.device).manual_seed(99))
    model = ClothStep(strain_decoder=True).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    with torch.no_grad():
        before = float(potential(model, graph, faces, hinges, validation))
    for _ in range(150):
        optimizer.zero_grad(set_to_none=True)
        loss = potential(model, graph, faces, hinges, sample(graph, train_rng))
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        after = float(potential(model, graph, faces, hinges, validation))
    output = {"geometry": "9x9 cloth under gravity and a small prescribed boundary displacement", "updates": 150,
              "teacher_trajectories_read": 0, "blocked_imports": sorted(NoTeacherEngine.blocked),
              "validation_energy_before": before, "validation_energy_after": after,
              "motion_scope": "one-step physics objective; this case has no self-contact or robot interaction"}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
