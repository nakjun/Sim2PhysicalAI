"""GPU-resident NeDO iteration policies and cloth warm starts."""

from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from run_nedo_fold import as_array, make_fold_problem
from run_nedo_multires import CONDITIONS


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "nedo-acceleration"
CHECKS = (6, 8)
FIXED = {f"fixed{k}": k for k in (10, 8, 6, 4)}
METHODS = (*FIXED, "rule", "adaptive", "warm6")


class ExitGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(16))
        self.register_buffer("scale", torch.ones(16))
        self.net = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, features):
        return self.net(((features - self.center) / self.scale).clamp(-12, 12)).squeeze(-1)


class WarmStart(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(15))
        self.register_buffer("scale", torch.ones(15))
        self.encoder = nn.Linear(15, 32)
        self.blocks = nn.ModuleList((nn.Linear(64, 32), nn.Linear(64, 32)))
        self.head = nn.Linear(32, 3)

    def forward(self, features, neighbors):
        # Training batches reuse the same topology. Padded indices repeat the
        # vertex so each neighbor mean can use the original degree mask.
        indices, weight = neighbors
        value = torch.nn.functional.silu(self.encoder(((features - self.center) / self.scale).clamp(-12, 12)))
        for block in self.blocks:
            mean = (value[..., indices, :] * weight[..., None]).sum(dim=-2)
            value = value + torch.nn.functional.silu(block(torch.cat((value, mean), dim=-1)))
        return self.head(value)


def topology(edges, rest):
    neighbors = [{i} for i in range(len(rest))]
    for a, b in edges.tolist():
        neighbors[a].add(b)
        neighbors[b].add(a)
    width = max(map(len, neighbors))
    indices = np.zeros((len(rest), width), dtype=np.int64)
    weights = np.zeros((len(rest), width), dtype=np.float32)
    length = np.empty(len(rest), dtype=np.float32)
    for i, links in enumerate(neighbors):
        ids = sorted(links)
        indices[i, :len(ids)] = ids
        weights[i, :len(ids)] = 1 / len(ids)
        length[i] = np.linalg.norm(rest[sorted(links - {i})] - rest[i], axis=1).mean()
    return indices, weights, length


def load_policy(checkpoint, device="cuda"):
    data = torch.load(checkpoint, map_location=device, weights_only=True)
    gate, warm = ExitGate().to(device), WarmStart().to(device)
    gate.load_state_dict(data["gate"])
    warm.load_state_dict(data["warm"])
    return {"gate": gate.eval(), "warm": warm.eval(), "threshold": data["threshold"], "rule": data["rule"]}


class FoldExperiment:
    def __init__(self, resolution, grip_ids, target=None, duration=0, hold=0):
        settings = CONDITIONS | {"device": "cuda", "resolution": resolution, "duration": duration, "hold": hold}
        self.solver, self.rest, self.faces, self.grip, self.pinned, physics = make_fold_problem(
            SimpleNamespace(**settings), grip_ids)
        from nedo.state import Control

        self.dat_cap = settings["max_scale"]
        self.dt = physics.dt
        self.device = self.solver.model.rest.device
        self.steps = round((duration + hold) / self.dt)
        self.pin_layout(self.pinned, self.grip)
        self.edges = as_array(self.solver.model.edges)
        ids, weights, length = topology(self.edges, self.rest.numpy())
        self.neighbors = tuple(torch.as_tensor(value, device=self.device) for value in (ids, weights))
        self.local_length = torch.as_tensor(length, device=self.device)
        self.edge_scale = float(np.median(length))
        self.edge_gpu = self.solver.model.edges.long()
        self.face_gpu = self.solver.model.faces.long()
        empty = self.solver.model.rest.new_empty((0, 3))
        controls = [target(self.rest, self.grip, self.pinned, n * self.dt, duration, 0.002)
                    for n in range(1, self.steps + 1)]
        self.pin_targets = torch.stack([self.rest[self.pinned], *(value for value, _ in controls)]).to(self.device)
        self.controls = [Control(empty, empty, value) for value in self.pin_targets[1:]]
        self.angles = [0.0, *(angle for _, angle in controls)]

    def pin_layout(self, pinned, grip):
        self.pinned, self.grip = pinned, grip
        self.fixed = pinned.to(self.device)
        self.pin = self.fixed.nonzero().flatten()
        self.free = (~self.fixed).nonzero().flatten()
        self.grip_rows = grip[pinned].nonzero().flatten().to(self.device)
        self.solver.model.pinned.copy_(self.fixed)
        self.solver.pin_indices = self.pin
        self.solver.has_pins = self.pin.numel() > 0

    def norm_stats(self, value):
        distance = value.square().sum(-1)
        return distance.mean().clamp_min(1e-30).sqrt(), distance.max().clamp_min(1e-30).sqrt()

    def gate_value(self, state, frame, iteration, first, previous):
        current, proposal, accepted, refreshed = self.solver.last_projection
        rms, peak = self.norm_stats((accepted - current)[self.free] / self.edge_scale)
        planned_rms, planned_peak = self.norm_stats((proposal - current)[self.free] / self.edge_scale)
        dat_rms, dat_peak = self.norm_stats((proposal - accepted)[self.free] / self.edge_scale)
        g_rms, g_peak = self.norm_stats(state.history.last_gradient[0, self.free])
        pin_rms, _ = self.norm_stats((self.pin_targets[frame] - self.pin_targets[frame-1])[self.grip_rows] / self.edge_scale)
        _, pin_peak = self.norm_stats((accepted[self.pin] - self.pin_targets[frame]) / self.edge_scale)
        pairs = state.collision_snapshot.contacts
        size = len(self.rest)
        return torch.stack((rms.new_tensor(iteration / 10), rms, peak, planned_rms, planned_peak, dat_rms, dat_peak,
                            g_rms / first[0], g_peak / first[1], (g_rms - previous) / first[0], pin_rms, pin_peak,
                            rms.new_tensor(float(refreshed)), rms.new_tensor(len(pairs.vertex_ids) / size),
                            rms.new_tensor(len(pairs.edge_a) / size), rms.new_tensor(0.003 / self.edge_scale)))

    def warm_value(self, state, control):
        x = state.candidate
        pairs = state.collision_snapshot.contacts
        vt = torch.cat((pairs.vertex_ids.long()[:, None], self.face_gpu[pairs.face_ids.long()]), dim=1)
        ee = torch.cat((self.edge_gpu[pairs.edge_a.long()], self.edge_gpu[pairs.edge_b.long()]), dim=1)
        stencil = torch.cat((vt.flatten(), ee.flatten()))
        count = x.new_zeros((len(x),)).index_add_(0, stencil, x.new_ones(stencil.shape)).log1p()
        pin_residual = torch.zeros_like(x)
        pin_residual[self.pin] = control.pin_targets - x[self.pin]
        scale = self.local_length[:, None]
        return torch.cat(((x - state.positions) / scale, state.history.last_update[0] / scale,
                          (state.velocity - state.previous_velocity) * self.dt / scale, pin_residual / scale,
                          self.fixed[:, None], count[:, None], scale / 0.003), dim=1)

    def apply_warm(self, state, control, policy):
        from nedo.state import History

        delta = policy(self.warm_value(state, control), self.neighbors) * self.local_length[:, None]
        delta = delta.clamp(-self.dat_cap, self.dat_cap).masked_fill(self.fixed[:, None], 0)
        start = state.candidate
        accepted = self.solver._truncate(state, self.solver.constrain(start + delta, control))
        old = state.history
        state.candidate = accepted
        state.history = History(old.last_gradient, (accepted - start)[None], old.log_scale)
        state.iteration += 1

    @torch.no_grad()
    def rollout(self, method, policy=None, *, trace=False, collect=None):
        from nedo.state import State

        solver = self.solver
        initial = solver.model.rest
        state = State(initial.clone(), torch.zeros_like(initial))
        solver.trace = []
        solver.limited_steps = 0
        solver.trace_enabled = trace
        observe = method in ("rule", "adaptive") or collect is not None
        solver.observe_projection = observe
        history = [as_array(initial)] if trace else []
        velocities = [as_array(state.velocity)] if trace else []
        times, iterations = [], []
        maximum = FIXED.get(method, 6 if method == "warm6" else 10)
        torch.cuda.synchronize()
        for frame, control in enumerate(self.controls, 1):
            start = perf_counter()
            solver.frame_index, solver.iteration_index = frame, -1
            solver.prepare(state, control)
            if collect is not None:
                collect.begin(self, frame, state, control)
            if method == "warm6":
                solver.iteration_index = 0
                self.apply_warm(state, control, policy["warm"])
            for k in range(state.iteration + 1, maximum + 1):
                solver.iteration_index = k - 1
                solver.accept(state, solver.iterate(state, control, compute_energy=False))
                if observe and k in (1, 5, 6, 7, 8):
                    if k == 1:
                        first = tuple(value.clamp_min(1e-8) for value in
                                      self.norm_stats(state.history.last_gradient[0, self.free]))
                    elif k in (5, 7):
                        previous = self.norm_stats(state.history.last_gradient[0, self.free])[0]
                    else:
                        value = self.gate_value(state, frame, k, first, previous)
                        if collect is not None:
                            collect.observe(value, state.candidate, k)
                        elif method == "rule" and bool((value[1] <= policy["rule"]) & (value[11] <= 0.0001)):
                            break
                        elif method == "adaptive" and bool((policy["gate"](value).sigmoid() >= policy["threshold"])
                                                            & (value[11] <= 0.0001)):
                            break
            iterations.append(state.iteration)
            solver.finish(state)
            torch.cuda.synchronize()
            times.append((perf_counter() - start) * 1000)
            if trace:
                history.append(as_array(state.positions))
                velocities.append(as_array(state.velocity))
            if collect is not None:
                collect.finish(self, frame, state)
        if not bool(state.positions.isfinite().all()):
            raise RuntimeError(f"{method} produced non-finite positions")
        snapshots = (np.asarray(history), np.asarray(velocities)) if trace else None
        return np.asarray(times), np.asarray(iterations), snapshots

    def write_trace(self, path, snapshots):
        path.mkdir(parents=True, exist_ok=True)
        positions, velocities = snapshots
        if not (np.isfinite(positions).all() and np.isfinite(velocities).all()):
            raise ValueError("Non-finite trajectory")
        np.savez_compressed(path / "fold_trajectory.npz", positions=positions, velocities=velocities,
                            time_s=np.arange(self.steps + 1) * self.dt, rest=self.rest.numpy(), faces=self.faces.numpy(),
                            edges=self.edges, pinned=self.pinned.numpy(), grip=self.grip.numpy(), base=self.rest[:, 0] <= 0,
                            angle_rad=self.angles, pin_targets=as_array(self.pin_targets))
        frame, iteration, current, raw, planned, accepted = zip(*self.solver.trace)
        np.savez_compressed(path / "fold_dat_trace.npz", frame=np.array(frame, np.int32),
                            iteration=np.array(iteration, np.int16), current=np.stack(current), raw_proposal=np.stack(raw),
                            proposed=np.stack(planned), accepted=np.stack(accepted))
