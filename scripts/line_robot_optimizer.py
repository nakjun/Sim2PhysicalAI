"""Lightweight contact features for the five-update LiNE robot optimizer."""

import torch
from torch import nn

from nedo.nn.network import LearnedOptimizer, MIN_LOG_SCALE, node_features
from nedo.state import History


CONTACT_CHANNELS = 16


class RobotContactOptimizer(LearnedOptimizer):
    def __init__(self, **config):
        super().__init__(**config)
        self.contact_encoder = nn.Linear(CONTACT_CHANNELS, self.width, bias=False)
        nn.init.zeros_(self.contact_encoder.weight)

    def forward(self, *, gradient, history, pinned, graph, robot_features=None):
        features, raw = node_features(gradient=gradient, history=history, pinned=pinned)
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.flatten(0, 1).to(dtype))
        if robot_features is not None:
            hidden = hidden + self.contact_encoder(robot_features.to(dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        hidden = self.output_norm(hidden).reshape(*gradient.shape[:2], -1)
        direction = self.direction_head(hidden).tanh()
        adjustment = self.scale_controller(hidden.mean(dim=1, keepdim=True))
        scale = (history.log_scale + adjustment.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = scale.exp() * direction
        return update, History(raw, update, scale)


def classify_components(solver, body_parts):
    body = solver.body_query
    if body is None:
        return
    count = len(body.backend.components)
    if body_parts is not None and len(body_parts) != count:
        raise ValueError("Panda collider names do not match the contact patches")
    names = list(body_parts) if body_parts is not None else [""] * count
    hand = torch.as_tensor([any(label in name for label in ("hand", "finger")) for name in names],
                           dtype=torch.bool, device=solver.model.rest.device)
    body.feature_groups = (hand, ~hand)


@torch.no_grad()
def robot_contact_features(solver, state, candidate):
    body = solver.body_query
    gap_clamp = .025
    pinned = solver.model.pinned
    if solver.has_pins:
        delta = candidate[:, None] - candidate[solver.pin_indices][None]
        distance = delta.square().sum(-1).amin(1).sqrt().clamp_max(.12) / .12
    else:
        distance = candidate.new_ones(len(candidate))
    grasp = torch.stack((pinned.to(candidate.dtype), distance), dim=-1)
    if body is None:
        return torch.cat((candidate.new_zeros((len(candidate), CONTACT_CHANNELS - 2)), grasp), dim=-1)
    planes = state.body_contact
    gap = ((candidate[:, None] - planes.collision_points) * planes.collision_normals).sum(-1)
    closest = [gap.masked_fill(~group, 1e8).min(1) for group in body.feature_groups]
    ids = torch.stack([result.indices for result in closest], dim=1)
    gaps = torch.stack([result.values for result in closest], dim=1)
    valid = (gaps < gap_clamp).to(candidate.dtype)
    normals = planes.collision_normals.gather(1, ids[..., None].expand(-1, -1, 3)) * valid[..., None]
    near = gap.argmin(1, keepdim=True)
    normal = planes.collision_normals.gather(1, near[..., None].expand(-1, -1, 3))[:, 0]
    disp = planes.collision_displacement.gather(1, near[..., None].expand(-1, -1, 3))[:, 0]
    relative = state.velocity - disp / solver.model.config.dt
    normal_speed = (relative * normal).sum(-1)
    tangent_speed = (relative - normal * normal_speed[:, None]).norm(dim=-1)
    speed = torch.stack((normal_speed, tangent_speed), dim=1).clamp(-2., 2.) / 2.
    speed = speed * (gap.min(1).values < gap_clamp)[:, None]
    sample = getattr(body, "feature_gaps", None)
    clearance = candidate.new_ones((len(candidate), 2)) if sample is None else sample.clamp(-gap_clamp, gap_clamp) / gap_clamp
    return torch.cat((gaps.clamp(-gap_clamp, gap_clamp) / gap_clamp, normals.flatten(1), speed, clearance, valid, grasp), dim=1)
