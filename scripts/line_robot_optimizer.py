"""Lightweight contact features for the five-update LiNE robot optimizer."""

import torch
from torch import nn

from nedo.nn.network import LearnedOptimizer, MIN_LOG_SCALE, node_features
from nedo.state import History


CONTACT_CHANNELS = 16
SELF_CONTACT_CHANNELS = 8


class RobotContactOptimizer(LearnedOptimizer):
    contact_channels = CONTACT_CHANNELS
    local_contact = False

    def __init__(self, **config):
        super().__init__(**config)
        self.contact_encoder = nn.Linear(self.contact_channels, self.width, bias=False)
        nn.init.zeros_(self.contact_encoder.weight)

    def forward(self, *, gradient, history, pinned, graph, robot_features=None):
        features, raw = node_features(gradient=gradient, history=history, pinned=pinned)
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.flatten(0, 1).to(dtype))
        contact = self.contact_encoder(self.contact_input(robot_features).to(dtype)) if robot_features is not None else None
        if contact is not None and not self.local_contact:
            hidden = hidden + contact
        for block in self.blocks:
            hidden = block(hidden, graph)
        base_hidden = self.output_norm(hidden).reshape(*gradient.shape[:2], -1)
        direction_input = (self.output_norm(hidden + contact).reshape_as(base_hidden)
                           if contact is not None and self.local_contact else base_hidden)
        direction = self.direction_head(direction_input).tanh()
        adjustment = self.scale_controller(base_hidden.mean(dim=1, keepdim=True))
        scale = (history.log_scale + adjustment.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = scale.exp() * direction
        return update, History(raw, update, scale)

    def contact_input(self, features):
        return features


class JointContactOptimizer(RobotContactOptimizer):
    """Add forecast self-contact features to the robot-aware five-update GNN."""

    contact_channels = CONTACT_CHANNELS + SELF_CONTACT_CHANNELS
    joint_contact = True
    gated_contact = False

    def contact_input(self, features):
        if not self.gated_contact:
            return features
        body, cloth = features.split((CONTACT_CHANNELS, SELF_CONTACT_CHANNELS), dim=-1)
        body_gap = body[:, :2].amin(1, keepdim=True)
        body_near = (1. - body_gap / .4).clamp(0., 1.) * body[:, 12:14].amax(1, keepdim=True)
        cloth_near = cloth[:, 6:7]
        return torch.cat((body * body_near, cloth * cloth_near), dim=1)


def vertex_face_samples(model, pairs, current):
    vertex = pairs.vertex_ids.long()
    face = model.faces[pairs.face_ids.long()]
    a, b, c = current[face].unbind(1)
    ab, ac, offset = b - a, c - a, current[vertex] - a
    raw = torch.linalg.cross(ab, ac)
    magnitude = raw.norm(dim=-1)
    normal = raw / magnitude[:, None].clamp_min(1e-8)
    xx, xy, yy = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    dx, dy = (offset * ab).sum(-1), (offset * ac).sum(-1)
    determinant = (xx * yy - xy.square()).clamp_min(1e-12)
    s, t = (yy * dx - xy * dy) / determinant, (xx * dy - xy * dx) / determinant
    barycentric = torch.stack((1 - s - t, s, t), dim=-1)
    weights = torch.cat((torch.ones_like(s[:, None]), -barycentric), dim=1)
    valid = (magnitude > 1e-8) & (barycentric.amin(1) > -.03)
    return torch.cat((vertex[:, None], face), dim=1), weights, normal, valid


def edge_edge_samples(model, pairs, current):
    first, second = model.edges[pairs.edge_a.long()], model.edges[pairs.edge_b.long()]
    a, b = current[first].unbind(1)
    c, d = current[second].unbind(1)
    u, v, w = b - a, d - c, a - c
    aa, ab, bb, ac, bc = ((x * y).sum(-1) for x, y in ((u, u), (u, v), (v, v), (u, w), (v, w)))
    determinant = (aa * bb - ab.square()).clamp_min(1e-12)
    s = ((ab * bc - bb * ac) / determinant).clamp(0, 1)
    t = ((ab * s + bc) / bb.clamp_min(1e-12)).clamp(0, 1)
    s = ((ab * t - ac) / aa.clamp_min(1e-12)).clamp(0, 1)
    relative = w + s[:, None] * u - t[:, None] * v
    distance = relative.norm(dim=-1)
    weights = torch.stack((1 - s, s, t - 1, -t), dim=1)
    return torch.cat((first, second), dim=1), weights, relative / distance[:, None].clamp_min(1e-8), distance > 1e-8


@torch.no_grad()
def self_contact_features(solver, state):
    current, forecast = state.positions, state.candidate
    pairs = state.collision_snapshot.contacts
    blocks = [vertex_face_samples(solver.model, pairs, current), edge_edge_samples(solver.model, pairs, current)]
    ids, weights, normals, valid = (torch.cat(tensors) for tensors in zip(*blocks))
    start = ((current[ids] * weights[..., None]).sum(1) * normals).sum(-1)
    end = ((forecast[ids] * weights[..., None]).sum(1) * normals).sum(-1)
    sign = torch.where(start < 0., -1., 1.)
    gap_now, gap_next = start.abs(), end * sign
    normals = normals * sign[:, None]
    radius = .008
    relevance = (1. - gap_now / radius).clamp(0., 1.) * valid
    contributions = (weights.abs() * relevance[:, None]).flatten()
    vertices = ids.flatten()
    support = current.new_zeros(len(current)).index_add_(0, vertices, contributions)
    push = (normals[:, None] * weights.sign()[..., None]).flatten(0, 1) * contributions[:, None]
    direction = torch.zeros_like(current).index_add_(0, vertices, push) / support.clamp_min(1.)[:, None]
    active = contributions > 0
    now = (gap_now / radius).clamp(0., 1.)[:, None].expand_as(ids).flatten()
    swept = (torch.minimum(gap_now, gap_next) / radius).clamp(-1., 1.)[:, None].expand_as(ids).flatten()
    closing = ((gap_now - gap_next) / radius).clamp(0., 1.)[:, None].expand_as(ids).flatten()
    nearest = current.new_ones(len(current)).scatter_reduce_(0, vertices, torch.where(active, now, 1.), reduce="amin")
    minimum = current.new_ones(len(current)).scatter_reduce_(0, vertices, torch.where(active, swept, 1.), reduce="amin")
    velocity = current.new_zeros(len(current)).scatter_reduce_(0, vertices, closing * active, reduce="amax")
    risk = current.new_zeros(len(current)).index_add_(0, vertices, contributions * (swept <= .1875))
    return torch.column_stack((direction, nearest, minimum, velocity, support.clamp_max(1.), risk.clamp_max(1.)))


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
