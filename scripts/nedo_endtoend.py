"""A single-pass cloth integrator with learned local and self-contact messages."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


EDGE_CHUNK = 1024


@dataclass
class ClothGraph:
    rest: torch.Tensor
    edges: torch.Tensor
    local: torch.Tensor
    local_mask: torch.Tensor
    exclude: torch.Tensor
    length: torch.Tensor
    faces: torch.Tensor | None
    rest_face_areas: torch.Tensor | None
    hinge_edges: torch.Tensor | None
    edge_overlap: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None

    @classmethod
    def build(cls, rest, edges, faces=None):
        n = len(rest)
        ring = [set() for _ in rest]
        for a, b in edges.tolist():
            ring[a].add(b)
            ring[b].add(a)
        degree = max(map(len, ring))
        local, mask, blocked_rows, blocked_cols = [], [], [], []
        for i, adjacent in enumerate(ring):
            neighbors = sorted(adjacent)
            local.append(neighbors + [i] * (degree - len(neighbors)))
            mask.append([True] * len(neighbors) + [False] * (degree - len(neighbors)))
            excluded = {i, *adjacent}
            for j in adjacent:
                excluded.update(ring[j])
            blocked_rows.extend([i] * len(excluded))
            blocked_cols.extend(excluded)
        exclude = torch.zeros((n, n), device=rest.device, dtype=torch.bool)
        exclude[blocked_rows, blocked_cols] = True
        size = (rest[edges[:, 0]] - rest[edges[:, 1]]).norm(dim=-1).median().clamp_min(1e-4)
        areas = None
        hinges = None
        if faces is not None:
            triangle = rest[faces]
            areas = torch.linalg.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]).norm(dim=-1)
            opposite = {}
            for a, b, c in faces.tolist():
                for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                    opposite.setdefault(tuple(sorted((u, v))), []).append(w)
            pairs = [(a, c, b, d) for (a, b), corners in opposite.items() if len(corners) == 2
                     for c, d in (corners, corners[::-1]) if c != d]
            hinges = torch.tensor(pairs, dtype=torch.long, device=rest.device).reshape(-1, 4)
        return cls(rest, edges, torch.tensor(local, device=rest.device), torch.tensor(mask, device=rest.device),
                   exclude, size, faces, areas, hinges)

    def shared_edge_indices(self):
        if self.edge_overlap is None:
            incident = [[] for _ in self.rest]
            for index, (a, b) in enumerate(self.edges.tolist()):
                incident[a].append(index)
                incident[b].append(index)
            blocks = [([], []) for _ in range(0, len(self.edges), EDGE_CHUNK)]
            for group in incident:
                for index in group:
                    rows, cols = blocks[index // EDGE_CHUNK]
                    rows.extend([index % EDGE_CHUNK] * len(group))
                    cols.extend(group)
            self.edge_overlap = tuple((torch.tensor(row, dtype=torch.long, device=self.edges.device),
                                       torch.tensor(col, dtype=torch.long, device=self.edges.device))
                                      for row, col in blocks)
        return self.edge_overlap


def gather(values, index):
    sample = torch.arange(len(values), device=values.device)[:, None, None]
    return values[sample, index]


def network(input_size, width, output_size):
    return nn.Sequential(nn.Linear(input_size, width), nn.SiLU(), nn.Linear(width, output_size))


def closest_edge_weights(a, b, c, d):
    u, v, offset = b - a, d - c, a - c
    uu = u.square().sum(-1).clamp_min(1e-8)
    vv = v.square().sum(-1).clamp_min(1e-8)
    uv = (u * v).sum(-1)
    ur, vr = (u * offset).sum(-1), (v * offset).sum(-1)
    s = ((uv * vr - vv * ur) / (uu * vv - uv.square()).clamp_min(1e-8)).clamp(0, 1)
    t = ((uv * s + vr) / vv).clamp(0, 1)
    s = ((uv * t - ur) / uu).clamp(0, 1)
    weights = torch.stack((1 - s, s, t - 1, -t), dim=-1)
    return weights, offset + s[..., None] * u - t[..., None] * v


class ClothStep(nn.Module):
    def __init__(self, width=48, depth=3, contacts=6, strain_decoder=False,
                 surface_contact=False, contact_margin_m=0.003, local_area=False, edge_contacts=0):
        super().__init__()
        self.contacts, self.strain_decoder = contacts, strain_decoder
        self.surface_contact, self.contact_margin_m = surface_contact, contact_margin_m
        self.local_area = local_area
        self.edge_contacts = edge_contacts
        if surface_contact and not strain_decoder:
            raise ValueError("Surface messages require the strain decoder")
        if local_area and not surface_contact:
            raise ValueError("Local area messages require surface geometry")
        if edge_contacts < 0:
            raise ValueError("The number of edge contact candidates must be nonnegative")
        if edge_contacts and not strain_decoder:
            raise ValueError("Edge contact messages require the strain decoder")
        self.node = network(17, width, width)
        self.edge = network(7, width, width)
        self.contact = network(8, width, width)
        self.risk = nn.Linear(width, 1)
        self.layers = nn.ModuleList(network(4 * width, width, width) for _ in range(depth))
        self.update = network(width, width, 6 if strain_decoder else 3)
        if surface_contact:
            self.surface_pair = network(8, 24, 1)
            self.surface_gain = nn.Linear(width, 1)
            nn.init.zeros_(self.surface_pair[-1].weight)
            nn.init.zeros_(self.surface_pair[-1].bias)
            nn.init.zeros_(self.surface_gain.weight)
            nn.init.constant_(self.surface_gain.bias, -0.5)
        if local_area:
            self.area_gain = nn.Linear(width, 1)
            nn.init.zeros_(self.area_gain.weight)
            nn.init.constant_(self.area_gain.bias, 0.2)
        if edge_contacts:
            self.edge_contact_pair = network(8, 16, 1)
            nn.init.zeros_(self.edge_contact_pair[-1].weight)
            nn.init.constant_(self.edge_contact_pair[-1].bias, -1.2)
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    @torch.no_grad()
    def contact_neighbors(self, current, flight, graph):
        ids, mask = [], []
        k = min(self.contacts, len(graph.rest))
        # Chunk the pair matrix to keep the work area bounded on larger meshes.
        chunk = 1024 if self.surface_contact else 512
        midpoint = 0.5 * (current + flight) if self.surface_contact else None
        for start in range(0, len(graph.rest), chunk):
            rows = slice(start, start + chunk)
            if midpoint is None:
                distance = torch.minimum(torch.cdist(current[:, rows], current), torch.cdist(flight[:, rows], flight))
            else:
                distance = torch.cdist(midpoint[:, rows], midpoint)
            distance.masked_fill_(graph.exclude[rows], torch.inf)
            values, index = distance.topk(k, largest=False, sorted=False)
            ids.append(index)
            mask.append(values <= 2.5 * graph.length)
        return torch.cat(ids, dim=1), torch.cat(mask, dim=1)

    def surface_acceleration(self, current, flight, gap, motion, ids, active, risk, pinned, graph, value):
        """Aggregate contact messages from nearby surface tangent planes."""
        if graph.faces is None:
            raise ValueError("Surface-contact steps require triangular faces")
        triangle = current[:, graph.faces]
        face_normals = torch.linalg.cross(triangle[:, :, 1] - triangle[:, :, 0], triangle[:, :, 2] - triangle[:, :, 0])
        vertex_normals = torch.zeros_like(current).index_add_(
            1, graph.faces.flatten(), face_normals.repeat_interleave(3, dim=1))
        normals = F.normalize(vertex_normals, dim=-1, eps=1e-6)
        neighbor = gather(normals, ids)
        signed = (-gap * neighbor).sum(-1, keepdim=True)
        side = torch.where(signed >= 0, 1.0, -1.0)
        direction = neighbor * side
        separation = signed.abs()
        approach = (motion * direction).sum(-1, keepdim=True)
        incoming = separation - approach
        tangent = (gap + signed * neighbor).norm(dim=-1, keepdim=True)
        alignment = (neighbor * normals[:, :, None]).sum(-1, keepdim=True).abs()
        features = torch.cat((separation.clamp_max(3), incoming.clamp(-3, 3), tangent.clamp_max(3), alignment,
                              approach.clamp(-3, 3), gather(pinned[..., None], ids), pinned[..., None, None].expand_as(tangent),
                              risk.sigmoid()[..., None]), dim=-1)
        margin = (self.contact_margin_m / graph.length).clamp(0.04, 0.32)
        contact_band = (1 - (tangent / 1.35).square()).clamp_min(0) * active[..., None]
        weight = self.surface_pair(features).sigmoid() * contact_band
        deficit = F.relu(margin - torch.minimum(separation, incoming)).clamp_max(0.35)
        push = (direction * weight * deficit).sum(dim=2) / weight.sum(dim=2).clamp_min(1)
        result = (0.35 + 2.0 * self.surface_gain(value).sigmoid()) * push
        if self.local_area:
            face_direction = F.normalize(face_normals, dim=-1, eps=1e-8)
            moving = flight[:, graph.faces]
            moving_normal = torch.linalg.cross(moving[:, :, 1] - moving[:, :, 0], moving[:, :, 2] - moving[:, :, 0])
            current_area = face_normals.norm(dim=-1)
            predicted_area = (face_direction * moving_normal).sum(-1)
            ratio = torch.minimum(current_area, predicted_area) / graph.rest_face_areas.clamp_min(1e-10)
            compression = F.relu(0.40 - ratio).clamp_max(0.55)
            # The area gradient at each corner is its opposite edge crossed with the face normal.
            opposite = triangle.roll(-1, dims=2) - triangle.roll(-2, dims=2)
            direction = torch.linalg.cross(opposite, face_direction[:, :, None]) / graph.length
            response = (direction.clamp(-3, 3) * compression[..., None, None]).flatten(1, 2)
            pressure = torch.zeros_like(current).index_add_(1, graph.faces.flatten(), response)
            degree = graph.local_mask.sum(-1).clamp_min(1)[None, :, None]
            local_contact = self.hinge_acceleration(current, flight, pinned, graph, margin)
            result = result + (0.25 + 0.8 * self.area_gain(value).sigmoid()) * (pressure / degree + local_contact)
        return result

    def hinge_acceleration(self, current, flight, pinned, graph, margin):
        """One local elastic contact message per pair of opposite hinge edges."""
        ids = graph.hinge_edges
        weights, separation = closest_edge_weights(*(current[:, ids] / graph.length).unbind(2))
        distance = separation.norm(dim=-1)
        normal = F.normalize(separation, dim=-1, eps=1e-6)
        flight_separation = ((flight[:, ids] / graph.length) * weights[..., None]).sum(dim=2)
        incoming = (normal * flight_separation).sum(-1)
        band = (1 - torch.minimum(distance, flight_separation.norm(dim=-1)) / (2.0 * margin)).clamp_min(0)
        deficit = F.relu(margin - torch.minimum(distance, incoming)).clamp_max(0.4) * band
        free_weights = weights.masked_fill(pinned[:, ids], 0.0)
        impulse = normal * (deficit / free_weights.square().sum(dim=-1).clamp_min(0.2))[..., None]
        contributions = impulse[:, :, None] * free_weights[..., None]
        total = torch.zeros_like(current).index_add_(1, ids.flatten(), contributions.flatten(1, 2))
        return total.clamp(-0.35, 0.35)

    @torch.no_grad()
    def nearby_edges(self, current, flight, graph):
        edges = graph.edges
        midpoint = (current[:, edges] + flight[:, edges]).mean(dim=2) * 0.5
        count = min(self.edge_contacts, len(edges))
        matches, bands = [], []
        for index, (rows, cols) in enumerate(graph.shared_edge_indices()):
            start = index * EDGE_CHUNK
            distance = torch.cdist(midpoint[:, start:start + EDGE_CHUNK], midpoint)
            distance[:, rows, cols] = distance.new_full((), torch.inf)
            values, indices = distance.topk(count, largest=False, sorted=False)
            matches.append(indices)
            bands.append(values <= 2.5 * graph.length)
        return torch.cat(matches, dim=1), torch.cat(bands, dim=1)

    def edge_contact_acceleration(self, previous, current, flight, pinned, graph):
        indices, valid = self.nearby_edges(current, flight, graph)
        own = graph.edges[None, :, None].expand(*indices.shape, 2)
        pairs = torch.cat((own, graph.edges[indices]), dim=-1).flatten(1, 2)
        length = graph.length
        points = gather(current, pairs) / length
        a, b, c, d = points.unbind(2)
        weights, gap = closest_edge_weights(a, b, c, d)
        u, v = b - a, d - c
        alignment = (u * v).sum(-1).abs() / (u.square().sum(-1).clamp_min(1e-8)
                                            * v.square().sum(-1).clamp_min(1e-8)).sqrt()
        old = ((gather(previous, pairs) / length) * weights[..., None]).sum(2)
        incoming_gap = ((gather(flight, pairs) / length) * weights[..., None]).sum(2)
        distance = gap.norm(dim=-1)
        old_distance = old.norm(dim=-1)
        incoming_distance = incoming_gap.norm(dim=-1)
        margin = (self.contact_margin_m / length).clamp(0.06, 0.28)
        switched = ((old * gap).sum(-1) < 0) & (old_distance < 2 * margin) & (distance < margin)
        normal = F.normalize(torch.where(switched[..., None], old, gap), dim=-1, eps=1e-6)
        signed = (normal * gap).sum(-1)
        incoming = (normal * incoming_gap).sum(-1)
        pinned_pair = gather(pinned[..., None], pairs).squeeze(-1)
        features = torch.stack((distance, old_distance, signed, incoming, incoming_distance,
                                alignment, pinned_pair.float().mean(-1),
                                switched.float()), dim=-1).clamp(-4, 4)
        band = (1 - torch.minimum(distance, incoming_distance) / (2 * margin)).clamp(0, 1)
        deficit = F.relu(margin - torch.minimum(signed, incoming)).clamp_max(0.30)
        gain = self.edge_contact_pair(features).sigmoid().squeeze(-1)
        free = weights.masked_fill(pinned_pair, 0.0)
        response = 0.5 * valid.flatten(1) * band * gain * deficit / free.square().sum(-1).clamp_min(0.2)
        messages = normal[:, :, None] * (response[..., None] * free)[..., None]
        scatter = pairs.flatten(1)[..., None].expand(-1, -1, 3)
        return torch.zeros_like(current).scatter_add(1, scatter, messages.flatten(1, 2)).clamp(-0.30, 0.30)

    def forward(self, previous, current, target, pinned, graph, dt, floor):
        length = graph.length
        delta = current - previous
        pin_motion = torch.where(pinned[..., None], target - current, 0.0)
        scale = (dt * 300).clamp_min(0.25)
        flight = torch.where(pinned[..., None], target, current + 0.9 * delta)
        ids, active = self.contact_neighbors(current, flight, graph)

        rest = graph.rest
        origin = rest.mean(dim=0)
        delta_x = (current - rest).mul(3).clamp(-6, 6)
        support = ((current[..., 1:2] - floor) / length).clamp(-4, 8)
        inputs = torch.cat(((3 * (rest - origin)).expand_as(current), delta_x, (delta / length).clamp(-3, 3),
                            (pin_motion / length).clamp(-3, 3), pinned[..., None], support,
                            (scale.log()).expand_as(support), (length * 20).expand_as(support),
                            (active.float().mean(dim=-1, keepdim=True))), dim=-1)
        value = self.node(inputs)

        local = graph.local
        rest_link = (rest[local] - rest[:, None]) / length
        link = (current[:, local] - current[:, :, None]) / length
        strain = link.norm(dim=-1, keepdim=True) - rest_link.norm(dim=-1, keepdim=True)
        local_value = self.edge(torch.cat((rest_link.expand_as(link), link.clamp(-6, 6), strain.clamp(-3, 4)), dim=-1))
        local_mask = graph.local_mask[None, :, :, None]
        local_count = local_mask.sum(dim=2).clamp_min(1)

        gap = (gather(current, ids) - current[:, :, None]) / length
        motion = (gather(flight, ids) - flight[:, :, None] - gap * length) / length
        near_value = self.contact(torch.cat((gap.clamp(-4, 4), motion.clamp(-3, 3),
                                             gap.norm(dim=-1, keepdim=True).clamp_max(6),
                                             gather(pinned[..., None], ids)), dim=-1))
        risk = self.risk(near_value)[..., 0]
        weight = (risk.sigmoid() * active)[..., None]
        count = active.sum(dim=2, keepdim=True).clamp_min(1)
        contact = (near_value * weight).sum(dim=2) / count

        for layer in self.layers:
            local_context = ((value[:, local] + local_value) * local_mask).sum(dim=2) / local_count
            contact_context = (gather(value, ids) * weight).sum(dim=2) / count
            value = value + layer(torch.cat((value, local_context, contact, contact_context), dim=-1))
        update = self.update(value)
        if self.strain_decoder:
            spring = (F.normalize(link, dim=-1, eps=1e-4) * strain.clamp(-0.5, 0.8) * local_mask).sum(2) / local_count
            clearance = F.relu(0.16 - gap.norm(dim=-1, keepdim=True))
            repel = -(F.normalize(gap, dim=-1, eps=1e-4) * clearance * weight).sum(2) / count
            damping, elasticity, repulsion = update[..., 3:].sigmoid().split(1, dim=-1)
            residual = update[..., :3].tanh() * 0.08
            acceleration = residual + (0.20 + 0.55 * elasticity) * spring + (0.30 + repulsion) * repel
            if self.surface_contact:
                acceleration = acceleration + self.surface_acceleration(current, flight, gap, motion, ids, active, risk, pinned, graph, value)
            if self.edge_contacts:
                acceleration = acceleration + self.edge_contact_acceleration(previous, current, flight, pinned, graph)
            raw_next = current + (0.45 + 0.45 * damping) * delta + length * acceleration * scale
        else:
            raw_next = flight + length * update.tanh() * 0.22 * scale
        # Prescribed coordinates are boundary inputs to the integrator.
        next_position = torch.where(pinned[..., None], target, raw_next)
        return next_position, (ids, active, risk)


def cloth_loss(prediction, teacher, current, teacher_current, pinned, graph, contacts):
    ids, active, risk = contacts
    unit = graph.length
    err = (prediction - teacher) / unit
    free = ~pinned
    displacement = (F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=0.025).sum(-1) * free).sum()
    displacement = displacement / free.sum().clamp_min(1)
    a, b = graph.edges.T
    edge = ((prediction[:, a] - prediction[:, b]).norm(dim=-1) - (teacher[:, a] - teacher[:, b]).norm(dim=-1)) / unit
    strain = F.smooth_l1_loss(edge, torch.zeros_like(edge), beta=0.04)

    start = (gather(teacher_current, ids) - teacher_current[:, :, None]) / unit
    end = (gather(teacher, ids) - teacher[:, :, None]) / unit
    near = (start.norm(dim=-1) < 0.9) | (end.norm(dim=-1) < 0.9)
    target_gap = (gather(prediction, ids) - prediction[:, :, None]) / unit
    direction = F.normalize(start + end, dim=-1, eps=1e-4)
    # Keep separation along the teacher's local contact direction.
    loss_clearance = (F.relu((end * direction).sum(-1).clamp(0, 0.4) - (target_gap * direction).sum(-1))
                      * (active & near)).sum() / (active & near).sum().clamp_min(1)
    classification = F.binary_cross_entropy_with_logits(risk, near.float(), reduction="none")
    classification = (classification * active).sum() / active.sum().clamp_min(1)
    velocity = ((prediction - current) - (teacher - teacher_current)) / unit
    velocity = (velocity.abs().sum(-1) * free).sum() / free.sum().clamp_min(1)
    return displacement + 0.25 * strain + 0.04 * loss_clearance + 0.005 * classification + 0.12 * velocity
