"""Neural contact ranking and per-vertex step fractions for cloth."""

import numpy as np
import torch
from torch import nn

from check_nedo_fold import ipc
from build_nedo_contact_dataset import CONTACT_M


BASE_RANK_FEATURES = 26


def point_segment_distance2(point, a, b):
    edge, offset = b - a, point - a
    denom = np.einsum("ij,ij->i", edge, edge)
    fraction = np.einsum("ij,ij->i", edge, offset) / np.maximum(denom, 1e-20)
    separation = offset - np.clip(fraction, 0, 1)[:, None] * edge
    return np.einsum("ij,ij->i", separation, separation)


def sampled_distance2(stencil, vertex_triangle):
    """Exact static primitive distances at selected points on the proposed path."""
    a, b, c, d = stencil.transpose(1, 0, 2)
    result = np.empty(len(stencil), dtype=stencil.dtype)
    vt = vertex_triangle
    if vt.any():
        p, q, r, s = (arr[vt] for arr in (a, b, c, d))
        gap, e, f = p - q, r - q, s - q
        ee, ef, ff = (np.einsum("ij,ij->i", x, y) for x, y in ((e, e), (e, f), (f, f)))
        pe, pf = (np.einsum("ij,ij->i", gap, x) for x in (e, f))
        n = np.cross(e, f)
        area2 = np.einsum("ij,ij->i", n, n)
        u, v = pe * ff - pf * ef, pf * ee - pe * ef
        inside = (area2 > 1e-14) & (u >= 0) & (v >= 0) & (u + v <= area2)
        plane_d2 = np.square(np.einsum("ij,ij->i", gap, n)) / np.maximum(area2, 1e-20)
        edge_d2 = np.minimum.reduce((point_segment_distance2(p, q, r), point_segment_distance2(p, r, s),
                                    point_segment_distance2(p, s, q)))
        result[vt] = np.where(inside, plane_d2, edge_d2)
    if (~vt).any():
        p, q, r, s = (arr[~vt] for arr in (a, b, c, d))
        gap, e, f = p - r, q - p, s - r
        ee, ef, ff = (np.einsum("ij,ij->i", x, y) for x, y in ((e, e), (e, f), (f, f)))
        pe, pf = (np.einsum("ij,ij->i", gap, x) for x in (e, f))
        n = np.cross(e, f)
        area2 = np.einsum("ij,ij->i", n, n)
        u, v = ef * pf - ff * pe, ee * pf - ef * pe
        inside = (area2 > 1e-14) & (u >= 0) & (u <= area2) & (v >= 0) & (v <= area2)
        plane_d2 = np.square(np.einsum("ij,ij->i", gap, n)) / np.maximum(area2, 1e-20)
        edge_d2 = np.minimum.reduce((point_segment_distance2(p, r, s), point_segment_distance2(q, r, s),
                                    point_segment_distance2(r, p, q), point_segment_distance2(s, p, q)))
        result[~vt] = np.where(inside, plane_d2, edge_d2)
    return result


def signed_plane_gap(stencil, vertex_triangle):
    a, b, c, d = stencil.transpose(1, 0, 2)
    vt = vertex_triangle[:, None]
    normal = np.cross(np.where(vt, c - b, b - a), np.where(vt, d - b, d - c))
    offset = np.where(vt, a - b, a - c)
    return np.einsum("ij,ij->i", normal, offset) / np.maximum(np.linalg.norm(normal, axis=1), 1e-10)


def rank_inputs(features, *, swept=False):
    """Augment the saved features with scale-independent relative motion."""
    start, end = features[:, 2], features[:, 3]
    offsets = features[:, 4:16].reshape(-1, 4, 3)
    moves = features[:, 16:28].reshape(-1, 4, 3)
    edge_a, edge_b = np.triu_indices(4, 1)
    relative = np.linalg.norm(moves[:, edge_a] - moves[:, edge_b], axis=-1)
    extent = np.linalg.norm(offsets[:, edge_a] - offsets[:, edge_b], axis=-1).max(axis=1)
    base = np.column_stack((features[:, :4], start - end, np.minimum(start, end), relative.max(axis=1),
                            np.log1p(extent), features[:, 16:28], relative)).astype(np.float32)
    if not swept:
        return base
    vt = features[:, 0] > 0.5
    # A secant estimate locates a candidate coplanarity event. Intermediate
    # distances are observations from the input, independent of CCD labels.
    p, motion = offsets.astype(np.float64), moves.astype(np.float64)
    plane_a, plane_b = signed_plane_gap(p, vt), signed_plane_gap(p + motion, vt)
    signed_delta = plane_a - plane_b
    secant = np.divide(plane_a, signed_delta, out=np.full(len(p), 0.5), where=np.abs(signed_delta) > 1e-10)
    secant = secant.clip(0, 1)
    scans = [np.sqrt(sampled_distance2(p + motion * t, vt)) for t in (0.25, 0.50, 0.75, secant[:, None, None])]
    minimum = np.minimum.reduce((start, end, *scans))
    return np.column_stack((base, *scans, minimum, plane_a * plane_b < 0, secant)).astype(np.float32)


class ContactMLP(nn.Module):
    def __init__(self, inputs, width, *, outputs=2):
        super().__init__()
        self.register_buffer("center", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.layers = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                    nn.Linear(width, outputs))

    def forward(self, values):
        return self.layers(((values - self.center) / self.scale).clamp(-12, 12))


def load_student(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    networks = {}
    for name, cfg in checkpoint["models"].items():
        network = ContactMLP(cfg["inputs"], cfg["width"]).to(device)
        network.load_state_dict(cfg["state_dict"])
        networks[name] = network.eval()
    return networks


class ClothContacts:
    """Generate swept candidates, aggregate local geometry, and independently certify steps."""

    def __init__(self, rest, edges, faces, pinned):
        self.edges = np.asfortranarray(edges, dtype=np.int32)
        self.faces = np.asfortranarray(faces, dtype=np.int32)
        self.pinned = np.asarray(pinned, dtype=bool)
        self.mesh = ipc.CollisionMesh(np.asfortranarray(rest, dtype=np.float64), self.edges, self.faces)
        self.broad_phase = ipc.SweepAndPrune()
        self.candidates = ipc.Candidates()
        self.ccd = ipc.TightInclusionCCD(conservative_rescaling=1.0)
        # Use the barrier distance for learning and complete swept CCD for certification.
        self.radius = CONTACT_M

    def is_safe(self, current, proposal):
        return bool(ipc.is_step_collision_free(self.mesh, np.asfortranarray(current, dtype=np.float64),
                                               np.asfortranarray(proposal, dtype=np.float64),
                                               0.0, self.broad_phase, self.ccd))

    @torch.inference_mode()
    def vertex_inputs(self, current, proposal, ranker):
        a = np.asfortranarray(current, dtype=np.float64)
        b = np.asfortranarray(proposal, dtype=np.float64)
        delta = (b - a) / self.radius
        movement = np.linalg.norm(delta, axis=1)
        self.candidates.build(self.mesh, a, b, self.radius / 2, self.broad_phase)
        summaries = []
        for kind, pairs in enumerate((self.candidates.fv_candidates, self.candidates.ee_candidates)):
            if kind == 0:
                ij = np.array([(p.vertex_id, p.face_id) for p in pairs], dtype=np.int32).reshape(-1, 2)
                vertices = np.column_stack((ij[:, 0], self.faces[ij[:, 1]]))
            else:
                ij = np.array([(p.edge0_id, p.edge1_id) for p in pairs], dtype=np.int32).reshape(-1, 2)
                vertices = self.edges[ij].reshape(-1, 4)
            ds = np.array([(p.compute_distance(a, self.edges, self.faces),
                            p.compute_distance(b, self.edges, self.faces)) for p in pairs]).reshape(-1, 2)
            d0, d1 = (np.sqrt(ds) / self.radius).T
            v = vertices.ravel()
            min_d0 = np.full(len(a), 8.0)
            min_d1 = np.full(len(a), 8.0)
            close = np.zeros(len(a))
            count = np.zeros(len(a))
            np.minimum.at(min_d0, v, np.repeat(d0, 4))
            np.minimum.at(min_d1, v, np.repeat(d1, 4))
            np.maximum.at(close, v, np.repeat(np.maximum(d0 - d1, 0), 4))
            np.add.at(count, v, np.repeat(np.minimum(d0, d1) <= 1.0, 4))
            scores = np.zeros((len(a), 2))
            if len(vertices):
                stencil = a[vertices] / self.radius
                features = np.column_stack((np.full(len(vertices), kind == 0), np.full(len(vertices), kind == 1),
                                            d0, d1, (stencil - stencil.mean(axis=1, keepdims=True)).reshape(-1, 12),
                                            delta[vertices].reshape(-1, 12)))
                encoded = torch.as_tensor(rank_inputs(features, swept=ranker.center.numel() > BASE_RANK_FEATURES),
                                          device=ranker.center.device)
                probability = ranker(encoded).sigmoid().cpu().numpy()
                np.maximum.at(scores, v, np.repeat(probability, 4, axis=0))
            summaries.extend((min_d0, min_d1, close, np.log1p(count), *scores.T))
        return np.column_stack((movement, delta, *summaries)).astype(np.float32)

    @torch.inference_mode()
    def neural_proposal(self, models, current, proposal):
        features = self.vertex_inputs(current, proposal, models["ranker"])
        corrector = models["corrector"]
        logits = corrector(torch.as_tensor(features, device=corrector.center.device)).sigmoid().cpu().numpy()
        # Expected fractional reduction leaves weak predictions close to identity.
        removal = logits[:, 0] * logits[:, 1]
        removal[self.pinned] = 0.0
        return (current + (proposal - current) * (1.0 - removal[:, None])).astype(proposal.dtype)

    def choose_step(self, models, current, proposal, fallback):
        if self.is_safe(current, proposal):
            return proposal, "proposal"
        corrected = self.neural_proposal(models, current, proposal)
        if self.is_safe(current, corrected):
            return corrected, "student"
        teacher = fallback()
        if self.is_safe(current, teacher):
            return teacher, "teacher"
        if not self.is_safe(current, current) or ipc.has_intersections(
                self.mesh, np.asfortranarray(current, dtype=np.float64), self.broad_phase):
            raise RuntimeError("Cannot certify a step from intersecting cloth")
        return current, "held"
