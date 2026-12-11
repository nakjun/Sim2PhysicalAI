"""Accumulate cloth energy gradients in a fixed per-vertex order."""

import torch
import warp as wp

from nedo.energy.kernels import (stretching, bending, vertex_gradient, _vt_cull_and_closest,
                                 _ee_cull_and_closest, _cloth_contact_terms)
from nedo.energy.physical import Energy, _stretching_coefficients
from nedo.warp_utils import warp_stream


@wp.kernel(enable_backward=False)
def elastic_contributions(x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float],
                          area: wp.array[float], hinges: wp.array2d[wp.int32], weight: wp.array[float],
                          mu: float, bulk: float, slope: float, values: wp.array[wp.vec3]):
    index = wp.tid()
    if index < faces.shape[0]:
        i, j, k = faces[index, 0], faces[index, 1], faces[index, 2]
        _, a, b = stretching(x[j] - x[i], x[k] - x[i], dm[index, 0, 0], dm[index, 1, 0],
                             dm[index, 0, 1], dm[index, 1, 1], area[index], mu, bulk, slope, False, True)
        values[3 * index] = -a - b
        values[3 * index + 1] = a
        values[3 * index + 2] = b
    if index < hinges.shape[0]:
        _, a, b, c, d = bending(x[hinges[index, 0]], x[hinges[index, 1]], x[hinges[index, 2]],
                                x[hinges[index, 3]], weight[index], False, True)
        offset = 3 * faces.shape[0] + 4 * index
        values[offset] = a
        values[offset + 1] = b
        values[offset + 2] = c
        values[offset + 3] = d


@wp.kernel(enable_backward=False)
def contact_contributions(x: wp.array[wp.vec3], previous: wp.array[wp.vec3], ids: wp.array2d[wp.int64],
                          vt_count: int, radius: float, stiffness: float, friction: float, epsilon: float,
                          edge_epsilon: float, offset: int, values: wp.array[wp.vec3]):
    pair = wp.tid()
    vertices = wp.vec4i(int(ids[pair, 0]), int(ids[pair, 1]), int(ids[pair, 2]), int(ids[pair, 3]))
    weights = wp.vec4(0.0)
    hit = bool(False)
    separation = wp.vec3(0.0)
    if pair < vt_count:
        hit, separation, bary = _vt_cull_and_closest(x[vertices[0]], x[vertices[1]], x[vertices[2]],
                                                   x[vertices[3]], radius)
        weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
    else:
        hit, separation, st = _ee_cull_and_closest(x[vertices[0]], x[vertices[1]], x[vertices[2]],
                                                 x[vertices[3]], radius, edge_epsilon)
        weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
    force = wp.vec3(0.0)
    if hit:
        active, _, _, normal, slip = _cloth_contact_terms(separation, vertices, weights, x, previous,
                                                         radius, stiffness, friction, epsilon)
        if active:
            force = normal + slip
    for corner in range(4):
        values[offset + 4 * pair + corner] = weights[corner] * force


@wp.kernel(enable_backward=False)
def ordered_sum(values: wp.array[wp.vec3], order: wp.array[wp.int64], offsets: wp.array[wp.int64],
                gradient: wp.array[wp.vec3]):
    vertex = wp.tid()
    total = gradient[vertex]
    for index in range(int(offsets[vertex]), int(offsets[vertex + 1])):
        total += values[order[index]]
    gradient[vertex] = total


class DeterministicClothEnergy(Energy):
    def __init__(self, model, config):
        faces = model.faces.detach().cpu()
        share = model.face_area.detach().cpu() / 3.
        vertex_area = torch.zeros(len(model.rest), dtype=share.dtype)
        for corner in range(3):
            vertex_area.index_add_(0, faces[:, corner], share)
        model.vertex_mass.copy_((vertex_area * model.material.density).to(model.rest.device))
        super().__init__(model, config)
        if model.tets is not None:
            raise ValueError("Ordered cloth gradients require a triangle mesh")
        self.elastic_vertices = torch.cat((model.faces.flatten(), model.bending_indices.flatten())).long()
        self.pairs = None

    def set_contacts(self, pairs):
        if pairs is self.pairs:
            return
        model = self.model
        vt_order = (pairs.vertex_ids.long() * len(model.faces) + pairs.face_ids).argsort(stable=True)
        vt = torch.cat((pairs.vertex_ids[vt_order, None].long(), model.faces[pairs.face_ids[vt_order].long()]), dim=1)
        first = torch.minimum(pairs.edge_a, pairs.edge_b).long()
        second = torch.maximum(pairs.edge_a, pairs.edge_b).long()
        ee_order = (first * len(model.edges) + second).argsort(stable=True)
        ee = torch.cat((model.edges[first[ee_order]], model.edges[second[ee_order]]), dim=1)
        self.contact_vertices = torch.cat((vt, ee)).contiguous()
        self.vt_count = len(vt)
        vertices = torch.cat((self.elastic_vertices, self.contact_vertices.flatten()))
        self.order = vertices.argsort(stable=True)
        counts = torch.bincount(vertices, minlength=len(model.rest))
        self.offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        self.contributions = model.rest.new_empty((len(vertices), 3))
        self.pairs = pairs

    def gradient(self, candidate, inertial, current, body_contact=None, *, cloth_pairs,
                 cloth_stiffness=None, body_stiffness=None, pair_counts=None):
        if pair_counts is not None:
            raise ValueError("Ordered gradients require compact contact pairs")
        self.set_contacts(cloth_pairs)
        model, config, material = self.model, self.model.config, self.model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        friction = material.friction if material.cloth_friction is None else material.cloth_friction
        mass, faces, dm, area, hinges, bending_weight, _ = self.static
        body = ([self._empty_planes] * 3 if body_contact is None else
                [(t, wp.vec3) for t in (body_contact.collision_points, body_contact.collision_displacement,
                                       body_contact.collision_normals)])
        gradient = torch.empty_like(candidate)
        x, previous, values = (candidate, wp.vec3), (current, wp.vec3), (self.contributions, wp.vec3)
        epsilon = config.friction_eps * config.dt
        bulk, slope = _stretching_coefficients(material)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(vertex_gradient, len(candidate), inputs=[
                x, (inertial, wp.vec3), previous, mass, config.dt, config.gravity, *body,
                config.body_contact_radius, body_k, material.friction, epsilon, (gradient, wp.vec3)])
            self.launcher.launch(elastic_contributions, max(len(model.faces), len(model.bending_indices)), inputs=[
                x, faces, dm, area, hinges, bending_weight, material.tri_ke, bulk, slope, values])
            if len(self.contact_vertices):
                self.launcher.launch(contact_contributions, len(self.contact_vertices), inputs=[
                    x, previous, self.contact_vertices, self.vt_count, config.cloth_contact_radius, cloth_k,
                    friction, epsilon, self.solver_config.edge_eps, len(self.elastic_vertices), values])
            self.launcher.launch(ordered_sum, len(candidate), inputs=[values, self.order, self.offsets, (gradient, wp.vec3)])
        return gradient
