"""Use Newton's VBD vertex solve inside the NeDO cloth time step."""

import numpy as np
import torch
import warp as wp

import newton
from newton._src.solvers.vbd.particle_vbd_kernels import solve_elasticity
from nedo.energy import StitchEnergy
from nedo.energy.contact import contact_potential, friction_work
from nedo.energy.kernels import _cloth_contact_terms, _resolve_cloth_pair
from nedo.warp_utils import from_torch, warp_stream


@wp.func
def contact_block(normal: wp.vec3, relative: wp.vec3, penetration: float, radius: float,
                  stiffness: float, friction: float, epsilon: float):
    """PSD local block with the normal, friction load and closest weights frozen."""
    normal_outer = wp.outer(normal, normal)
    tangent_projection = wp.identity(n=3, dtype=float) - normal_outer
    load = friction * stiffness * penetration * penetration / radius
    hessian = (2.0 * stiffness * penetration / radius) * normal_outer
    tangent = tangent_projection * relative
    slip = wp.length(tangent)
    if slip > 0.0:
        direction = tangent / slip
        direction_outer = wp.outer(direction, direction)
        ratio = wp.min(slip / epsilon, 1.0)
        radial = 2.0 * load * (1.0 - ratio) / epsilon
        tangential = load * ratio * (2.0 - ratio) / slip
        hessian += tangential * (tangent_projection - direction_outer) + radial * direction_outer
    else:
        hessian += (2.0 * load / epsilon) * tangent_projection
    return hessian


@wp.kernel(enable_backward=False)
def assemble_contact_blocks(
    x: wp.array[wp.vec3], previous: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
    colors: wp.array[wp.int32], color: int, radius: float, stiffness: float, friction: float, epsilon: float,
    edge_epsilon: float, forces: wp.array[wp.vec3], hessians: wp.array[wp.mat33],
):
    pair = wp.tid()
    hit, separation, ids, weights = _resolve_cloth_pair(
        pair, vertices.shape[0], x, faces, edges, vertices, face_ids, edge_a, edge_b, radius, edge_epsilon,
    )
    if not hit:
        return
    active, _, _, normal_gradient, slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, previous, radius, stiffness, friction, epsilon,
    )
    distance = wp.length(separation)
    if not active or distance <= 0.0:
        return

    relative = wp.vec3(0.0)
    for corner in range(4):
        relative += weights[corner] * (x[ids[corner]] - previous[ids[corner]])
    hessian = contact_block(separation / distance, relative, radius - distance, radius, stiffness, friction, epsilon)
    gradient = normal_gradient + slip_gradient
    for corner in range(4):
        vertex = ids[corner]
        if colors[vertex] == color:
            weight = weights[corner]
            wp.atomic_add(forces, vertex, -weight * gradient)
            wp.atomic_add(hessians, vertex, weight * weight * hessian)


@wp.kernel(enable_backward=False)
def assemble_body_blocks(
    ids: wp.array[wp.int32], x: wp.array[wp.vec3], previous: wp.array[wp.vec3], points: wp.array2d[wp.vec3],
    motion: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], radius: float, stiffness: float, friction: float,
    epsilon: float, forces: wp.array[wp.vec3], hessians: wp.array[wp.mat33],
):
    vertex = ids[wp.tid()]
    for surface in range(points.shape[1]):
        normal = normals[vertex, surface]
        gap = wp.dot(x[vertex] - points[vertex, surface], normal)
        _, load = contact_potential(gap, radius, stiffness)
        if load > 0.0:
            relative = x[vertex] - previous[vertex] - motion[vertex, surface]
            _, slip_gradient = friction_work(relative, normal, friction * load, epsilon)
            forces[vertex] += load * normal - slip_gradient
            hessians[vertex] += contact_block(normal, relative, radius - gap, radius, stiffness, friction, epsilon)


@wp.kernel(enable_backward=False)
def accept_color(ids: wp.array[wp.int32], displacement: wp.array[wp.vec3], candidate: wp.array[wp.vec3]):
    vertex = ids[wp.tid()]
    candidate[vertex] += displacement[vertex]
    displacement[vertex] = wp.vec3(0.0)


@wp.kernel(enable_backward=False)
def prepare_particles(inertial: wp.array[wp.vec3], pinned: wp.array[wp.bool], gravity_shift: wp.vec3,
                      free_flags: int, pinned_flags: int, inertia: wp.array[wp.vec3], flags: wp.array[wp.int32]):
    vertex = wp.tid()
    inertia[vertex] = inertial[vertex] + gravity_shift
    flags[vertex] = pinned_flags if pinned[vertex] else free_flags


class SharedVBD:
    """Run one Newton color sweep per NeDO iteration, with NeDO contact and DAT."""

    def __init__(self, host):
        self.host = host
        self.base_prepare = host.prepare
        mesh = host.model
        if mesh.tets is not None:
            raise ValueError("Shared VBD currently supports triangle cloth")
        if isinstance(host.energy, StitchEnergy):
            raise ValueError("Shared VBD currently supports cloth without stitch or attachment energies")
        material = mesh.material
        rest = mesh.rest.cpu().numpy()
        faces = mesh.faces.cpu().numpy()
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0., -mesh.config.gravity, 0.))
        builder.add_cloth_mesh(
            pos=wp.vec3(0.), rot=wp.quat_identity(), scale=1., vel=wp.vec3(0.),
            vertices=[wp.vec3(v) for v in rest], indices=faces.reshape(-1).tolist(), density=material.density,
            tri_ke=material.tri_ke, tri_ka=material.tri_ka, tri_kd=0., edge_ke=material.edge_ke, edge_kd=0.,
        )
        builder.color(include_bending=True)
        model = builder.finalize(device=str(mesh.rest.device))
        np.testing.assert_array_equal(model.tri_indices.numpy(), faces)
        np.testing.assert_allclose(model.particle_mass.numpy(), mesh.vertex_mass.cpu().numpy(), rtol=2e-4, atol=1e-9)
        self.inverse_rest = mesh.dm_inverse.contiguous()
        model.particle_mass = from_torch(mesh.vertex_mass)
        model.tri_poses = from_torch(self.inverse_rest, dtype=wp.mat22)
        model.tri_areas = from_torch(mesh.face_area)
        model.edge_rest_angle.zero_()  # NeDO's hinge energy uses zero as its rest angle.
        self.edges = mesh.edges.int().contiguous()
        self.edge_indices = from_torch(self.edges)
        self.faces = model.tri_indices
        self.vbd = newton.solvers.SolverVBD(model, iterations=1, particle_enable_tile_solve=False)
        self.model = model
        self.gravity_shift = wp.vec3(0., -mesh.config.gravity * mesh.config.dt**2, 0.)
        self.inertia = self.vbd.inertia
        self.free_flags = int(newton.ParticleFlags.ACTIVE)
        self.pinned_flags = self.free_flags | int(newton.ParticleFlags.KINEMATIC)
        self.device = str(mesh.rest.device)

    @torch.no_grad()
    def prepare(self, state, control):
        self.base_prepare(state, control)
        with wp.ScopedStream(warp_stream(state.positions.device), sync_enter=False, sync_exit=False):
            wp.launch(prepare_particles, self.model.particle_count, inputs=[
                from_torch(state.inertial, dtype=wp.vec3), from_torch(self.host.model.pinned), self.gravity_shift,
                self.free_flags, self.pinned_flags, self.inertia, self.model.particle_flags,
            ], device=self.device)

    @torch.no_grad()
    def iterate(self, state, control, *, body_stiffness=None, cloth_stiffness=None, compute_energy=False):
        host, vbd, model = self.host, self.vbd, self.model
        physics, material = host.model.config, host.model.material
        candidate = state.candidate.clone()
        x = from_torch(candidate, dtype=wp.vec3)
        prev = from_torch(state.positions, dtype=wp.vec3)
        pairs = state.collision_snapshot.contacts
        pair_args = [from_torch(tensor) for tensor in pairs.tensors()]
        pair_count = len(pairs.vertex_ids) + len(pairs.edge_a)
        friction = material.friction if material.cloth_friction is None else material.cloth_friction
        cloth_k = physics.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        body_k = physics.body_contact_stiffness if body_stiffness is None else body_stiffness
        epsilon = physics.friction_eps * physics.dt
        body = state.body_contact
        body_arrays = ([] if body is None else
                       [from_torch(tensor, dtype=wp.vec3) for tensor in
                        (body.collision_points, body.collision_displacement, body.collision_normals)])
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            for color, ids in enumerate(model.particle_color_groups):
                vbd.particle_forces.zero_()
                vbd.particle_hessians.zero_()
                if pair_count and cloth_k:
                    wp.launch(assemble_contact_blocks, pair_count, inputs=[
                        x, prev, self.faces, self.edge_indices, *pair_args, model.particle_colors, color,
                        physics.cloth_contact_radius, cloth_k, friction, epsilon, host.config.edge_eps,
                        vbd.particle_forces, vbd.particle_hessians,
                    ], device=self.device)
                if body_arrays and body_k:
                    wp.launch(assemble_body_blocks, ids.size, inputs=[
                        ids, x, prev, *body_arrays, physics.body_contact_radius, body_k, material.friction,
                        epsilon, vbd.particle_forces, vbd.particle_hessians,
                    ], device=self.device)
                wp.launch(solve_elasticity, ids.size, inputs=[
                    physics.dt, ids, prev, x, model.particle_mass, self.inertia, model.particle_flags,
                    model.tri_indices, model.tri_poses, model.tri_materials, model.tri_areas,
                    model.edge_indices, model.edge_rest_angle, model.edge_rest_length, model.edge_bending_properties,
                    model.tet_indices, model.tet_poses, model.tet_materials, vbd.particle_adjacency,
                    vbd.particle_forces, vbd.particle_hessians, model.particle_world,
                ], outputs=[vbd.particle_displacements, None], device=self.device)
                wp.launch(accept_color, ids.size, inputs=[ids, vbd.particle_displacements, x], device=self.device)
        return host.evaluate_update(state, control, (candidate - state.candidate)[None], state.history,
                                    body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
                                    compute_energy=compute_energy)


def attach_shared_vbd_solver(solver):
    integration = SharedVBD(solver)
    solver.prepare = integration.prepare
    solver.iterate = integration.iterate
    return solver


def attach_shared_vbd(sim):
    attach_shared_vbd_solver(sim.solver)
    return sim
