"""Replay common cloth controls with Newton MSS, XPBD and VBD baselines."""

from time import perf_counter

import newton
import numpy as np
import warp as wp

from robot_cloth_contact import PANDA_CONTACT_STIFFNESS


ACTIVE = int(newton.ParticleFlags.ACTIVE)
PINNED = ACTIVE | int(newton.ParticleFlags.KINEMATIC)


@wp.kernel
def set_pins(q: wp.array[wp.vec3], qd: wp.array[wp.vec3], flags: wp.array[wp.int32],
             targets: wp.array2d[wp.vec3], masks: wp.array2d[wp.int32], frame: int, alpha: float, decay: float):
    vertex = wp.tid()
    if masks[frame, vertex] != 0:
        flags[vertex] = PINNED
        if masks[frame - 1, vertex] != 0:
            q[vertex] = wp.lerp(targets[frame - 1, vertex], targets[frame, vertex], alpha)
        else:
            q[vertex] = wp.lerp(q[vertex], targets[frame, vertex], alpha)
        qd[vertex] = wp.vec3(0.0)
    else:
        flags[vertex] = ACTIVE
        qd[vertex] = qd[vertex] * decay


@wp.kernel
def pack_panda_contacts(
    q: wp.array[wp.vec3], flags: wp.array2d[wp.int32], frame: int,
    points: wp.array2d[wp.vec3], motion: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    radius: float, inv_dt: float, shape: int, count: wp.array[int],
    particles: wp.array[int], features: wp.array[wp.vec3i], shapes: wp.array[int],
    current: wp.array[wp.vec3], velocity: wp.array[wp.vec3], normal: wp.array[wp.vec3],
):
    vertex, part = wp.tid()
    outward = normals[vertex, part]
    if flags[frame, vertex] == 0 and wp.dot(q[vertex] - points[vertex, part], outward) < radius:
        slot = wp.atomic_add(count, 0, 1)
        particles[slot] = vertex
        features[slot] = wp.vec3i(vertex, -1, -1)
        shapes[slot] = shape
        current[slot] = points[vertex, part] - motion[vertex, part]
        velocity[slot] = motion[vertex, part] * inv_dt
        normal[slot] = outward


@wp.kernel
def advance_contact_points(count: wp.array[int], position: wp.array[wp.vec3],
                           velocity: wp.array[wp.vec3], dt: float):
    i = wp.tid()
    if i < count[0]:
        position[i] += velocity[i] * dt


class PandaSoftContacts:
    """Pass the common robot contact planes to Newton's native soft-contact solvers."""

    def __init__(self, data, shape, device):
        import torch

        from run_nedo_fold import MovingBodyContact
        from nedo.collision.body import BodyContactQuery

        self.shape = shape
        self.device = device
        self.torch_stream = wp.stream_to_torch(wp.get_stream(device))
        self.body = torch.as_tensor(data["body_positions"], dtype=torch.float32, device=device)
        faces = torch.as_tensor(data["body_faces"], dtype=torch.int32, device=device)
        rest = torch.as_tensor(data["rest"], dtype=torch.float32, device=device)
        samples = {}
        if data.get("body_surface_contacts", False):
            samples = {name: torch.as_tensor(data[name], dtype=torch.long, device=device)
                       for name in ("edges", "faces")}
        self.query = MovingBodyContact(BodyContactQuery(faces), rest, .025, **samples)
        planes = self.query.planes
        self.fields = [wp.from_torch(tensor, dtype=wp.vec3) for tensor in
                       (planes.collision_points, planes.collision_displacement, planes.collision_normals)]
        self.capacity = rest.shape[0] * planes.collision_points.shape[1]
        self.plane_shape = tuple(planes.collision_points.shape[:2])
        self.contacts = newton.Contacts(0, self.capacity, device=device)

    def prepare(self, state, masks, frame, dt):
        import torch

        with torch.cuda.stream(self.torch_stream):
            self.query.query(wp.to_torch(state.particle_q), self.body[frame], self.body[frame - 1])
        contacts = self.contacts
        contacts.soft_contact_count.zero_()
        wp.launch(pack_panda_contacts, self.plane_shape,
                  inputs=[state.particle_q, masks, frame, *self.fields, self.query.cull_radius, 1. / dt, self.shape,
                          contacts.soft_contact_count, contacts.soft_contact_particle, contacts.soft_contact_indices,
                          contacts.soft_contact_shape, contacts.soft_contact_body_pos, contacts.soft_contact_body_vel,
                          contacts.soft_contact_normal], device=self.device)

    def advance(self, dt):
        contacts = self.contacts
        wp.launch(advance_contact_points, self.capacity, inputs=[contacts.soft_contact_count,
                  contacts.soft_contact_body_pos, contacts.soft_contact_body_vel, dt], device=self.device)


def replay(data, method, iterations, substeps, steps, capture, *, steps_per_sample=1):
    rest, faces = data["rest"], data["faces"]
    dt = float(data["time_s"][1] - data["time_s"][0])
    device = "cuda:0"
    xpbd = method == "xpbd"
    mss = method == "mss"
    if steps % steps_per_sample:
        raise ValueError("The replay must contain whole output frames")
    sub_dt = dt / substeps
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0., -9.81, 0.))
    builder.add_cloth_mesh(pos=wp.vec3(0.), rot=wp.quat_identity(), scale=1., vel=wp.vec3(0.),
                           vertices=[wp.vec3(v) for v in rest], indices=faces.reshape(-1).tolist(),
                           density=.2, tri_ke=0. if mss else 20., tri_ka=0. if mss else 40., tri_kd=0.,
                           edge_ke=0. if mss else .002, edge_kd=0.,
                           add_springs=xpbd or mss, spring_ke=30., spring_kd=0.,
                           particle_radius=.0015)
    if method == "vbd":
        builder.color()
    robot = None
    if "body_positions" in data:
        # World-space contacts reference this slot for material and friction.
        material = builder.ShapeConfig(ke=PANDA_CONTACT_STIFFNESS, kd=0., kf=.005, mu=.45, is_visible=False,
                                       has_shape_collision=False, has_particle_collision=False)
        shape = builder.add_shape_sphere(-1, radius=.001, cfg=material, label="Panda contact material")
        robot = PandaSoftContacts(data, shape, device)
    model = builder.finalize(device=device)
    model.soft_contact_ke = 1000.
    model.soft_contact_mu = model.particle_mu = .45
    if xpbd:
        solver = newton.solvers.SolverXPBD(model, iterations=iterations)
    elif mss:
        model.particle_ke = 150.
        model.particle_kd = .005
        model.particle_kf = .005
        if robot is not None:
            model.soft_contact_kd = 0.
            model.soft_contact_kf = .005
        solver = newton.solvers.SolverSemiImplicit(model, enable_tri_contact=False)
    else:
        solver = newton.solvers.SolverVBD(model, iterations=iterations, particle_enable_self_contact=True,
                                        particle_self_contact_margin=.003, particle_self_contact_gap=.003,
                                        particle_vertex_contact_buffer_size=64, particle_edge_contact_buffer_size=128)
    state, next_state = model.state(), model.state()
    control = model.control(clone_variables=False)
    targets = wp.array(data["targets"], dtype=wp.vec3, device=device)
    masks = wp.array(data["masks"].astype(np.int32), dtype=wp.int32, device=device)
    poses = wp.empty((steps + 1) * len(rest), dtype=wp.vec3, device=device) if capture else None
    if capture:
        wp.copy(poses, state.particle_q, count=len(rest))
    times = np.empty(steps // steps_per_sample)
    wp.synchronize_device(device)
    begin = perf_counter()
    for frame in range(1, steps + 1):
        if robot is not None:
            robot.prepare(state, masks, frame, dt)
        for substep in range(substeps):
            wp.launch(set_pins, dim=len(rest), inputs=[state.particle_q, state.particle_qd, model.particle_flags,
                      targets, masks, frame, (substep + 1) / substeps, np.exp(-4 * sub_dt)], device=device)
            state.clear_forces()
            if method == "vbd":
                solver.rebuild_bvh(state)
            if robot is not None:
                robot.advance(sub_dt)
            solver.step(state, next_state, control, None if robot is None else robot.contacts, sub_dt)
            state, next_state = next_state, state
        if frame % steps_per_sample == 0:
            wp.synchronize_device(device)
            times[frame // steps_per_sample - 1] = (perf_counter() - begin) * 1000
        if capture:
            wp.copy(poses, state.particle_q, dest_offset=frame * len(rest), count=len(rest))
        if frame % steps_per_sample == 0:
            if capture:
                wp.synchronize_device(device)
            begin = perf_counter()
    return times, poses.numpy().reshape(steps + 1, len(rest), 3) if capture else None
