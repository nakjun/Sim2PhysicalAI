"""Replay common cloth controls with Newton MSS, XPBD and VBD baselines."""

from time import perf_counter

import newton
import numpy as np
import warp as wp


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
    model = builder.finalize(device=device)
    model.soft_contact_ke = 1000.
    model.soft_contact_mu = model.particle_mu = .45
    if xpbd:
        solver = newton.solvers.SolverXPBD(model, iterations=iterations)
    elif mss:
        model.particle_ke = 150.
        model.particle_kd = .005
        model.particle_kf = .005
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
        for substep in range(substeps):
            wp.launch(set_pins, dim=len(rest), inputs=[state.particle_q, state.particle_qd, model.particle_flags,
                      targets, masks, frame, (substep + 1) / substeps, np.exp(-4 * sub_dt)], device=device)
            state.clear_forces()
            if method == "vbd":
                solver.rebuild_bvh(state)
            solver.step(state, next_state, control, None, sub_dt)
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
