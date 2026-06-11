"""Numba CUDA kernels for XPBD cloth simulation."""

from __future__ import annotations

import math

from numba import cuda


@cuda.jit
def predict_positions_kernel(pos, vel, pos_pred, inv_mass, dt, gravity_y, num_particles):
    idx = cuda.grid(1)
    if idx >= num_particles:
        return

    if inv_mass[idx] == 0.0:
        pos_pred[idx, 0] = pos[idx, 0]
        pos_pred[idx, 1] = pos[idx, 1]
        pos_pred[idx, 2] = pos[idx, 2]
        return

    vel[idx, 1] += gravity_y * dt
    pos_pred[idx, 0] = pos[idx, 0] + vel[idx, 0] * dt
    pos_pred[idx, 1] = pos[idx, 1] + vel[idx, 1] * dt
    pos_pred[idx, 2] = pos[idx, 2] + vel[idx, 2] * dt


@cuda.jit
def reset_lambdas_kernel(lambdas, num_constraints):
    idx = cuda.grid(1)
    if idx < num_constraints:
        lambdas[idx] = 0.0


@cuda.jit
def solve_distance_xpbd_colored_kernel(
    pos_pred,
    inv_mass,
    constraints,
    rest_lengths,
    lambdas,
    constraint_priority,
    batch_indices,
    dt,
    compliance,
    min_priority,
):
    tid = cuda.grid(1)
    if tid >= batch_indices.shape[0]:
        return

    c_idx = batch_indices[tid]
    if constraint_priority[c_idx] < min_priority:
        return

    i = constraints[c_idx, 0]
    j = constraints[c_idx, 1]
    wi = inv_mass[i]
    wj = inv_mass[j]

    if wi + wj == 0.0:
        return

    dx = pos_pred[i, 0] - pos_pred[j, 0]
    dy = pos_pred[i, 1] - pos_pred[j, 1]
    dz = pos_pred[i, 2] - pos_pred[j, 2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist < 1e-12:
        return

    c = dist - rest_lengths[c_idx]
    alpha_tilde = compliance / (dt * dt)
    grad_x = dx / dist
    grad_y = dy / dist
    grad_z = dz / dist
    denom = wi + wj + alpha_tilde

    delta_lambda = (-c - alpha_tilde * lambdas[c_idx]) / denom
    lambdas[c_idx] += delta_lambda

    if wi > 0.0:
        pos_pred[i, 0] += wi * delta_lambda * grad_x
        pos_pred[i, 1] += wi * delta_lambda * grad_y
        pos_pred[i, 2] += wi * delta_lambda * grad_z
    if wj > 0.0:
        pos_pred[j, 0] -= wj * delta_lambda * grad_x
        pos_pred[j, 1] -= wj * delta_lambda * grad_y
        pos_pred[j, 2] -= wj * delta_lambda * grad_z


@cuda.jit
def solve_plane_collision_kernel(pos_pred, pos_old, inv_mass, ground_y, friction, num_particles):
    idx = cuda.grid(1)
    if idx >= num_particles or inv_mass[idx] == 0.0:
        return

    if pos_pred[idx, 1] < ground_y:
        dx = pos_pred[idx, 0] - pos_old[idx, 0]
        dz = pos_pred[idx, 2] - pos_old[idx, 2]
        scale = 1.0 - friction
        if scale < 0.0:
            scale = 0.0
        pos_pred[idx, 0] = pos_old[idx, 0] + dx * scale
        pos_pred[idx, 1] = ground_y
        pos_pred[idx, 2] = pos_old[idx, 2] + dz * scale


@cuda.jit
def solve_sphere_collision_kernel(
    pos_pred, pos_old, inv_mass, sphere, friction, margin, num_particles
):
    idx = cuda.grid(1)
    if idx >= num_particles or inv_mass[idx] == 0.0:
        return

    cx = sphere[0]
    cy = sphere[1]
    cz = sphere[2]
    radius = sphere[3] + margin

    px = pos_pred[idx, 0]
    py = pos_pred[idx, 1]
    pz = pos_pred[idx, 2]

    dx = px - cx
    dy = py - cy
    dz = pz - cz
    dist_sq = dx * dx + dy * dy + dz * dz
    if dist_sq >= radius * radius or dist_sq < 1e-12:
        return

    dist = math.sqrt(dist_sq)
    nx = dx / dist
    ny = dy / dist
    nz = dz / dist
    penetration = radius - dist

    vx = px - pos_old[idx, 0]
    vy = py - pos_old[idx, 1]
    vz = pz - pos_old[idx, 2]
    vn = vx * nx + vy * ny + vz * nz
    tx = vx - vn * nx
    ty = vy - vn * ny
    tz = vz - vn * nz

    scale = 1.0 - friction
    if scale < 0.0:
        scale = 0.0

    px = pos_old[idx, 0] + vn * nx + tx * scale + nx * penetration
    py = pos_old[idx, 1] + vn * ny + ty * scale + ny * penetration
    pz = pos_old[idx, 2] + vn * nz + tz * scale + nz * penetration

    pos_pred[idx, 0] = px
    pos_pred[idx, 1] = py
    pos_pred[idx, 2] = pz


@cuda.jit
def update_velocity_kernel(pos, vel, pos_pred, dt, damping, max_velocity, num_particles):
    idx = cuda.grid(1)
    if idx >= num_particles:
        return

    vx = (pos_pred[idx, 0] - pos[idx, 0]) / dt
    vy = (pos_pred[idx, 1] - pos[idx, 1]) / dt
    vz = (pos_pred[idx, 2] - pos[idx, 2]) / dt

    speed = math.sqrt(vx * vx + vy * vy + vz * vz)
    if speed > max_velocity:
        scale = max_velocity / speed
        vx *= scale
        vy *= scale
        vz *= scale

    vel[idx, 0] = vx * damping
    vel[idx, 1] = vy * damping
    vel[idx, 2] = vz * damping

    pos[idx, 0] = pos_pred[idx, 0]
    pos[idx, 1] = pos_pred[idx, 1]
    pos[idx, 2] = pos_pred[idx, 2]


@cuda.jit
def compute_particle_priority_kernel(
    pos,
    priority,
    gaze_point,
    hand_point,
    sphere,
    sphere_enabled,
    gaze_radius,
    hand_radius,
    contact_radius,
    gaze_weight,
    hand_weight,
    contact_weight,
    height_weight,
    num_particles,
):
    idx = cuda.grid(1)
    if idx >= num_particles:
        return

    px = pos[idx, 0]
    py = pos[idx, 1]
    pz = pos[idx, 2]

    gx = px - gaze_point[0]
    gy = py - gaze_point[1]
    gz = pz - gaze_point[2]
    gaze_dist_sq = gx * gx + gy * gy + gz * gz
    gaze_term = math.exp(-gaze_dist_sq / max(gaze_radius * gaze_radius, 1e-8))

    hx = px - hand_point[0]
    hy = py - hand_point[1]
    hz = pz - hand_point[2]
    hand_dist_sq = hx * hx + hy * hy + hz * hz
    hand_term = math.exp(-hand_dist_sq / max(hand_radius * hand_radius, 1e-8))

    contact_term = 0.0
    if sphere_enabled != 0:
        sx = px - sphere[0]
        sy = py - sphere[1]
        sz = pz - sphere[2]
        sphere_dist = math.sqrt(sx * sx + sy * sy + sz * sz)
        surface_dist = abs(sphere_dist - sphere[3])
        contact_term = math.exp(
            -(surface_dist * surface_dist) / max(contact_radius * contact_radius, 1e-8)
        )

    height_term = 0.0
    if py < hand_point[1]:
        height_term = min(1.0, (hand_point[1] - py) / max(hand_radius, 1e-8))

    value = (
        gaze_weight * gaze_term
        + hand_weight * hand_term
        + contact_weight * contact_term
        + height_weight * height_term
    )
    if value > 1.0:
        value = 1.0
    priority[idx] = value


@cuda.jit
def compute_constraint_priority_kernel(particle_priority, constraints, constraint_priority, n):
    idx = cuda.grid(1)
    if idx >= n:
        return

    i = constraints[idx, 0]
    j = constraints[idx, 1]
    pi = particle_priority[i]
    pj = particle_priority[j]
    if pi > pj:
        constraint_priority[idx] = pi
    else:
        constraint_priority[idx] = pj
