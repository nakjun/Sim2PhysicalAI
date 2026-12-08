"""Build a two-step, single-site Panda fold and measure its cloth layers."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from run_nedo_robot_demo import (
    ARMS, OUTPUT as ORIGINAL, TABLE_X, TABLE_Y, TABLE_Z, arm_indices, build_scene, load_mujoco, simulate, to_world,
)


OUTPUT = ORIGINAL / "four-layer"
BASES = ((0.02, 0.60), (-0.15, -0.55))
SIDE = 0.60
# Rounded fold allowances in material coordinates. The second turn carries both first-fold layers.
HINGE_X, HINGE_Z = 0.014, 0.019
METHODS = {"fixed10": "GT (NeDO)", "warm6": "Ours with NeDO", "warm1": "Ours"}
CCD_LIMIT = 10_000


class Schedule(NamedTuple):
    a_start: float
    a_folded: float
    a_released: float
    a_clear: float
    b_touch: float
    b_start: float
    b_folded: float
    b_released: float
    end: float


SCHEDULE = Schedule(0.32, 1.95, 2.17, 2.70, 3.23, 3.42, 5.16, 5.42, 6.00)


def blend(time, start, stop):
    u = np.clip((time - start) / (stop - start), 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def sheet(resolution):
    axis = np.linspace(-SIDE / 2, SIDE / 2, resolution)
    axis[resolution // 2] = 0
    x, z = np.meshgrid(axis, axis, indexing="ij")
    rest = np.column_stack((x.ravel(), np.zeros(x.size), z.ravel()))
    ids = np.arange(len(rest)).reshape(x.shape)
    a, b, c, d = ids[:-1, :-1], ids[1:, :-1], ids[:-1, 1:], ids[1:, 1:]
    faces = np.stack((np.stack((a, c, d), -1), np.stack((a, d, b), -1)), -2).reshape(-1, 3)
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    return rest, faces, edges


def rounded_fold(points, axis, angle, allowance, height):
    """Sweep a circular bend, then continue tangentially along its outgoing leg."""
    result = points.copy()
    if angle == 0:
        return result
    moving = points[:, axis] > 0
    u = points[moving, axis]
    offset = points[moving, 1] - height
    theta = angle * np.minimum(u / allowance, 1)
    straight = np.maximum(u - allowance, 0)
    radius = allowance / angle
    result[moving, axis] = (radius - offset) * np.sin(theta) + straight * np.cos(angle)
    result[moving, 1] = (height + 2 * radius * np.sin(theta / 2)**2
                         + offset * np.cos(theta) + straight * np.sin(angle))
    return result


def choreography(rest, time):
    angles = np.pi * np.column_stack((blend(time, SCHEDULE.a_start, SCHEDULE.a_folded),
                                      blend(time, SCHEDULE.b_start, SCHEDULE.b_folded)))
    first = np.array([rounded_fold(rest, 0, angle, HINGE_X, 0.0) for angle in angles[:, 0]])
    first_final = first[-1]
    stack_height = first_final[:, 1].max()
    positions = np.array([rounded_fold(points, 2, angle, HINGE_Z, stack_height)
                          for points, angle in zip(first, angles[:, 1])])

    def nearest(mesh, point):
        return int(np.argmin(np.linalg.norm(mesh - point, axis=1)))

    grip_a = nearest(rest, [0.30, 0, -0.15])
    grip_b_top = nearest(rest, [0.1875, 0, 0.16875])
    grip_b_bottom = nearest(rest, [-0.1875 + HINGE_X, 0, rest[grip_b_top, 2]])
    # The second jaw grips the local stack at one site. The two material nodes are a fixture idealization.
    grip = np.array([grip_a, grip_b_top, grip_b_bottom])
    commands, jaw, active = arm_commands(first, positions, grip[:2], time)
    return positions, angles, grip, commands, jaw, active


def arm_commands(first, positions, top_grip, time):
    _, a_done, a_open, a_clear, b_touch, b_start, b_done, b_open, end = SCHEDULE
    grip_a, grip_b_top = top_grip
    a_retreat = np.array([-0.28, 0.185, -0.25])
    b_ready = first[-1, grip_b_top] + [0, 0.16, 0]
    b_retreat = np.array([-0.17, 0.19, 0.16])
    a_path, b_path = first[:, grip_a].copy(), positions[:, grip_b_top].copy()
    a_mix = blend(time, a_open, a_clear)[:, None]
    a_path += a_mix * (a_retreat - a_path)
    b_mix = 1 - blend(time, a_clear, b_touch)[:, None]
    b_path += b_mix * (b_ready - b_path)
    b_mix = blend(time, b_open, end)[:, None]
    b_path += b_mix * (b_retreat - b_path)
    jaw = np.column_stack((12.75 + 242.25 * blend(time, a_done + 0.08, a_open),
                           255 - 242.25 * blend(time, b_touch, b_start) + 242.25 * blend(time, b_done + 0.10, b_open)))
    active = np.select([time < a_open, (time >= b_start) & (time < b_open)], [1, 2], default=0).astype(np.int8)
    return to_world(np.stack((a_path, b_path), axis=1)), jaw, active


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def probe_columns(positions, faces, low, high, count=7):
    """Interpolate vertical ray hits through projected triangles at an interior grid of points."""
    x, z = np.meshgrid(np.linspace(low[0], high[0], count), np.linspace(low[1], high[1], count), indexing="ij")
    rays = np.column_stack((x.ravel(), z.ravel()))
    flat = positions[faces][..., [0, 2]]
    a = flat[:, 1] - flat[:, 0]
    b = flat[:, 2] - flat[:, 0]
    determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    valid = np.abs(determinant) > 1e-12
    a, b, determinant = a[valid], b[valid], determinant[valid]
    delta = rays[:, None, :] - flat[valid, 0]
    u = (delta[..., 0] * b[:, 1] - delta[..., 1] * b[:, 0]) / determinant
    v = (a[:, 0] * delta[..., 1] - a[:, 1] * delta[..., 0]) / determinant
    meets = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    heights = positions[faces[valid], 1]
    all_y = (1 - u - v) * heights[:, 0] + u * heights[:, 1] + v * heights[:, 2]
    columns = []
    for y, hit in zip(all_y, meets):
        y = np.sort(y[hit])
        # Shared projected triangle edges can report one physical hit twice.
        columns.append(y[np.r_[True, np.diff(y) > 1e-5]] if len(y) else y)
    return columns


def stack_summary(positions, faces, after_first):
    limits = ((-0.235, -0.226), (-0.063, 0.226)) if after_first else ((-0.235, -0.224), (-0.063, -0.067))
    columns = probe_columns(positions, faces, *limits)
    target = 2 if after_first else 4
    good = [value for value in columns if len(value) == target]
    return {
        "probe_count": len(columns), "layer_count_histogram": {int(n): sum(len(y) == n for y in columns)
                                                                for n in sorted({len(y) for y in columns})},
        "expected_layer_count": target, "probes_with_expected_layers": len(good),
        "median_layer_heights_mm": (np.median(good, axis=0) * 1000).tolist() if good else [],
        "minimum_layer_gap_mm": 1000 * float(np.diff(good, axis=1).min()) if good else None,
        "probe_corners_cloth_xz_m": limits,
    }


def audit_reference(positions, rest, faces, edges):
    from check_nedo_fold import ipc

    mesh = ipc.CollisionMesh(rest, edges.astype(np.int32), faces.astype(np.int32))
    broad = ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(max_iterations=CCD_LIMIT, conservative_rescaling=1.0)
    intersections = [i for i, x in enumerate(positions) if ipc.has_intersections(mesh, x, broad)]
    bad = set(intersections)
    unsafe = [i for i in range(1, len(positions)) if i in bad or i - 1 in bad or (
        not np.array_equal(positions[i-1], positions[i])
        and not ipc.is_step_collision_free(mesh, positions[i-1], positions[i], 0.0, broad, ccd)
    )]
    return {"poses_checked": len(positions), "segments_checked": len(positions) - 1, "ccd_max_iterations": CCD_LIMIT,
            "pose_intersections_frames": intersections, "unsafe_committed_frame_segments": unsafe}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=OUTPUT)
    args.add_argument("--resolution", type=int, default=33)
    args.add_argument("--reference-only", action="store_true")
    options = args.parse_args()
    if options.resolution < 17 or options.resolution % 2 == 0:
        args.error("resolution must be odd and at least 17")
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    time = np.arange(round(SCHEDULE.end * 300) + 1) / 300
    rest, faces, edges = sheet(options.resolution)
    positions, angles, grip, commands, jaw, active = choreography(rest, time)
    a_done_frame = int(np.searchsorted(time, SCHEDULE.a_folded))
    reference = {"after_first": stack_summary(positions[a_done_frame], faces, True),
                 "after_second": stack_summary(positions[-1], faces, False)}
    print(json.dumps(reference), flush=True)
    np.savez_compressed(output / "fold_reference.npz", rest=rest, faces=faces, edges=edges, positions=positions,
                        time_s=time, angle_rad=angles, grip_ids=grip, active_arm=active, schedule_s=SCHEDULE)
    if not options.reference_only:
        mj = load_mujoco()
        asset = ORIGINAL / "menagerie" / "franka_emika_panda"
        scene = build_scene(asset, output, bases=BASES)
        model = mj.MjModel.from_xml_path(str(scene))
        motion, metrics = simulate(mj, model, [arm_indices(mj, model, name) for name in ARMS], time, commands,
                                   jaw_command=jaw)
        metrics.update({"bases_xy_m": BASES, "support_x_m": TABLE_X, "support_y_m": TABLE_Y,
                        "support_height_m": TABLE_Z, "arm_order": ARMS})
        np.savez_compressed(output / "robot_motion.npz", **motion, active_arm=active, jaw_command=jaw)
        write_json(output / "robot_metrics.json", metrics)
        print(json.dumps(metrics), flush=True)
    reference["ccd"] = audit_reference(positions, rest, faces, edges)
    write_json(output / "reference_metrics.json", reference)
    print(json.dumps(reference["ccd"]), flush=True)


if __name__ == "__main__":
    main()
