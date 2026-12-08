"""Prepare a full VTO T-shirt and a two-grasp MuJoCo robot handover."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from build_nedo_endtoend import OUTPUT as ENDTOEND, SOURCES, mesh_for
from run_nedo_robot_demo import ARMS, OUTPUT as ROBOT, TABLE_X, TABLE_Y, TABLE_Z, arm_indices, build_scene, load_mujoco, simulate
from run_nedo_robot_four_layer import BASES, SCHEDULE, arm_commands, blend, rounded_fold, write_json


SCENE = ROBOT / "tshirt-quarter-fold"
SOURCE = ENDTOEND / "sources" / "vto-tshirt.obj"
HINGES = (0.043, 0.055)
SURFACE_DEPTH_M = 0.022


def nearby_layers(positions, site, radius):
    radial = np.linalg.norm(positions[:, [0, 2]] - site, axis=1)
    nearby = np.flatnonzero(radial < radius)
    if len(nearby) < 2:
        raise ValueError("The garment lacks a front and back node within the grasp radius")
    heights = positions[nearby, 1]
    high, low = heights.max(), heights.min()
    if high - low < .005:
        raise ValueError("A grasp site must cover a front and a back surface")
    groups = [nearby[heights >= (low + high) / 2], nearby[heights < (low + high) / 2]]
    return [int(nodes[np.argmin(radial[nodes])]) for nodes in groups]


def reference_scene(source, destination):
    from build_public_double_folds import guide_vertices, layer_check
    from check_nedo_fold import ipc

    raw, faces, original_vertices = mesh_for(source, None, 1350)
    rest = raw[:, [0, 2, 1]].copy()
    rest[:, [0, 2]] *= .58 / np.ptp(rest[:, [0, 2]], axis=0).max()
    rest[:, 1] = SURFACE_DEPTH_M * (rest[:, 1] - rest[:, 1].min()) / np.ptp(rest[:, 1])
    rest = rest.astype(np.float32).astype(np.float64)
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    time = np.arange(round(SCHEDULE.end * 300) + 1) / 300
    a = np.pi * blend(time, SCHEDULE.a_start, SCHEDULE.a_folded)
    b = np.pi * blend(time, SCHEDULE.b_start, SCHEDULE.b_folded)
    first = np.stack([rounded_fold(rest, 0, angle, HINGES[0], SURFACE_DEPTH_M) for angle in a])
    landed = first[-1]
    positions = np.stack([rounded_fold(x, 2, angle, HINGES[1], landed[:, 1].max()) for x, angle in zip(first, b)])
    grip_a = nearby_layers(rest, np.array([.173, -.133]), .049)
    grip_b = []
    for half in (rest[:, 0] >= 0, rest[:, 0] < 0):
        group = np.flatnonzero(half)
        grip_b.extend(map(int, group[nearby_layers(landed[group], np.array([-.09, .135]), .046)]))
    grip_b.sort(key=lambda i: landed[i, 1], reverse=True)
    top_grip = np.array([grip_a[0], grip_b[0]])
    grip_ids = np.asarray([*grip_a, *grip_b])
    guides = np.zeros(len(rest), dtype=bool)
    for half in (rest[:, 1] <= np.median(rest[:, 1]), rest[:, 1] > np.median(rest[:, 1])):
        guides[half] = guide_vertices(rest[half], .055)
    guides[grip_ids] = False
    commands, jaw, active = arm_commands(first, positions, top_grip, time)
    masks = np.where((time < SCHEDULE.a_released)[:, None], rest[:, 0] <= 0, rest[:, 2] <= 0) | guides
    masks[np.ix_(active == 1, grip_a)] = True
    masks[np.ix_(active == 2, grip_b)] = True

    ipc.set_logger_level(ipc.LoggerLevel.error)
    mesh = ipc.CollisionMesh(rest, edges.astype(np.int32), faces.astype(np.int32))
    broad = ipc.SweepAndPrune()
    invalid_reference = [int(i) for i in range(0, len(time), 15) if ipc.has_intersections(mesh, positions[i], broad)]
    metrics = {"source": SOURCES[SOURCE.name], "sha256": sha256(source.read_bytes()).hexdigest(),
               "original_vertices": original_vertices, "vertices": len(rest), "triangles": len(faces),
               "surface_depth_mm": 1000 * SURFACE_DEPTH_M, "guide_nodes": int(guides.sum()), "guide_spacing_m": .055,
               "grip_ids": [grip_a, grip_b], "sampled_reference_intersection_frames": invalid_reference,
               "target_stack": layer_check(rest, faces, positions[-1], positions[-1], True)}
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "fold_reference.npz", time_s=time, rest=rest, faces=faces, edges=edges,
                        positions=positions, grip_ids=grip_ids, grip_a_count=len(grip_a), top_grip=top_grip,
                        pinned=masks, desired=commands, jaw=jaw, active_arm=active)
    write_json(destination / "source_metrics.json", metrics)
    print(metrics, flush=True)


def robot_motion(asset, destination):
    mj = load_mujoco()
    scene = build_scene(asset, destination, bases=BASES)
    model = mj.MjModel.from_xml_path(str(scene))
    with np.load(destination / "fold_reference.npz") as data:
        time, commands, jaw, active = (data[key] for key in ("time_s", "desired", "jaw", "active_arm"))
    motion, metrics = simulate(mj, model, [arm_indices(mj, model, name) for name in ARMS], time, commands,
                               jaw_command=jaw)
    metrics.update({"bases_xy_m": BASES, "support_x_m": TABLE_X, "support_y_m": TABLE_Y,
                    "support_height_m": TABLE_Z, "arm_order": ARMS})
    np.savez_compressed(destination / "robot_motion.npz", **motion, active_arm=active, jaw_command=jaw)
    write_json(destination / "robot_metrics.json", metrics)
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reference", "robot"))
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--asset", type=Path, default=ROBOT / "menagerie" / "franka_emika_panda")
    args = parser.parse_args()
    if args.phase == "reference":
        reference_scene(args.source, args.scene)
    else:
        robot_motion(args.asset, args.scene)


if __name__ == "__main__":
    main()
