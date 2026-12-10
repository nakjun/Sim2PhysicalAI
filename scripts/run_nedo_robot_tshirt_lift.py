"""Build a tabletop T-shirt pickup with a light outward pull at the neckline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from build_nedo_endtoend import SOURCES, mesh_for
from check_nedo_fold import ipc
from robot_cloth_contact import audit_robot_contact, clear_conflicting_virtual_guides, export_colliders, load_colliders
from run_nedo_robot_demo import OUTPUT as ROBOT, TABLE_Z, arm_indices, build_scene, load_mujoco, simulate, to_cloth
from run_nedo_robot_four_layer import blend, write_json
from run_nedo_robot_tshirt import SOURCE


CASE = "robot-tshirt-neck-lift"
SCENE = ROBOT / "tshirt-neck-lift"
TABLE_X, TABLE_Y = (-.64, -.075), (-.34, .34)
BASE = ((.105, .55),)
LIFT_START_S, LIFT_END_S, HOLD_START_S, END_S = .30, 1.45, 2.05, 3.30
LIFT_M, PULL_M = .15, .045
TCP_TO_GRASP_M = .008


def collar_vertex(points, edges, incidence):
    """Select an exposed front neckline vertex near the center of the shirt."""
    boundary = np.unique(edges[incidence == 1])
    collar = boundary[(points[boundary, 1] > points[:, 1].max() - .047)
                      & (np.abs(points[boundary, 0]) < .025)]
    if not len(collar):
        raise ValueError("No front neckline vertex found in the T-shirt mesh")
    return int(collar[points[collar, 2].argmax()])


def reference_scene(source, scene, resolution):
    ipc.set_logger_level(ipc.LoggerLevel.error)
    raw, faces, original = mesh_for(source, None, resolution)
    edges, incidence = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
                                 axis=0, return_counts=True)
    site = collar_vertex(raw, edges, incidence)
    sites = np.array([site])
    depth = (raw[:, 2] - raw[:, 2].min()) / np.ptp(raw[:, 2])
    world = np.column_stack((.76 * raw[:, 1] - .35, .76 * raw[:, 0], TABLE_Z + .003 + .034 * depth))
    collar_distance = np.linalg.norm(world[:, :2] - world[site, :2], axis=-1)
    world[:, 2] += .012 * np.exp(-np.square(collar_distance / .049))
    rest = np.ascontiguousarray(to_cloth(world), dtype=np.float32).astype(np.float64)
    mesh = ipc.CollisionMesh(rest, edges.astype(np.int32), faces.astype(np.int32))
    if ipc.has_intersections(mesh, rest, ipc.SweepAndPrune()):
        raise ValueError("The tabletop T-shirt has an initial self-intersection")

    time = np.arange(round(END_S * 300) + 1) / 300
    desired = np.repeat(world[None, sites], len(time), axis=0)
    desired[:, :, 2] += TCP_TO_GRASP_M + LIFT_M * blend(time, LIFT_START_S, LIFT_END_S)[:, None]
    desired[:, 0, 1] += PULL_M * blend(time, LIFT_END_S, HOLD_START_S)
    jaw = np.full((len(time), 1), 45.)
    scene.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(scene / "neck_design.npz", time_s=time, rest=rest, faces=faces, edges=edges, grip_ids=sites,
                        desired=desired, jaw=jaw)
    write_json(scene / "source_metrics.json", {"source": SOURCES[SOURCE.name], "mesh_sha256": sha256(source.read_bytes()).hexdigest(),
               "original_vertices": original, "vertices": len(rest), "faces": len(faces),
               "grasp_vertices": sites.tolist(), "grasp_start_s": 0., "lift_start_s": LIFT_START_S,
               "pull_start_s": LIFT_END_S, "hold_start_s": HOLD_START_S, "end_s": END_S, "target_lift_m": LIFT_M,
               "target_pull_m": PULL_M, "tcp_to_grasp_m": TCP_TO_GRASP_M})


def robot_motion(asset, scene, colliders):
    with np.load(scene / "neck_design.npz") as design:
        time, rest, faces, edges, sites, desired, jaw = (design[k] for k in ("time_s", "rest", "faces", "edges", "grip_ids",
                                                                          "desired", "jaw"))
    mj = load_mujoco()
    model = mj.MjModel.from_xml_path(str(build_scene(asset, scene, bases=BASE, arms=("A",), table_x=TABLE_X, table_y=TABLE_Y)))
    arms = [arm_indices(mj, model, "A")]
    motion, metrics = simulate(mj, model, arms, time, desired, jaw_command=jaw)
    metrics.update({"bases_xy_m": BASE, "support_x_m": TABLE_X, "support_y_m": TABLE_Y,
                    "support_height_m": TABLE_Z, "arm_order": ["A"]})
    np.savez_compressed(scene / "robot_motion.npz", **motion, jaw_command=jaw)
    collider_path = colliders / f"{CASE}.npz"
    export_colliders(scene, collider_path, include_worktop=True)
    body = load_colliders(collider_path, time, motion["qpos"])

    masks = np.zeros((len(time), len(rest)), dtype=bool)
    targets = np.broadcast_to(rest, (len(time), *rest.shape)).copy()
    masks[:, sites] = True
    actual = motion["actual_tcp_world_m"]
    targets[:, sites] = to_cloth(actual - [0., 0., TCP_TO_GRASP_M])
    _, clearance = clear_conflicting_virtual_guides(targets, masks, masks, body)
    if clearance["grasp_conflict_frames"]:
        raise ValueError(f"Collar grasp enters a collision shape: {clearance}")
    start_body = body | {"body_positions": body["body_positions"][:1]}
    for worktop in (False, True):
        start_audit = audit_robot_contact(rest[None], faces, edges, start_body, masks[:1], worktop=worktop)
        if start_audit["penetrating_frames"]:
            raise ValueError("The initial shirt intersects the workcell collision geometry")

    np.savez_compressed(scene / "neck_reference.npz", time_s=time, rest=rest, faces=faces, edges=edges,
                        grip_ids=sites, targets=targets, masks=masks)
    source_report = json.loads((scene / "source_metrics.json").read_text(encoding="utf-8"))
    pull = np.searchsorted(time, source_report["pull_start_s"])
    source_report.update({"measured_grip_lift_mm": float(1000 * (actual[-1, 0, 2] - actual[0, 0, 2])),
                          "measured_pull_mm": float(1000 * (actual[-1, 0, 1] - actual[pull, 0, 1])),
                          "engagement_offset_mm": float(1000 * np.linalg.norm(actual[0, 0] - desired[0, 0]))})
    write_json(scene / "source_metrics.json", source_report)
    write_json(scene / "robot_metrics.json", metrics)
    print(source_report, metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reference", "robot"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--asset", type=Path, default=ROBOT / "menagerie" / "franka_emika_panda")
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--colliders", type=Path, default=ROBOT / "colliders")
    parser.add_argument("--vertices", type=int, default=740)
    args = parser.parse_args()
    if args.phase == "reference":
        reference_scene(args.source, args.scene, args.vertices)
    else:
        robot_motion(args.asset, args.scene, args.colliders)


if __name__ == "__main__":
    main()
