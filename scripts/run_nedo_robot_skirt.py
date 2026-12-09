"""Build a skirt lift-and-hold replay with two simultaneous waistband grasps."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from build_nedo_endtoend import OUTPUT as ENDTOEND, mesh_for
from run_nedo_robot_demo import ARMS, CLOTH_Z, OUTPUT as ROBOT, arm_indices, build_scene, load_mujoco, simulate, to_world
from run_nedo_robot_four_layer import blend, write_json


SCENE = ROBOT / "skirt-lift-hold"
SOURCE = ENDTOEND / "sources" / "hood.zip"
MEMBER = "hood_data/aux_data/garment_meshes/hood/longskirt.obj"
BASES = ((0.04, .59), (0.04, -.59))
LIFT_START_S, HOLD_START_S, END_S = .65, 1.8, 4.0
LIFT_M = .19


def waist_grasps(rest, edges, incidences):
    boundary = np.unique(edges[incidences == 1])
    belt = boundary[rest[boundary, 1] > rest[:, 1].max() - .065]
    if len(belt) < 2:
        raise ValueError("The skirt needs an open waistband for the two grasp sites")
    middle = np.median(rest[belt, 2])
    sites, patches = [], []
    for side in (-1, 1):
        half = belt[side * (rest[belt, 2] - middle) > 0]
        if len(half) == 0:
            raise ValueError("The waistband does not span both sides of the skirt")
        site = int(half[np.argmax(side * rest[half, 2])])
        nearby = half[np.linalg.norm(rest[half] - rest[site], axis=1) <= .030]
        sites.append(site)
        patches.append(nearby.astype(int).tolist())
    return np.asarray(sites), patches


def reference_scene(source, output):
    from check_nedo_fold import ipc

    vertices, faces, original = mesh_for(source, MEMBER, 720)
    rest = vertices[:, [2, 1, 0]].copy() * .84
    rest[:, 0] -= .13
    rest[:, 1] += .92 - CLOTH_Z - rest[:, 1].max()
    rest = rest.astype(np.float32).astype(np.float64)
    edges, incidences = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0,
                                  return_counts=True)
    mesh = ipc.CollisionMesh(rest, edges.astype(np.int32), faces.astype(np.int32))
    if ipc.has_intersections(mesh, rest, ipc.SweepAndPrune()):
        raise ValueError("The skirt rest mesh has a self-intersection")
    sites, patches = waist_grasps(rest, edges, incidences)
    time = np.arange(round(END_S * 300) + 1) / 300
    commands = np.broadcast_to(to_world(rest[sites]), (len(time), 2, 3)).copy()
    commands[:, :, 2] += LIFT_M * blend(time, LIFT_START_S, HOLD_START_S)[:, None]
    jaw = np.repeat((170 - 157.25 * blend(time, .03, .25))[:, None], 2, axis=1)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "skirt_reference.npz", time_s=time, rest=rest, faces=faces, edges=edges,
                        top_grip=sites, grip_ids=np.asarray(patches[0] + patches[1]), grip_a_count=len(patches[0]),
                        desired=commands, jaw=jaw)
    with ZipFile(source) as bundle:
        source_hash = sha256(bundle.read(MEMBER)).hexdigest()
    info = {"mesh_source": "https://github.com/Dolorousrtur/HOOD#download-data", "archive_member": MEMBER,
            "mesh_sha256": source_hash, "original_vertices": original, "vertices": len(rest), "faces": len(faces),
            "grasp_vertex_ids": patches, "grasp_sites": sites.tolist(), "skirt_length_m": float(np.ptp(rest[:, 1])),
            "target_lift_m": LIFT_M, "lift_start_s": LIFT_START_S, "hold_start_s": HOLD_START_S, "end_s": END_S}
    write_json(output / "source_metrics.json", info)
    print(info, flush=True)


def robot_motion(asset, output):
    mj = load_mujoco()
    scene = build_scene(asset, output, bases=BASES, with_table=False)
    model = mj.MjModel.from_xml_path(str(scene))
    with np.load(output / "skirt_reference.npz") as data:
        time, desired, jaw = (data[key] for key in ("time_s", "desired", "jaw"))
    motion, metrics = simulate(mj, model, [arm_indices(mj, model, label) for label in ARMS], time, desired,
                               jaw_command=jaw)
    metrics.update({"bases_xy_m": BASES, "visible_worktable": False, "arm_order": ARMS})
    np.savez_compressed(output / "robot_motion.npz", **motion, jaw_command=jaw)
    write_json(output / "robot_metrics.json", metrics)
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
