"""Create a single Panda holding one material vertex of a freely hanging cloth."""

import argparse
from pathlib import Path

import numpy as np

from robot_cloth_contact import export_colliders
from run_nedo_fold import sheet
from run_nedo_robot_demo import OUTPUT as ROBOT, arm_indices, build_scene, load_mujoco, simulate, to_cloth
from run_nedo_robot_four_layer import blend, write_json


SCENE = ROBOT / "single-arm-dangle"
BASES = ((.04, .55),)
LIFT_START_S, LIFT_END_S, HOLD_START_S, END_S = .28, .98, 1.70, 3.30
LIFT_M, SWEEP_M = .12, .13


def dangle_motion_metrics(track, rest, time, grip_ids, hold_start):
    free = ~np.isin(np.arange(len(rest)), grip_ids)
    center = (track[:, free].mean(axis=1) - track[:, grip_ids].mean(axis=1))[:, [0, 2]]
    tail = time >= max(hold_start, time[-1] - .50)
    swing = center - center[tail].mean(axis=0)
    return {"peak_swing_offset_mm": float(1000 * np.linalg.norm(swing, axis=1).max()),
            "tail_swing_rms_mm": float(1000 * np.sqrt(np.square(swing[tail]).sum(axis=1).mean()))}


def build_dangle(asset, scene, collider_dir, resolution):
    mj = load_mujoco()
    model = mj.MjModel.from_xml_path(str(build_scene(asset, scene, bases=BASES, with_table=False, arms=("A",))))
    arm = arm_indices(mj, model, "A")
    time = np.arange(round(END_S * 300) + 1) / 300
    start = np.array([-.19, .01, 1.04])
    desired = np.broadcast_to(start, (len(time), 1, 3)).copy()
    desired[:, 0, 2] += LIFT_M * blend(time, LIFT_START_S, LIFT_END_S)
    desired[:, 0, 0] += SWEEP_M * blend(time, .78, HOLD_START_S)
    # Keep a narrow jaw gap around the one material anchor.
    jaw = np.full((len(time), 1), 32.)
    motion, metrics = simulate(mj, model, [arm], time, desired, jaw_command=jaw)

    frame = mj.MjData(model)
    frame.qpos[:] = motion["qpos"][0]
    mj.mj_kinematics(model, frame)
    wrist_x = frame.site_xmat[arm["site"]].reshape(3, 3)[:, 0].copy()
    wrist_x[2] = 0.
    wrist_x /= np.linalg.norm(wrist_x)
    grid, faces, _ = sheet(resolution, .46)
    grid = grid.numpy()
    grip = int(np.argmin((grid[:, 0] ** 2) + (grid[:, 2] - grid[:, 2].max()) ** 2))
    # The cloth hangs in the plane of the jaw gap at the initial grasp.
    hanging = motion["actual_tcp_world_m"][0, 0] + grid[:, :1] * wrist_x
    hanging[:, 2] += grid[:, 2] - grid[grip, 2]
    rest = np.ascontiguousarray(to_cloth(hanging), dtype=np.float32)
    triangles = faces.numpy()
    edges = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    metrics.update({"bases_xy_m": BASES, "visible_worktable": False, "arm_order": ["A"], "grasp_vertices": [grip]})
    np.savez_compressed(scene / "robot_motion.npz", **motion, jaw_command=jaw)
    np.savez_compressed(scene / "suspension_reference.npz", rest=rest, faces=triangles, edges=edges, time_s=time,
                        grip_ids=np.array([grip]), top_grip=np.array([grip]))
    write_json(scene / "robot_metrics.json", metrics)
    write_json(scene / "source_metrics.json", {"lift_start_s": LIFT_START_S, "hold_start_s": HOLD_START_S,
                                              "target_lift_m": LIFT_M, "sideways_travel_m": SWEEP_M,
                                              "end_s": END_S, "vertices": len(rest), "grasp_vertices": [grip]})
    export_colliders(scene, collider_dir / "robot-dangle.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--asset", type=Path, default=ROBOT / "menagerie" / "franka_emika_panda")
    parser.add_argument("--colliders", type=Path, default=ROBOT / "colliders")
    parser.add_argument("--resolution", type=int, default=25)
    args = parser.parse_args()
    if args.resolution < 9 or args.resolution % 2 == 0:
        parser.error("--resolution must be odd and at least 9")
    build_dangle(args.asset, args.scene, args.colliders, args.resolution)


if __name__ == "__main__":
    main()
