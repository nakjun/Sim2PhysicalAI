"""Run two MuJoCo Panda arms and export their simulated TCPs for NeDO."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "nedo-robot-demo"
DATA = ROOT / "outputs" / "nedo-acceleration" / "dense-holdout"
PROJECT_NAME = "Sim2PhysicalAI"
CASE = "split_reopen_33"
ARMS = ("A", "B")
CLOTH_Z = 0.760
TABLE_Z = 0.750
TABLE_X = (-0.35, 0.0)
TABLE_Y = (-0.335, 0.335)
ROBOT_DT = 1 / 1200
HOME = np.array([0, 0, 0, -np.pi / 2, 0, np.pi / 2, -np.pi / 4])
BASES = ((0.02, 0.647), (0.02, -0.647))


def to_world(x):
    return x[..., [0, 2, 1]] * [1, -1, 1] + [0, 0, CLOTH_Z]


def to_cloth(x):
    return ((x - [0, 0, CLOTH_Z]) * [1, -1, 1])[..., [0, 2, 1]]


def support_clearance(cloth, fixture):
    x, y, z = to_world(cloth["positions"]).transpose(2, 0, 1)
    x0, x1 = fixture["support_x_m"]
    y0, y1 = fixture["support_y_m"]
    over = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    clearance = z - fixture["support_height_m"]
    return {"minimum_vertex_clearance_mm": 1000 * float(clearance[over].min()) if over.any() else None,
            "frames_with_vertex_below_support_top": int(np.sum(np.any(over & (clearance < -1e-5), axis=1)))}


def load_mujoco():
    sys.path.insert(0, str(OUTPUT / "deps"))
    import mujoco

    return mujoco


def build_scene(asset, output, *, bases=BASES, with_table=True, arms=ARMS, table_x=TABLE_X, table_y=TABLE_Y):
    if len(bases) != len(arms) or not arms or any(arm not in ARMS for arm in arms):
        raise ValueError("Provide one base for each Panda arm")
    root = ET.parse(asset / "panda.xml").getroot()
    root.set("model", PROJECT_NAME)
    root.find("compiler").set("meshdir", (asset / "assets").resolve().as_posix())
    root.find("option").set("timestep", str(ROBOT_DT))
    root.find("option").set("gravity", "0 0 -9.81")
    root.remove(root.find("keyframe"))
    names = ("name", "body1", "body2", "joint", "joint1", "joint2", "tendon")
    for section in ("worldbody", "tendon", "equality", "actuator", "contact"):
        group = root.find(section)
        original = list(group)
        for child in original:
            group.remove(child)
        for arm, (base_x, base_y) in zip(arms, bases):
            side = 1 if arm == "A" else -1
            for child in original:
                copy = deepcopy(child)
                for element in copy.iter():
                    for attr in names:
                        if attr in element.attrib:
                            element.set(attr, f"{arm}_{element.get(attr)}")
                if section == "worldbody" and copy.tag == "body":
                    copy.set("pos", f"{base_x} {base_y} 0.69")
                    yaw = -side * np.pi / 2
                    copy.set("quat", f"{np.cos(yaw/2)} 0 0 {np.sin(yaw/2)}")
                    hand = next(e for e in copy.iter("body") if e.get("name") == f"{arm}_hand")
                    ET.SubElement(hand, "site", name=f"{arm}_tcp", pos="0 0 0.1034", size="0.004")
                group.append(copy)
    world = root.find("worldbody")
    if with_table:
        ET.SubElement(world, "geom", name="worktop", type="box",
                      pos=f"{np.mean(table_x)} {np.mean(table_y)} {TABLE_Z - 0.027}",
                      size=f"{np.ptp(table_x)/2} {np.ptp(table_y)/2} 0.027", rgba="0.76 0.8 0.83 1")
    output.mkdir(parents=True, exist_ok=True)
    scene = output / "workcell.xml"
    ET.indent(root)
    ET.ElementTree(root).write(scene, encoding="utf-8")
    return scene


def arm_indices(mj, model, name):
    def ids(kind, labels):
        values = [mj.mj_name2id(model, kind, f"{name}_{label}") for label in labels]
        if min(values) < 0:
            raise ValueError(f"Missing names for Panda {name}: {labels}")
        return np.array(values)

    joint = ids(mj.mjtObj.mjOBJ_JOINT, [f"joint{k}" for k in range(1, 8)])
    fingers = ids(mj.mjtObj.mjOBJ_JOINT, ["finger_joint1", "finger_joint2"])
    actuators = ids(mj.mjtObj.mjOBJ_ACTUATOR, [f"actuator{k}" for k in range(1, 9)])
    site = ids(mj.mjtObj.mjOBJ_SITE, ["tcp"])[0]
    return {"joint": joint, "q": model.jnt_qposadr[joint], "dof": model.jnt_dofadr[joint],
            "finger": model.jnt_qposadr[fingers], "act": actuators[:7], "finger_act": actuators[7], "site": site,
            "range": model.jnt_range[joint]}


def ik(mj, model, data, arm, point, seed):
    # Constrain TCP translation and downward tool axis. Yaw remains free.
    q = np.clip(seed, arm["range"][:, 0] + 0.012, arm["range"][:, 1] - 0.012)
    jp, jr = (np.zeros((3, model.nv)) for _ in range(2))
    down = np.array([0.0, 0.0, -1.0])
    for _ in range(70):
        data.qpos[arm["q"]] = q
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        axis = data.site_xmat[arm["site"]].reshape(3, 3)[:, 2]
        error = point - data.site_xpos[arm["site"]]
        tilt = np.cross(axis, down)
        if np.linalg.norm(error) < 0.000025 and np.linalg.norm(tilt) < 0.0005 and axis[2] < -0.99:
            return q
        mj.mj_jacSite(model, data, jp, jr, arm["site"])
        jac = np.vstack((jp[:, arm["dof"]], 0.20 * jr[:2, arm["dof"]]))
        delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(5) * 1e-5, np.r_[error, 0.20 * tilt[:2]])
        q = np.clip(q + np.clip(delta, -0.18, 0.18), arm["range"][:, 0] + 0.012, arm["range"][:, 1] - 0.012)
    raise RuntimeError(f"Panda IK could not reach {point.tolist()}, residual {np.linalg.norm(error)*1000:.2f} mm")


def command_path(source, playback):
    with np.load(source / "fold_trajectory.npz") as data:
        assert np.count_nonzero(data["grip"]) == 2
        time = data["time_s"]
        desired = data["pin_targets"][:, data["grip"][data["pinned"]]]
        grip_ids = np.flatnonzero(data["grip"])
        resolution = round(len(data["rest"])**0.5)
    t = np.arange(round(time[-1] * playback * 300) + 1) / 300
    points = np.stack([np.interp(t / playback, time, column) for column in desired.reshape(-1, 6).T], axis=-1)
    return t, to_world(points.reshape(-1, 2, 3)), grip_ids, resolution


def simulate(mj, model, ids, time, desired, *, jaw_command=None):
    if jaw_command is None:
        jaw_command = np.full((len(time), len(ids)), 12.75)
    ik_data = mj.MjData(model)
    references = np.empty((len(time), len(ids), 7))
    for arm_idx, arm in enumerate(ids):
        seed = HOME
        for frame, target in enumerate(desired[:, arm_idx]):
            seed = ik(mj, model, ik_data, arm, target, seed)
            references[frame, arm_idx] = seed
    velocity = np.gradient(references, time, axis=0)
    data = mj.MjData(model)
    for i, arm in enumerate(ids):
        data.qpos[arm["q"]] = references[0, i]
        data.qpos[arm["finger"]] = 0.04 * jaw_command[0, i] / 255
    mj.mj_forward(model, data)

    arm_by_geom = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, bid) or "" for bid in model.geom_bodyid]
    table = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "worktop")
    recorded = {"time_s": time, "desired_tcp_world_m": desired, "actual_tcp_world_m": [], "qpos": [],
                "qvel": [], "actuator_force": []}
    contacts = {"arm_arm_substeps": 0, "arm_table_substeps": 0, "self_contact_substeps": 0}
    low_limit_margin = np.inf
    for k, t in enumerate(time):
        if k:
            for step in range(1, 5):
                step_time = time[k - 1] + step * ROBOT_DT
                fraction = (step_time - time[k - 1]) * 300
                for arm_idx, arm in enumerate(ids):
                    a = arm["act"]
                    q_ref = references[k - 1, arm_idx] * (1 - fraction) + references[k, arm_idx] * fraction
                    qd_ref = velocity[k - 1, arm_idx] * (1 - fraction) + velocity[k, arm_idx] * fraction
                    gain = model.actuator_gainprm[a, 0]
                    damp = -model.actuator_biasprm[a, 2]
                    command = q_ref + (damp * qd_ref + data.qfrc_bias[arm["dof"]]) / gain
                    data.ctrl[a] = np.clip(command, model.actuator_ctrlrange[a, 0], model.actuator_ctrlrange[a, 1])
                    data.ctrl[arm["finger_act"]] = (jaw_command[k - 1, arm_idx] * (1 - fraction)
                                                   + jaw_command[k, arm_idx] * fraction)
                mj.mj_step(model, data)
                mj.mj_fwdPosition(model, data)
                flags = set()
                for contact in data.contact:
                    if contact.dist >= -1e-5:
                        continue
                    a, b = contact.geom
                    arm_a, arm_b = arm_by_geom[a][:2], arm_by_geom[b][:2]
                    if arm_a in ("A_", "B_") and arm_b in ("A_", "B_"):
                        flags.add("self_contact_substeps" if arm_a == arm_b else "arm_arm_substeps")
                    elif table in (a, b) and (arm_a in ("A_", "B_") or arm_b in ("A_", "B_")):
                        flags.add("arm_table_substeps")
                for flag in flags:
                    contacts[flag] += 1
        actual = data.site_xpos[[arm["site"] for arm in ids]].copy()
        if not np.isfinite(actual).all():
            raise RuntimeError(f"Non-finite MuJoCo result at time {t:.3f}")
        for arm in ids:
            q = data.qpos[arm["q"]]
            low_limit_margin = min(low_limit_margin, float((q - arm["range"][:, 0]).min()),
                                   float((arm["range"][:, 1] - q).min()))
        recorded["actual_tcp_world_m"].append(actual)
        for channel in ("qpos", "qvel", "actuator_force"):
            recorded[channel].append(getattr(data, channel).copy())
    result = {key: np.asarray(value) for key, value in recorded.items()}
    error = 1000 * np.linalg.norm(result["actual_tcp_world_m"] - desired, axis=2)
    return result, {"tracking_rms_mm": np.sqrt(np.square(error).mean(axis=0)).tolist(),
                    "tracking_peak_mm": error.max(axis=0).tolist(), "tracking_final_mm": error[-1].tolist(),
                    "minimum_arm_joint_limit_margin_rad": low_limit_margin, "contacts": contacts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--asset", type=Path, default=OUTPUT / "menagerie" / "franka_emika_panda")
    parser.add_argument("--source", type=Path, default=DATA / "traces" / CASE / "fixed10")
    parser.add_argument("--playback-scale", type=float, default=1.6)
    args = parser.parse_args()
    if args.playback_scale <= 0:
        parser.error("playback scale must be positive")
    mj = load_mujoco()
    scene = build_scene(args.asset, args.output)
    model = mj.MjModel.from_xml_path(str(scene))
    arms = [arm_indices(mj, model, name) for name in ARMS]
    time, desired, grip, resolution = command_path(args.source, args.playback_scale)
    data, report = simulate(mj, model, arms, time, desired)
    actual = to_cloth(data["actual_tcp_world_m"])
    # Remove the initial sub-millimeter numerical IK residual so the u=0 cloth
    # is exactly at rest. Preserve all simulated changes after this first pose.
    initial_error = actual[0].copy() - to_cloth(desired[0])
    actual -= initial_error
    np.savez_compressed(args.output / "robot_motion.npz", **data, cloth_pin_m=actual,
                        initial_alignment_offset_m=initial_error, grip_ids=grip, resolution=resolution)
    report |= {"mujoco_version": mj.__version__, "frames": len(time), "time_step_s": ROBOT_DT,
               "playback_scale": args.playback_scale, "cloth_resolution": resolution,
               "support_x_m": TABLE_X, "support_y_m": TABLE_Y, "support_height_m": TABLE_Z,
               "initial_alignment_offset_mm": (1000 * initial_error).tolist()}
    (args.output / "robot_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
