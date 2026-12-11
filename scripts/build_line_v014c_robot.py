"""Build disjoint MuJoCo control episodes for LiNE without cloth teacher trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from build_nedo15_dataset import OUTPUT as PUBLIC
from robot_cloth_contact import export_colliders, load_colliders, refine_robot_controls
from run_nedo_robot_demo import OUTPUT as ROBOT, arm_indices, build_scene, load_mujoco, simulate, to_cloth
from run_nedo_robot_four_layer import blend, sheet, write_json


OUTPUT = Path(__file__).resolve().parents[1] / "outputs/line-v014c"
ASSET = ROBOT / "menagerie/franka_emika_panda"
TRAIN_GARMENTS = ("hood-tshirt", "hood-tank", "contourcraft-cindy_020-bottom_skirt", "contourcraft-ben_004-scarf")
VALIDATION_GARMENTS = ("hood-longsleeve", "contourcraft-aaron_022-top_blouse")
BASES = ((.04, .59), (.04, -.59))
STAGES = ("hang-release", "handoff", "sequential-fold")


def schedule(stage, family, split):
    rng = np.random.default_rng(22051 + 100 * stage + 13 * family + int(split == "validation") * 510)
    clock = rng.uniform(.88, 1.13)
    side = (-1.) ** family
    span = rng.uniform(.15, .205)
    x, z = rng.uniform(-.16, -.09), rng.uniform(.98, 1.04)
    seconds = (1.70, 2.05, 2.65)[stage] * clock
    time = np.arange(round(seconds * 300) + 1) / 300
    t = time / clock
    count = 1 if stage == 0 else 2
    starts = np.array([[x, 0. if stage == 0 else span, z], [x, -span, z]])[:count]
    desired = np.repeat(starts[None], len(time), axis=0)
    active = np.ones((len(time), count), dtype=bool)
    if stage == 0:
        desired[:, 0, 2] += rng.uniform(.065, .105) * blend(t, .17, .74)
        desired[:, 0, 0] += side * rng.uniform(.05, .11) * blend(t, .42, 1.02)
        active[:, 0] = t < 1.43
        if split == "train" and family >= 4:
            desired[:, 0, 0] -= side * rng.uniform(.025, .050) * blend(t, .90, 1.37)
            if family % 2 == 0:
                active[:, 0] = True
    elif stage == 1:
        desired[:, :, 2] += rng.uniform(.055, .085) * blend(t, .17, .76)[:, None]
        desired[:, 0, 0] += side * .055 * blend(t, .50, 1.27)
        desired[:, 1, 2] += .025 * blend(t, .80, 1.40)
        active[:, 0] = t < 1.55
        if split == "train" and family >= 4:
            desired[:, 1, 0] -= side * rng.uniform(.025, .050) * blend(t, .71, 1.48)
            active[:, 0] = t < rng.uniform(1.32, 1.68)
    else:
        # Opposing arms carry successive corners across the material center.
        delay = rng.uniform(-.10, .12) if split == "train" and family >= 4 else 0.
        a = rng.uniform(1.95, 2.28) * blend(t, .20, 1.06)
        b = rng.uniform(1.82, 2.18) * blend(t, 1.27 + delay, 2.22 + delay)
        desired[:, 0, 1] = span * np.cos(a)
        desired[:, 0, 2] += span * .61 * np.sin(a)
        desired[:, 1, 0] = x + span * .72 * (1. - np.cos(b))
        desired[:, 1, 2] += span * .59 * np.sin(b)
        active[:, 0] = t < 1.15
        active[:, 1] = (t >= 1.18 + delay) & (t < 2.33 + delay)
    jaw = np.where(active, 77., 150.)
    return time, desired, active, jaw, clock


def garment(name):
    path = PUBLIC / "assets" / f"{name}.npz"
    with np.load(path) as mesh:
        rest, faces, edges = (mesh[k].copy() for k in ("rest", "faces", "edges"))
    source = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return rest, faces, edges, source["source_sha256"], source["source_url"]


def sheet_asset(resolution):
    rest, faces, edges = sheet(resolution)
    return rest.copy(), faces, edges, sha256(rest.tobytes() + faces.tobytes()).hexdigest(), "procedural square"


def episode(shape, frame, active, actual, stage, family):
    raw, faces, edges, digest, url = garment(shape) if isinstance(shape, str) else sheet_asset(shape)
    raw = raw.astype(np.float64)
    size = .30 + .022 * (family % 4)
    raw -= raw.mean(axis=0)
    raw *= size / np.ptp(raw, axis=0).max()
    if stage < 2 and not isinstance(shape, str):
        raw = raw[:, [0, 2, 1]]
    if stage < 2:
        # Align the hanging mesh with the jaw gap while keeping its vertical material axis.
        yaw = np.arctan2(frame[2], frame[0])
        if stage == 1:
            horizontal = actual[0, 1, [0, 2]] - actual[0, 0, [0, 2]]
            yaw = np.arctan2(horizontal[1], horizontal[0])
        c, s = np.cos(yaw), np.sin(yaw)
        raw[:, [0, 2]] = raw[:, [0, 2]] @ np.array([[c, s], [-s, c]])
    top = np.unique(faces)
    if stage < 2:
        cutoff = np.quantile(raw[:, 1], .88)
        top = top[raw[top, 1] >= cutoff]
    if stage == 0:
        midpoint = (family % 5 - 2) * size * .08 * frame
        cost = np.linalg.norm(raw[top][:, [0, 2]] - midpoint[[0, 2]], axis=1) - .45 * raw[top, 1]
        grips = np.array([top[cost.argmin()]])
    else:
        horizontal = actual[0, 1] - actual[0, 0]
        weights = raw[top] @ horizontal
        grips = np.array([top[weights.argmin()], top[weights.argmax()]])
    if stage == 2:
        # Put the initial two material points at opposite sides of the sheet.
        support = raw[:, 1].min()
        raw[:, 1] -= support
    if stage:
        first, second = raw[grips]
        chord = second - first
        imposed = actual[0, 1] - actual[0, 0]
        # Map the initial grip span onto the measured TCP span without changing topology.
        raw += ((raw - first) @ chord / np.dot(chord, chord))[:, None] * (imposed - chord)
    raw += actual[0, 0] - raw[grips[0]]
    rest = np.ascontiguousarray(raw, dtype=np.float32)
    targets = np.repeat(rest[None], len(actual), axis=0)
    targets[:, grips] = actual
    masks = np.zeros(targets.shape[:2], dtype=bool)
    masks[:, grips] = active
    if stage == 2:
        # A stationary corner models the support clamp during the sequential free-space fold.
        corner = int(np.argmin(np.linalg.norm(rest - rest.mean(axis=0) - [.11, 0., .09], axis=1)))
        if corner not in grips:
            masks[:, corner] = True
    return rest, faces, edges, targets, masks, grips, digest, url


def generate(args):
    root, stage, split, index, skip_infeasible = args
    family = f"{STAGES[stage]}-{split}-{index:02d}"
    scene = root / "motions" / family
    scene.mkdir(parents=True, exist_ok=True)
    done = scene / "manifest.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    mj = load_mujoco()
    time, desired, active, jaw, clock = schedule(stage, index, split)
    labels = ("A",) if stage == 0 else ("A", "B")
    xml = build_scene(ASSET, scene, arms=labels, bases=BASES[:len(labels)], with_table=False)
    model = mj.MjModel.from_xml_path(str(xml))
    arms = [arm_indices(mj, model, label) for label in labels]
    motion, tracking = simulate(mj, model, arms, time, desired, jaw_command=jaw)
    np.savez_compressed(scene / "robot_motion.npz", **motion, jaw_command=jaw)
    write_json(scene / "robot_metrics.json", tracking | {"bases_xy_m": BASES[:len(labels)], "arm_order": labels})
    path = scene / "colliders.npz"
    export_colliders(scene, path)
    body = load_colliders(path, time, motion["qpos"])
    q = mj.MjData(model)
    q.qpos[:] = motion["qpos"][0]
    mj.mj_kinematics(model, q)
    wrist_x = to_cloth(q.site_xmat[arms[0]["site"]].reshape(3, 3)[:, 0]) - to_cloth(np.zeros(3))
    wrist_x[1] = 0.
    wrist_x /= np.linalg.norm(wrist_x)
    actual = to_cloth(motion["actual_tcp_world_m"])
    sheets = (9, 11, 13, 15, 17, 19, 21, 23) if split == "train" else (10, 12, 14, 16)
    shapes = sheets if stage == 2 else (
        sheets[:len(sheets) // 2] + (TRAIN_GARMENTS if split == "train" else VALIDATION_GARMENTS))
    rows = []
    collider_hash = sha256(path.read_bytes()).hexdigest()
    for slot, shape in enumerate(shapes):
        rest, faces, edges, targets, masks, grips, digest, url = episode(shape, wrist_x, active, actual, stage, index)
        active_grip = np.zeros_like(masks)
        active_grip[:, grips] = active
        masks, _, constraints = refine_robot_controls(targets, masks, active_grip, body)
        if constraints["grasp_conflict_frames"]:
            if skip_infeasible:
                print(f"{family}: excluded infeasible grasp on {shape}", flush=True)
                continue
            raise ValueError(f"{family}: {shape} has a prescribed grasp inside the robot")
        name = f"{family}-{slot:02d}"
        file = root / "episodes" / f"{name}.npz"
        np.savez_compressed(file, rest=rest, faces=faces, edges=edges, time_s=time, targets=targets,
                            masks=masks, active_grasp=active_grip, grasp_ids=grips)
        rows.append({"name": name, "split": split, "stage": stage + 1, "motion_family": family, "clock": clock,
                     "asset": str(shape), "asset_sha256": digest, "asset_source": url,
                     "episode": file.relative_to(root).as_posix(), "vertices": len(rest), "steps": len(time) - 1,
                     "colliders": path.relative_to(root).as_posix(), "colliders_sha256": collider_hash,
                     "constraints": constraints})
    write_json(done, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first-train-family", type=int, default=0)
    parser.add_argument("--train-families", type=int, default=4)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--skip-infeasible", action="store_true")
    args = parser.parse_args()
    if args.first_train_family < 0 or min(args.workers, args.train_families) < 1:
        parser.error("Training family indices and counts must be valid")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "episodes").mkdir(exist_ok=True)
    train_indices = range(args.first_train_family, args.first_train_family + args.train_families)
    splits = [("train", train_indices)]
    if not args.train_only:
        splits.append(("validation", range(2)))
    jobs = [(args.output, stage, split, index, args.skip_infeasible) for stage in range(3)
            for split, indices in splits for index in indices]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        episodes = [row for family in pool.map(generate, jobs) for row in family]
    write_json(args.output / "dataset.json", {"physics_hz": 300, "teacher_trajectories": False, "episodes": episodes})
    print(f"Saved {len(episodes)} disjoint control episodes under {args.output}", flush=True)


if __name__ == "__main__":
    main()
