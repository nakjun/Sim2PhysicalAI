"""Build independently checked manipulation rollouts for the 15 NeDO training garments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from build_nedo_endtoend import OUTPUT as ENDTOEND, ROOT, SOURCES, manifest_path, mesh_for
from run_nedo_robot_four_layer import audit_reference, blend, write_json


OUTPUT = ENDTOEND / "nedo15-mixed"
BASE = ENDTOEND / "public-double-folds" / "dataset.json"
CONFIG = "https://github.com/zhojyu/nedo/blob/5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4/train.yaml"
HOOD = ("tshirt", "dress", "longsleeve", "pants", "shorts", "tank", "tshirt_unzipped")
CONTOURCRAFT = ("beatrice_019::bottom", "ben_004::top_tshirt", "ben_004::top_coat", "ben_004::scarf",
                "aaron_022::bottom_pants", "aaron_022::top_blouse", "celina_002::top_blouse", "cindy_020::bottom_skirt")
ASSETS = {f"{source}-{name.replace('::', '-')}": (source, name)
          for source, names in (("hood", HOOD), ("contourcraft", CONTOURCRAFT)) for name in names}
MESH_LIMITS = {"hood-shorts": (262, 250), "hood-tshirt_unzipped": (400,),
               "contourcraft-ben_004-top_coat": (6400, 99999)}
VARIANTS = ("lift-hold", "sweep-hold")
RATE = 300
MAX_PIN_ERROR_MM = .02


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    temporary = path.with_suffix(".part")
    write_json(temporary, value)
    temporary.replace(path)


def save_npz(path, **arrays):
    temporary = path.with_suffix(".part.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def mesh_edges(faces):
    sides = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    return np.unique(sides, axis=0, return_counts=True)


def source_obj(folder, source, name):
    path = folder / (source + ".zip")
    if source == "hood":
        paths = [f"hood_data/aux_data/garment_meshes/hood/{name}.obj"]
    else:
        paths = [f"ccraft_data/aux_data/garment_meshes/{kind}/{name}.obj" for kind in ("smpl", "smplx")]
    with ZipFile(path) as bundle:
        available = set(bundle.namelist())
        for member in paths:
            if member in available:
                return path, member, bundle.read(member)
    raise FileNotFoundError(f"The original NeDO garment {name} is absent from {path}")


def prepare_asset(root, source_dir, label):
    from check_nedo_fold import ipc

    source, name = ASSETS[label]
    file, member, content = source_obj(source_dir, source, name)
    digest = sha256(content).hexdigest()
    path = root / "assets" / (label + ".npz")
    manifest = path.with_suffix(".json")
    if path.is_file() and manifest.is_file() and read_json(manifest)["source_sha256"] == digest:
        return read_json(manifest)
    broad = ipc.SweepAndPrune()
    for resolution in MESH_LIMITS.get(label, (640, 880, 540, 1050, 450, 1300, 1650)):
        rest, faces, initial = mesh_for(file, member, resolution)
        rest = rest.astype(np.float32)
        edges, incidence = mesh_edges(faces)
        if incidence.max() > 2:
            continue
        mesh = ipc.CollisionMesh(rest.astype(np.float64), edges.astype(np.int32), faces.astype(np.int32))
        if ipc.has_intersections(mesh, rest.astype(np.float64), broad):
            continue
        stats = {"garment": label, "official_name": name, "source": source, "archive_member": member,
                 "source_url": SOURCES[file.name], "source_sha256": digest, "original_vertices": initial,
                 "vertices": len(rest), "triangles": len(faces), "mesh_limit": resolution,
                 "preprocessing": "quadratic mesh simplification and centering",
                 "asset_path": manifest_path(path.resolve())}
        save_npz(path, rest=rest, edges=edges, faces=faces)
        atomic_json(manifest, stats)
        print(f"Mesh {label} {initial} -> {len(rest)} vertices", flush=True)
        return stats
    raise ValueError(f"No intersection-free manifold simulation mesh found for {label}")


def grip_patches(rest, faces):
    edges, count = mesh_edges(faces)
    boundary = np.unique(edges[count == 1])
    upper = rest[:, 1] >= rest[:, 1].max() - .16 * np.ptp(rest[:, 1])
    top = boundary[upper[boundary]]
    if len(top) < 8:
        top = np.flatnonzero(upper)
    if len(top) < 2:
        raise ValueError("A garment needs two separated upper support points")
    axis = (0, 2)[int(np.argmax(np.ptp(rest[top][:, (0, 2)], axis=0)))]
    order = top[np.argsort(rest[top, axis])]
    sides = np.array_split(order, 2)
    patches = []
    for side, sign in zip(sides, (-1, 1)):
        tip = side[np.argmax(sign * rest[side, axis])]
        distance = np.linalg.norm(rest[side] - rest[tip], axis=1)
        close = side[np.argsort(distance)[:5]]
        radius = .04 + .025 * np.ptp(rest, axis=0).max()
        patches.append(close[np.linalg.norm(rest[close] - rest[tip], axis=1) <= radius])
    return patches


def controls(rest, faces, variant, index):
    patches = grip_patches(rest, faces)
    ids = np.concatenate(patches)
    if variant == "lift-hold":
        move_start, stop, end = .30, 1.05, 2.65
        shift = np.array([0., .085 + .015 * (index % 4), 0.])
        radians = 0.
    else:
        move_start, stop, end = .35, 1.25, 2.70
        side = -1 if index % 2 else 1
        shift = np.array([side * (.060 + .012 * (index % 4)), .045, .025])
        radians = side * np.deg2rad(12 + 2 * (index % 3))
    time = np.arange(round(end * RATE) + 1) / RATE
    amount = blend(time, move_start, stop)
    pins = np.zeros(len(rest), dtype=bool)
    pins[ids] = True
    pivot = rest[ids].mean(axis=0)
    local = rest[pins] - pivot
    angle = amount[:, None] * radians
    x, y, z = local.T
    motion = np.stack((np.cos(angle) * x + np.sin(angle) * z, np.broadcast_to(y, (len(time), len(y))),
                       -np.sin(angle) * x + np.cos(angle) * z), axis=-1) + pivot + amount[:, None, None] * shift
    phase = np.searchsorted([move_start, stop], time, side="right").astype(np.int8)
    return time, pins, motion.astype(np.float32), phase, patches


def episode_id(label, variant):
    return f"nedo15-{label}-{variant}"


def simulate(root, label, variant, weights_digest):
    from nedo_compact import IterativeCloth
    from train_nedo_startup import capture_rollout

    info = read_json(root / "assets" / (label + ".json"))
    with np.load(ROOT / info["asset_path"]) as file:
        rest, faces, edges = (file[k] for k in ("rest", "faces", "edges"))
    name = episode_id(label, variant)
    target = root / "episodes" / (name + ".npz")
    asset_digest = sha256((ROOT / info["asset_path"]).read_bytes()).hexdigest()
    time, pinned, pin_targets, phase, patches = controls(rest, faces, variant, list(ASSETS).index(label))
    if target.is_file():
        with np.load(target) as saved:
            if (str(saved["asset_sha256"]) == asset_digest and str(saved["teacher_sha256"]) == weights_digest
                    and np.array_equal(saved["pin_targets"], pin_targets) and np.array_equal(saved["time_s"], time)
                    and np.array_equal(saved["pinned"], pinned)):
                return
    targets = np.broadcast_to(rest, (len(time), *rest.shape)).copy()
    targets[:, pinned] = pin_targets
    sim = IterativeCloth(rest, faces, targets, pinned)
    positions = capture_rollout(sim, None, 10, capture_update=True)
    if not np.isfinite(positions).all() or positions.shape != targets.shape:
        raise ValueError(f"Invalid teacher rollout for {name}")
    save_npz(target, rest=rest, edges=edges, faces=faces, positions=positions, time_s=time,
             pinned=pinned, pin_targets=pin_targets, active_grasp=pinned, grip_ids=np.concatenate(patches),
             grip_a_count=len(patches[0]), phase=phase, phase_names=np.asarray(["startup", "manipulation", "settle"]),
             floor_m=-10., teacher_sha256=weights_digest, asset_sha256=asset_digest)
    print(f"Teacher {name}, {len(time)} frames", flush=True)


def check_episode(path):
    from check_nedo_fold import ipc

    cached = path.with_suffix(".audit.json")
    digest = sha256(path.read_bytes()).hexdigest()
    if cached.is_file():
        result = read_json(cached)
        if result["episode_sha256"] == digest:
            return result
    ipc.set_logger_level(ipc.LoggerLevel.error)
    with np.load(path) as sample:
        poses, rest, faces, edges = (sample[k] for k in ("positions", "rest", "faces", "edges"))
        active = poses[:, sample["pinned"]]
        error = float(1000 * np.linalg.norm(active - sample["pin_targets"], axis=2).max())
        first, last = sample["pin_targets"][[0, -1]]
        movement = float(1000 * np.linalg.norm(last - first, axis=1).min())
        step = np.diff(sample["time_s"])
        if not np.allclose(step, 1 / RATE, rtol=0, atol=1e-10) or not np.isfinite(poses).all():
            raise ValueError(f"Unexpected time grid or nonfinite positions in {path.stem}")
    check = audit_reference(poses.astype(np.float64), rest.astype(np.float64), faces, edges)
    result = {"episode_sha256": digest, "poses_checked": check["poses_checked"], "segments_checked": check["segments_checked"],
              "pose_intersections_frames": check["pose_intersections_frames"], "unsafe_frame_paths": check["unsafe_committed_frame_segments"],
              "peak_grip_error_mm": error, "minimum_grip_travel_mm": movement,
              "eligible": not check["pose_intersections_frames"] and not check["unsafe_committed_frame_segments"]
              and error <= MAX_PIN_ERROR_MM and movement >= 25}
    atomic_json(cached, result)
    print(f"IPC {path.stem}: {'pass' if result['eligible'] else 'rejected'}", flush=True)
    return result


def merge(root, base):
    manifest = read_json(base)
    legacy = manifest["episodes"]
    rows, assets = [], []
    for label in ASSETS:
        meta = read_json(root / "assets" / (label + ".json"))
        assets.append(meta)
        for variant in VARIANTS:
            name = episode_id(label, variant)
            episode = root / "episodes" / (name + ".npz")
            audit_path = episode.with_suffix(".audit.json")
            if not episode.is_file() or not audit_path.is_file():
                raise ValueError(f"Missing replay or audit for {name}")
            audit = read_json(audit_path)
            if audit["episode_sha256"] != sha256(episode.read_bytes()).hexdigest():
                raise ValueError(f"The replay changed after verification: {name}")
            rows.append({"name": name, "split": "train", "path": manifest_path(episode.resolve()),
                         "asset_id": label, "source": meta["source"], "variant": variant,
                         "teacher": "NeDO 10 native updates and DAT", "eligible": audit["eligible"],
                         "vertices": meta["vertices"], "frames": audit["poses_checked"],
                         "audit": manifest_path(audit_path.resolve()), "sha256": audit["episode_sha256"]})
    names = [row["name"] for row in legacy + rows]
    if len(set(names)) != len(names):
        raise ValueError("Merged data contains duplicate episode identifiers")
    valid_assets = {row["asset_id"] for row in rows if row["eligible"]}
    if valid_assets != set(ASSETS):
        raise ValueError(f"Assets missing from the training split: {sorted(set(ASSETS) - valid_assets)}")
    # VTO dress has the same original face topology as HOOD dress.
    legacy = [row | {"evaluation_group": "seen_garment", "shared_topology_with": "hood-dress"}
              if row["name"] == "vto-dress" else row for row in legacy]
    train = [row["name"] for row in legacy + rows if row["split"] == "train" and row.get("eligible", True)]
    validation = [row["name"] for row in legacy if row["split"] == "validation" and row.get("eligible", True)
                  and row.get("evaluation_group") != "seen_garment"]
    manifest.update({"dataset": "nedo15-mixed", "upstream_garment_config": CONFIG,
                     "base_manifest": manifest_path(base.resolve()), "base_sha256": sha256(base.read_bytes()).hexdigest(),
                     "new_assets": assets, "episodes": legacy + rows, "train_episodes": train, "validation_episodes": validation,
                     "upstream_garment_index_published": True,
                     "generated_controls": "free-space synthetic grasp lift and sweep with a hold interval"})
    atomic_json(root / "dataset.json", manifest)
    print(f"Merged {len(valid_assets)} official garments, {sum(x['eligible'] for x in rows)} new episodes, "
          f"{len(train)} total training episodes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "simulate", "audit", "merge"))
    parser.add_argument("--source-dir", type=Path, default=ENDTOEND / "sources")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--asset", nargs="+", choices=tuple(ASSETS), default=list(ASSETS))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive")
    root = args.output.resolve()
    for name in ("assets", "episodes"):
        (root / name).mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        rejected = []
        for label in args.asset:
            try:
                prepare_asset(root, args.source_dir, label)
            except ValueError as error:
                rejected.append(str(error))
                print(error, flush=True)
        if rejected:
            raise RuntimeError("Incomplete garment preparation")
    elif args.phase == "simulate":
        import torch
        from run_nedo_fold import WEIGHTS

        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        digest = sha256(WEIGHTS.read_bytes()).hexdigest()
        for label in args.asset:
            for variant in VARIANTS:
                simulate(root, label, variant, digest)
    elif args.phase == "audit":
        files = [root / "episodes" / (episode_id(label, variant) + ".npz")
                 for label in args.asset for variant in VARIANTS]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for _ in pool.map(check_episode, files):
                pass
    else:
        merge(root, args.base)


if __name__ == "__main__":
    main()
