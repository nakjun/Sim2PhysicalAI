"""Build CCD-positive contact probes from audited training and validation episodes."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np

from check_nedo_fold import ipc
from train_nedo_endtoend import OUTPUT, ROOT


def separation(vertices, kind):
    if kind == 0:
        u, v = ipc.point_triangle_closest_point(*vertices)
        bary = np.maximum([1 - u - v, u, v], 0)
        weights = np.r_[1, -bary / bary.sum()]
    else:
        s, t = np.clip(ipc.edge_edge_closest_point(*vertices), 0, 1)
        weights = np.array([1 - s, s, t - 1, -t])
    gap = weights @ vertices
    distance = np.linalg.norm(gap)
    return weights, gap / max(distance, 1e-12), distance


def near_pairs(mesh, start, end, radius, broad, adjacent, local):
    candidates = ipc.Candidates()
    candidates.build(mesh, start, end, radius / 2, broad)
    records = []
    for kind, pairs in enumerate((candidates.fv_candidates, candidates.ee_candidates)):
        if local and kind == 0:
            continue
        side = kind + 1
        for pair in pairs:
            if kind == 0:
                ids = np.r_[pair.vertex_id, mesh.faces[pair.face_id]]
            else:
                ids = mesh.edges[[pair.edge0_id, pair.edge1_id]].ravel()
            if adjacent[np.ix_(ids[:side], ids[side:])].any() != local:
                continue
            d2 = pair.compute_distance(start, mesh.edges, mesh.faces)
            if 0.00015**2 < d2 <= radius**2:
                records.append((d2, kind, ids, pair))
    return sorted(records, key=lambda item: item[0])


def incoming_motion(rest, start, end, pinned, ids, kind, pair, length, ccd, local):
    points = start[ids]
    weights, normal, distance = separation(points, kind)
    if not 0.0001 < distance <= (min(length, 0.035) if local else 0.012):
        return None
    if local:
        patch = np.zeros(len(rest))
        patch[ids] = weights
    else:
        offset = rest[:, None] - rest[ids][None]
        locality = np.maximum(1 - np.linalg.norm(offset, axis=-1) / (2.2 * length), 0)
        patch = (locality * (weights * ~pinned[ids])[None]).sum(1)
    patch[pinned] = 0
    response = weights @ patch[ids]
    if response < 0.12:
        return None
    signed_end = float(weights @ end[ids] @ normal)
    for extra in (0.0010, 0.0025):
        motion = patch[:, None] * normal * (max(signed_end + extra, 0) / response)
        cap = min(length, 0.042) if local else min(length * 0.65, 0.014)
        if np.abs(motion).max() > cap:
            break
        proposal = end - motion
        hit, toi = pair.ccd(points.ravel(), proposal[ids].ravel(), 0.0, 1.0, ccd)
        if hit:
            return proposal, weights, normal, toi
    return None


def safe_segment(mesh, start, end, broad, ccd):
    a, b = np.asfortranarray(start, dtype=np.float64), np.asfortranarray(end, dtype=np.float64)
    return ipc.is_step_collision_free(mesh, a, b, 0.0, broad, ccd)


def local_state(mesh, start, end, pinned, ids, pair, proposal, toi, broad, ccd):
    # Compress a local patch along a collision-free segment before simulating the hazardous continuation.
    for fraction in (0.82 * toi, 0.60 * toi, 0.35 * toi):
        current = start + (proposal - start) * fraction
        current[pinned] = start[pinned]
        if not safe_segment(mesh, start, current, broad, ccd):
            continue
        truth = current + 0.24 * (start - current) + end - start
        truth[pinned] = end[pinned]
        if not safe_segment(mesh, current, truth, broad, ccd):
            continue
        vertices = current[ids]
        hit, remaining_toi = pair.ccd(vertices.ravel(), proposal[ids].ravel(), 0.0, 1.0, ccd)
        weights, axis, distance = separation(vertices, 1)
        if hit and distance > 0.0001:
            return current, truth, weights, axis, remaining_toi
    return None


def phase_frames(count, stride, phases, names):
    if phases is None:
        return [(frame, "unsegmented") for frame in range(1, count - 1, stride)]
    rng = np.random.default_rng(27)
    groups = []
    for code, label in enumerate(names):
        frames = np.flatnonzero(phases == code)
        frames = frames[(frames > 0) & (frames < count - 1)]
        chunks = np.array_split(frames, 3) if label == "second_fold" else (frames,)
        for index, chunk in enumerate(chunks):
            part = f"{label}_{index + 1}" if len(chunks) > 1 else str(label)
            groups.append([(int(frame), part) for frame in rng.permutation(chunk[::stride])])
    return [item for group in zip_longest(*groups) for item in group if item is not None]


def build_episode(entry, destination, limit, local):
    with np.load(ROOT / entry["path"]) as data:
        rest, faces, edges, trajectory, pinned = (data[name] for name in ("rest", "faces", "edges", "positions", "pinned"))
        phases = data["phase"] if "phase" in data else None
        phase_names = data["phase_names"] if "phase_names" in data else ()
    pinned = np.broadcast_to(pinned, trajectory.shape[:2])
    rest = rest.astype(np.float64)
    mesh = ipc.CollisionMesh(rest, edges.astype(np.int32), faces.astype(np.int32))
    broad = ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(max_iterations=10_000, conservative_rescaling=1.0)
    adjacent = np.eye(len(rest), dtype=bool)
    adjacent[edges[:, 0], edges[:, 1]] = True
    adjacent[edges[:, 1], edges[:, 0]] = True
    length = float(np.median(np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)))
    samples = []
    # Spread the probes across the whole motion, with a cap on repeated local pairs.
    pair_counts = {}
    phase_counts = {}
    stride = 2 if entry["split"] == "train" else 3
    for frame, phase in phase_frames(len(trajectory), stride, phases, phase_names):
        if len(samples) >= limit:
            break
        start, end = np.asfortranarray(trajectory[frame], dtype=np.float64), np.asfortranarray(trajectory[frame+1], dtype=np.float64)
        radius = min(0.032, length * 0.92) if local else min(0.008, length * 0.48)
        candidates = near_pairs(mesh, start, end, radius, broad, adjacent, local)
        used_kinds = set()
        for _, kind, ids, pair in candidates[:60]:
            pair_key = (kind, *ids)
            if kind in used_kinds or pair_counts.get(pair_key, 0) >= 4 or len(samples) >= limit:
                continue
            probe = incoming_motion(rest, start, end, pinned[frame+1], ids, kind, pair, length, ccd, local)
            if probe is None:
                continue
            proposed, weights, normal, toi = probe
            current, truth = start, end
            if local:
                initialized = local_state(mesh, start, end, pinned[frame+1], ids, pair, proposed, toi, broad, ccd)
                if initialized is None:
                    continue
                current, truth, weights, normal, toi = initialized
            previous = current - (proposed - current) / 0.9
            previous[pinned[frame+1]] = trajectory[frame-1][pinned[frame+1]]
            sample = (frame, kind, ids, previous, proposed, weights, normal, toi)
            samples.append((*sample, current, truth) if local else sample)
            phase_counts[phase] = phase_counts.get(phase, 0) + 1
            pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1
            used_kinds.add(kind)
    if not samples:
        return None
    keys = ("frame", "kind", "ids", "previous", "proposal", "weights", "normal", "toi")
    if local:
        keys += ("current", "truth")
    data = dict(zip(keys, (np.asarray(values) for values in zip(*samples))))
    for name in set(data) - {"frame", "kind", "ids"}:
        data[name] = data[name].astype(np.float32)
    path = destination / f"{entry['name']}.npz"
    np.savez_compressed(path, **data)
    return {"name": entry["name"], "split": entry["split"], "path": str(path.relative_to(destination)),
            "scope": "local" if local else "nonlocal", "hits_vt": int(np.count_nonzero(data["kind"] == 0)),
            "hits_ee": int(np.count_nonzero(data["kind"] == 1)), "phase_counts": phase_counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=OUTPUT / "dataset.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=112)
    parser.add_argument("--local", action="store_true", help="Probe edge pairs separated by one mesh edge")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("probe count must be positive")
    if args.output is None:
        args.output = OUTPUT / ("collision-probes-local" if args.local else "collision-probes")
    args.output.mkdir(parents=True, exist_ok=True)
    ipc.set_logger_level(ipc.LoggerLevel.error)
    manifest = json.loads(args.dataset.read_text(encoding="utf-8"))
    result = []
    for entry in manifest["episodes"]:
        if not entry.get("eligible", False) or entry["split"] not in ("train", "validation"):
            continue
        row = build_episode(entry, args.output, args.limit, args.local)
        print(entry["name"], row or "no CCD-positive probes", flush=True)
        if row is not None:
            result.append(row)
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
