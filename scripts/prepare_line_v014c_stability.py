"""Repair cloth training meshes and audit complete initial Panda contact geometry."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path

import numpy as np

from build_line_v014c_robot import OUTPUT
from check_nedo_fold import ipc
from robot_cloth_contact import COLLIDER_FIELDS, audit_robot_contact
from run_nedo_robot_four_layer import write_json


DATA = OUTPUT / "stability" / "data"
MIN_RELATIVE_EDGE = .12


def mesh_edges(faces):
    return np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0, return_counts=True)


def edge_quality(rest, edges):
    length = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
    return float(length.min() / np.median(length)), float(1000 * length.min())


def mesh_candidates(rest, faces, edges):
    yield rest.copy(), faces, edges
    if edge_quality(rest, edges)[0] >= MIN_RELATIVE_EDGE:
        return
    import fast_simplification

    for fraction in (.90, .78, .65, .50):
        points, triangles = fast_simplification.simplify(rest.astype(np.float64), faces.astype(np.int32),
                                                         target_count=round(len(faces) * fraction))
        sides, incidence = mesh_edges(triangles)
        if incidence.max() <= 2 and edge_quality(points, sides)[0] >= MIN_RELATIVE_EDGE:
            yield points.astype(np.float32), triangles, sides


def mapped_mesh(points, rest, old_grip):
    destinations = rest[old_grip]
    delta = points[:, None] - destinations[None]
    grip = np.square(delta).sum(-1).argmin(0)
    if len(np.unique(grip)) != len(grip):
        return None
    origin = points[grip[0]].copy()
    if len(grip) == 2:
        chord = points[grip[1]] - origin
        shift = (destinations[1] - destinations[0]) - chord
        points = points + (((points - origin) @ chord) / (chord @ chord))[:, None] * shift
    return np.ascontiguousarray(points + (destinations[0] - origin), dtype=np.float32), grip


def has_body_hit(points, faces, edges, grip, active, body):
    fixed = np.zeros((1, len(points)), dtype=bool)
    fixed[0, grip] = active
    return bool(audit_robot_contact(points[None], faces, edges, body, fixed)["penetrating_frames"])


def adjust_single_grasp(points, faces, edges, grip, active, body):
    origin = points[grip[0]]
    boundary, incidence = mesh_edges(faces)
    vertices = np.unique(boundary[incidence == 1])
    top = vertices[points[vertices, 1] >= np.quantile(points[:, 1], .82)]
    nearby = top[np.argsort(np.linalg.norm(points[top] - origin, axis=1), kind="stable")][:24]
    for site in dict.fromkeys(np.r_[grip, nearby]):
        for yaw in (0, 15, -15, 30, -30, 45, -45, 70, -70, 90, -90, 180):
            c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
            rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            rest = np.ascontiguousarray((points - points[site]) @ rotation + origin, dtype=np.float32)
            if not has_body_hit(rest, faces, edges, np.array([site]), active, body):
                return rest, np.array([site]), yaw
    return None


def adjust_two_grasps(points, faces, edges, grip, active, body):
    origin, other = points[grip]
    axis = other - origin
    distance = np.linalg.norm(axis)
    axis /= distance
    boundary, incidence = mesh_edges(faces)
    rim = np.unique(boundary[incidence == 1])
    sites = [list(dict.fromkeys(np.r_[index, rim[np.argsort(np.linalg.norm(points[rim] - points[index], axis=1))[:4]]]))
             for index in grip]
    for first in sites[0]:
        for second in sites[1]:
            if first == second:
                continue
            start = points[first]
            chord = points[second] - start
            length = np.linalg.norm(chord)
            if not .8 * distance <= length <= 1.2 * distance:
                continue
            direction = chord / length
            cosine = axis @ direction
            normal = np.cross(direction, axis)
            if cosine < .8:
                continue
            local = points - start
            # Rotate the prospective material chord onto the line between TCPs.
            local = local + np.cross(normal, local) + np.cross(normal, np.cross(normal, local)) / (1. + cosine)
            axial = (local @ axis)[:, None] * axis
            radial = local - axial
            cross = np.cross(axis, radial)
            anchors = np.array([first, second])
            distance_to_grasp = np.minimum(np.linalg.norm(local, axis=1), np.linalg.norm(local - length * axis, axis=1))
            taper = -np.expm1(-distance_to_grasp / .018)
            taper[anchors] = 0.
            for angle in (0, 10, -10, 20, -20, 30, -30, 45, -45, 60, -60):
                c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
                placed = origin + axial * (distance / length) + c * radial + s * cross
                for drape in (0., .020, .040, .065):
                    rest = np.array(placed, dtype=np.float32, order="C", copy=True)
                    rest[:, 1] -= drape * taper
                    if not has_body_hit(rest, faces, edges, anchors, active, body):
                        mesh = ipc.CollisionMesh(rest.astype(np.float64), edges.astype(np.int32), faces.astype(np.int32))
                        if not ipc.has_intersections(mesh, rest.astype(np.float64), ipc.SweepAndPrune()):
                            return rest, anchors, angle, drape
    return None


def inspect_episode(source, output, row, body):
    with np.load(source / row["episode"]) as old:
        cloth = {key: old[key] for key in old.files}
    old_rest, old_faces, old_edges, old_grip = (cloth[key] for key in ("rest", "faces", "edges", "grasp_ids"))
    if not np.isfinite(old_rest).all():
        raise ValueError(f"Nonfinite initial cloth in {row['name']}")
    active = cloth["active_grasp"][:, old_grip]
    initial_hit = has_body_hit(old_rest, old_faces, old_edges, old_grip, active[0], body)
    before, _ = edge_quality(old_rest, old_edges)
    diagnostic = {"name": row["name"], "stage": row["stage"], "split": row["split"], "asset": row["asset"],
                  "initial_robot_crossing": initial_hit, "relative_minimum_edge_before": before}
    for points, faces, edges in mesh_candidates(old_rest, old_faces, old_edges):
        unchanged = len(points) == len(old_rest)
        mapped = mapped_mesh(points, old_rest, old_grip)
        if mapped is None:
            continue
        rest, grasp = mapped
        quality, minimum_mm = edge_quality(rest, edges)
        if quality < MIN_RELATIVE_EDGE:
            continue
        mesh = ipc.CollisionMesh(rest.astype(np.float64), edges.astype(np.int32), faces.astype(np.int32))
        if ipc.has_intersections(mesh, rest.astype(np.float64), ipc.SweepAndPrune()):
            continue
        yaw = 0
        drape = 0.
        hit = has_body_hit(rest, faces, edges, grasp, active[0], body)
        if hit:
            adjust = adjust_single_grasp if len(grasp) == 1 else adjust_two_grasps
            replacement = adjust(rest, faces, edges, grasp, active[0], body)
            if replacement is None:
                continue
            rest, grasp, yaw = replacement[:3]
            if len(replacement) == 4:
                drape = replacement[3]
        quality, minimum_mm = edge_quality(rest, edges)
        if quality < MIN_RELATIVE_EDGE:
            continue
        targets = np.repeat(rest[None], len(active), axis=0)
        targets[:, grasp] = cloth["targets"][:, old_grip]
        new_active = np.zeros(targets.shape[:2], dtype=bool)
        new_active[:, grasp] = active
        masks = new_active.copy()
        if unchanged:
            support = cloth["masks"] & ~cloth["active_grasp"]
            masks |= support
            # Fixed supports follow the audited rest placement. A grasp target takes precedence.
            targets[support & ~new_active] = np.broadcast_to(rest, targets.shape)[support & ~new_active]
        file = output / "episodes" / f"{row['name']}.npz"
        np.savez_compressed(file, rest=rest, faces=faces, edges=edges, time_s=cloth["time_s"], targets=targets,
                            masks=masks, active_grasp=new_active, grasp_ids=grasp)
        digest = sha256(rest.tobytes() + faces.tobytes()).hexdigest()
        diagnostic.update(eligible=True, vertices_before=len(old_rest), vertices_after=len(rest), rotation_deg=yaw,
                          rest_drape_mm=1000 * drape,
                          relative_minimum_edge_after=quality, minimum_edge_mm=minimum_mm, robot_crossing_after=False)
        return (row | {"vertices": len(rest), "episode": file.relative_to(output).as_posix(),
                       "colliders": Path(relpath(source / row["colliders"], output)).as_posix(),
                       "repaired_mesh_sha256": digest}, diagnostic)
    return None, diagnostic | {"eligible": False, "reason": "No valid mesh and initial grasp at the recorded robot pose"}


def inspect_family(job):
    source, output, rows = job
    ipc.set_logger_level(ipc.LoggerLevel.error)
    with np.load(source / rows[0]["colliders"]) as data:
        body = {key: data[key][:1] if key == "body_positions" else data[key] for key in COLLIDER_FIELDS}
    result = [inspect_episode(source, output, row, body) for row in rows]
    print(rows[0]["motion_family"], sum(episode is not None for episode, _ in result), len(rows), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output:
        parser.error("Choose a separate output directory for repaired episodes")
    (output / "episodes").mkdir(parents=True, exist_ok=True)
    rows = json.loads((source / "dataset.json").read_text())["episodes"]
    families = {}
    for row in rows:
        families.setdefault(row["motion_family"], []).append(row)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [entry for group in pool.map(inspect_family, ((source, output, family) for family in families.values()))
                   for entry in group]
    accepted = [entry for entry, _ in records if entry is not None]
    write_json(output / "quality.json", {"minimum_relative_edge": MIN_RELATIVE_EDGE,
                                        "episodes": [record for _, record in records]})
    write_json(output / "dataset.json", {"physics_hz": 300, "teacher_trajectories": False, "episodes": accepted})
    print(f"Accepted {len(accepted)} of {len(records)} episodes", flush=True)


if __name__ == "__main__":
    main()
