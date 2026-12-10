"""Export the Panda collision shapes and audit their contact with cloth."""

import argparse
from pathlib import Path

import numpy as np

from run_nedo_robot_demo import ARMS, load_mujoco, to_cloth


COLLIDER_FIELDS = ("body_positions", "body_faces", "body_face_offsets", "body_parts")
INTERIOR_TOLERANCE_M = 1e-5
PANDA_CONTACT_STIFFNESS = 1000.


def load_colliders(path, time_s, qpos):
    if not path.is_file():
        raise FileNotFoundError(f"Common Panda colliders are missing at {path}. Export with scripts/robot_cloth_contact.py.")
    with np.load(path) as collider:
        np.testing.assert_array_equal(collider["time_s"], time_s, err_msg=f"{path.name}: collider clock differs")
        np.testing.assert_array_equal(collider["qpos"], qpos, err_msg=f"{path.name}: collider qpos differs")
        return {name: collider[name] for name in COLLIDER_FIELDS}


def collision_hull(mj, model, geom):
    from itertools import product
    from scipy.spatial import ConvexHull

    kind = model.geom_type[geom]
    if kind == mj.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        first = model.mesh_vertadr[mesh]
        local = model.mesh_vert[first:first + model.mesh_vertnum[mesh]]
    elif kind == mj.mjtGeom.mjGEOM_BOX:
        local = np.asarray(list(product((-1., 1.), repeat=3))) * model.geom_size[geom]
    else:
        raise ValueError(f"Unsupported Panda collision geometry {mj.mjtGeom(int(kind)).name}")
    hull = ConvexHull(local)
    faces = hull.simplices.copy()
    tri = local[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (normals * hull.equations[:, :3]).sum(axis=1) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    remap = np.empty(len(local), dtype=np.int32)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    return local[hull.vertices], remap[faces]


def export_colliders(scene, output, *, include_worktop=False):
    mj = load_mujoco()
    model = mj.MjModel.from_xml_path(str(scene / "workcell.xml"))
    with np.load(scene / "robot_motion.npz") as archive:
        time, qpos = archive["time_s"], archive["qpos"]
    data = mj.MjData(model)
    parts, hulls, all_faces = [], [], []
    vertices, face_offsets = 0, [0]
    for geom in np.flatnonzero(model.geom_contype | model.geom_conaffinity):
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom])
        if not (name and name.startswith(tuple(f"{arm}_" for arm in ARMS))):
            geom_name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, geom)
            if not include_worktop or geom_name != "worktop":
                continue
            name = "worktop"
        local, faces = collision_hull(mj, model, geom)
        hulls.append((geom, local, slice(vertices, vertices + len(local))))
        all_faces.append(faces + vertices)
        vertices += len(local)
        face_offsets.append(face_offsets[-1] + len(faces))
        parts.append(f"{name}/{geom}")
    if not hulls:
        raise ValueError(f"No collidable Panda shapes in {scene}")
    positions = np.empty((len(time), vertices, 3), dtype=np.float32)
    for frame, q in enumerate(qpos):
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        for geom, local, indices in hulls:
            positions[frame, indices] = to_cloth(local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, time_s=time, qpos=qpos, body_positions=positions,
                        body_faces=np.concatenate(all_faces).astype(np.int32),
                        body_face_offsets=np.asarray(face_offsets, dtype=np.int32), body_parts=np.asarray(parts))
    print(f"{scene.name}: {len(parts)} collision shapes, {vertices} vertices, {len(time)} poses", flush=True)


def interior_depths(cloth, body, faces_by_part, part_vertices):
    """Report deepest cloth vertices inside each convex solid, in metres."""
    result = []
    for part, (faces, ids) in enumerate(zip(faces_by_part, part_vertices)):
        lower, upper = body[ids].min(axis=0), body[ids].max(axis=0)
        candidates = np.flatnonzero(np.all((cloth > lower) & (cloth < upper), axis=1))
        if not len(candidates):
            continue
        tri = body[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        deepest_plane = (cloth[candidates] @ normals.T - (normals * tri[:, 0]).sum(axis=1)).max(axis=1)
        inside = deepest_plane < -INTERIOR_TOLERANCE_M
        if inside.any():
            result.append((part, candidates[inside], -deepest_plane[inside]))
    return result


def clear_conflicting_virtual_guides(targets, masks, active_grasp, collider):
    """Drop whole non-grasp pin intervals that prescribe an interior point."""
    body, faces, offsets, _ = (collider[name] for name in COLLIDER_FIELDS)
    groups = np.split(faces, offsets[1:-1])
    part_vertices = [np.unique(group) for group in groups]
    conflicts = np.zeros_like(masks)
    for frame, (points, fixed, solid) in enumerate(zip(targets, masks, body)):
        ids = np.flatnonzero(fixed)
        for _, inside, _ in interior_depths(points[ids], solid.astype(np.float64), groups, part_vertices):
            conflicts[frame, ids[inside]] = True
    released = masks.copy()
    guides = masks & ~active_grasp
    virtual = conflicts & guides
    for vertex in np.flatnonzero(virtual.any(axis=0)):
        bounds = np.flatnonzero(np.diff(np.r_[False, guides[:, vertex], False]))
        for start, end in zip(bounds[::2], bounds[1::2]):
            if virtual[start:end, vertex].any():
                released[start:end, vertex] = False
    return released, {"removed_guide_vertices": int(np.any(masks != released, axis=0).sum()),
                      "removed_guide_vertex_frames": int(np.count_nonzero(masks != released)),
                      "grasp_conflict_frames": int(np.any(conflicts & active_grasp, axis=1).sum())}


def refine_robot_controls(targets, masks, active_grasp, collider, grasp_sites=None):
    released_grasp = 0
    if grasp_sites is not None:
        if not np.asarray(active_grasp[:, grasp_sites]).any(axis=0).all():
            raise ValueError("Each selected clasp site must belong to the original grasp")
        keep = np.zeros(masks.shape[1], dtype=bool)
        keep[grasp_sites] = True
        extra = active_grasp & ~keep
        released_grasp = int(extra.any(axis=0).sum())
        masks = masks & ~extra
        active_grasp = active_grasp & keep
    masks, report = clear_conflicting_virtual_guides(targets, masks, active_grasp, collider)
    return masks, active_grasp, report | {"released_grasp_patch_vertices": released_grasp}


def cross_collision_mesh(ipc, cloth, cloth_faces, cloth_edges, body, faces):
    split = len(cloth)
    vertices, indices = np.unique(faces, return_inverse=True)
    remapped = indices.reshape(-1, 3)
    edges = np.unique(np.sort(remapped[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    rest = np.vstack((cloth, body[vertices])).astype(np.float64, order="F")
    mesh = ipc.CollisionMesh(rest, np.vstack((cloth_edges, edges + split)).astype(np.int32),
                             np.vstack((cloth_faces, remapped + split)).astype(np.int32))
    patches = np.zeros(len(rest), dtype=np.int32)
    patches[split:] = 1
    mesh.can_collide = ipc.make_vertex_patches_filter(patches)
    return mesh, vertices


def audit_robot_contact(positions, cloth_faces, cloth_edges, collider, fixed, *, worktop=False):
    """Check cross-surface IPC and strict vertex containment in the colliders."""
    from check_nedo_fold import ipc

    body_positions, body_faces, offsets, names = (collider[name] for name in COLLIDER_FIELDS)
    names = np.asarray(names, dtype=str)
    selected = np.char.startswith(names, "worktop/") == worktop
    names = names[selected]
    faces_by_part = [faces for faces, keep in zip(np.split(body_faces, offsets[1:-1]), selected) if keep]
    if not faces_by_part:
        raise ValueError("Contact audit requires the selected collision shapes")
    part_vertices = [np.unique(faces) for faces in faces_by_part]
    lower = np.stack([body_positions[:, ids].min(axis=1) for ids in part_vertices], axis=1)
    upper = np.stack([body_positions[:, ids].max(axis=1) for ids in part_vertices], axis=1)
    cloth_lower, cloth_upper = positions.min(axis=1), positions.max(axis=1)
    meshes = {}
    broad = ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(max_iterations=10_000, conservative_rescaling=1.0)
    surfaces, inside, free_inside, fixed_inside = [], [], [], []
    penetrating, unsafe = set(), []
    max_depth, deepest = 0., None
    for frame, cloth in enumerate(positions):
        start = max(0, frame - 1)
        lo = np.minimum(cloth_lower[start], cloth_lower[frame])
        hi = np.maximum(cloth_upper[start], cloth_upper[frame])
        overlap = np.all((np.minimum(lower[start], lower[frame]) <= hi)
                         & (np.maximum(upper[start], upper[frame]) >= lo), axis=1)
        active = tuple(np.flatnonzero(overlap))
        if not active:
            continue
        if active not in meshes:
            meshes[active] = cross_collision_mesh(ipc, positions[0], cloth_faces, cloth_edges, body_positions[0],
                                                  np.concatenate([faces_by_part[i] for i in active]))
        mesh, vertices = meshes[active]
        current_body = body_positions[frame].astype(np.float64)
        pose = np.vstack((cloth, current_body[vertices])).astype(np.float64, order="F")
        hits = interior_depths(cloth, current_body, [faces_by_part[i] for i in active],
                               [part_vertices[i] for i in active])
        if hits:
            vertices = np.concatenate([ids for _, ids, _ in hits])
            flags = fixed[frame, vertices]
            inside.append(frame)
            if not flags.all():
                free_inside.append(frame)
            if flags.any():
                fixed_inside.append(frame)
            for part, ids, depths in hits:
                index = int(depths.argmax())
                depth = float(depths[index])
                if depth > max_depth:
                    max_depth = depth
                    vertex = int(ids[index])
                    deepest = {"frame": frame, "part": str(names[active[part]]), "vertex": vertex,
                               "fixed_vertex": bool(fixed[frame, vertex])}
        if ipc.has_intersections(mesh, pose, broad):
            surfaces.append(frame)
        if hits or (surfaces and surfaces[-1] == frame):
            penetrating.add(frame)
        if frame:
            if start in penetrating or frame in penetrating:
                unsafe.append(frame)
            else:
                previous = np.vstack((positions[start], body_positions[start, vertices])).astype(np.float64, order="F")
                if not ipc.is_step_collision_free(mesh, previous, pose, 0., broad, ccd):
                    unsafe.append(frame)
    return {"poses_checked": len(positions), "paths_checked": len(positions) - 1,
            "surface_intersection_frames": surfaces, "interior_vertex_frames": inside,
            "free_vertex_interior_frames": free_inside, "fixed_vertex_interior_frames": fixed_inside,
            "penetrating_frames": sorted(penetrating), "unsafe_frame_paths": unsafe,
            "interior_tolerance_mm": 1000 * INTERIOR_TOLERANCE_M, "max_vertex_penetration_mm": 1000 * max_depth,
            "deepest_vertex": deepest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_colliders(args.scene, args.output)


if __name__ == "__main__":
    main()
