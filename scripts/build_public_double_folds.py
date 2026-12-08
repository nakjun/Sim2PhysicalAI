"""Build audited two-fold NeDO trajectories from public cloth meshes and sewing panels."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from scipy.spatial import Delaunay

from build_nedo_endtoend import OUTPUT as ENDTOEND, manifest_path, teacher
from run_nedo_robot_four_layer import audit_reference, blend, probe_columns, rounded_fold, write_json


OUTPUT = ENDTOEND / "public-double-folds"
SOURCES = {
    "diffcloth": ("omegaiota/DiffCloth", "91801521fbeea5d739f822f4334f1a9bbb3ff436"),
    "codim": ("ipc-sim/Codim-IPC", "9c6cbe3a5bef09a967ca8d420056adfafdf1fc9a"),
    "garmentcode": ("maria-korosteleva/GarmentCode", "d449629979028123a5c4dc9e732a2ec19b7fce31"),
}
FILES = {
    "diffcloth-tshirt.obj": "src/assets/meshes/remeshed/T-shirt/tshirt1900-flattened.obj",
    "diffcloth-flag.obj": "src/assets/meshes/remeshed/flag001.obj",
    "diffcloth-fabric.obj": "src/assets/meshes/remeshed/Slope/perfFabric2-24x24-onPlane.obj",
    "codim-sheet.obj": "Projects/FEM/input/sheet100.obj",
    "codim-mat.obj": "Projects/FEM/input/mat20x30.obj",
    "garmentcode-shirt.json": "assets/Patterns/shirt_mean_specification.json",
    "garmentcode-dress.json": "assets/Patterns/dress_pencil_specification.json",
    "garmentcode-hoody.json": "assets/Patterns/hoody_mean_specification.json",
    "garmentcode-jumpsuit.json": "assets/Patterns/js_mean_all_specification.json",
}
# Entire source assets are held together across splits, including both T-shirt representations.
ASSETS = {
    "diffcloth-tshirt": ("diffcloth-tshirt.obj", None, "train"),
    "diffcloth-tshirt-layered": ("diffcloth-tshirt.obj", "layered", "train"),
    "diffcloth-flag": ("diffcloth-flag.obj", None, "test_public_fold"),
    "diffcloth-fabric": ("diffcloth-fabric.obj", None, "train"),
    "diffcloth-fabric-mesh": ("diffcloth-fabric.obj", "direct", "train"),
    "codim-sheet": ("codim-sheet.obj", None, "validation"),
    "codim-sheet-mesh": ("codim-sheet.obj", "direct", "validation"),
    "codim-mat": ("codim-mat.obj", None, "train"),
    "garmentcode-shirt": ("garmentcode-shirt.json", "left_ftorso", "train"),
    "garmentcode-dress": ("garmentcode-dress.json", "skirt_front", "train"),
    "garmentcode-hoody": ("garmentcode-hoody.json", "left_btorso", "train"),
    "garmentcode-jumpsuit": ("garmentcode-jumpsuit.json", "pant_f_r", "validation"),
}
VARIANTS = (
    {"name": "cross", "angle_deg": 0, "signs": (1, 1), "offset": (0, 0),
     "grip_tangent": (-0.26, 0.20), "hinge_m": (0.018, 0.022), "spacing_m": 0.022, "second_s": 0.78},
    {"name": "offset", "angle_deg": 12, "signs": (-1, 1), "offset": (0.045, -0.032),
     "grip_tangent": (0.34, -0.25), "hinge_m": (0.026, 0.030), "spacing_m": 0.019, "second_s": 0.98},
    {"name": "oblique", "angle_deg": -19, "signs": (1, -1), "offset": (-0.050, 0.031),
     "grip_tangent": (-0.39, 0.31), "hinge_m": (0.023, 0.020), "spacing_m": 0.024, "second_s": 0.72,
     "first_timing_s": (0.06, 0.73, 0.96, 1.17)},
)
DEFAULT_VARIANTS = {
    "diffcloth-fabric-mesh": ("cross", "oblique"),
    "codim-sheet-mesh": ("cross", "oblique"),
    "garmentcode-dress": ("cross", "offset", "oblique"),
}


def acquire(directory):
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for name, location in FILES.items():
        repo, commit = SOURCES[name.split("-", 1)[0]]
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{quote(location)}"
        path = directory / name
        if not path.is_file():
            with urlopen(url, timeout=60) as reply:
                data = reply.read()
            if path.suffix == ".json":
                json.loads(data)
            elif not any(line.startswith(b"v ") for line in data.splitlines()):
                raise ValueError(f"No OBJ vertices found in {name}")
            temporary = path.with_suffix(".part")
            temporary.write_bytes(data)
            temporary.replace(path)
        data = path.read_bytes()
        records.append({"file": name, "repository": f"https://github.com/{repo}", "commit": commit,
                        "source_file": location, "url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    write_json(directory / "sources.json", records)
    return records


def obj_mesh(path):
    import trimesh

    vertices, faces = [], []
    for row in path.read_text(encoding="utf-8").splitlines():
        fields = row.split()
        if fields and fields[0] == "v":
            vertices.append([float(value) for value in fields[1:4]])
        if fields and fields[0] == "f":
            ids = [int(value.split("/")[0]) for value in fields[1:]]
            ids = [value - 1 if value > 0 else len(vertices) + value for value in ids]
            faces.extend((ids[0], ids[i], ids[i + 1]) for i in range(1, len(ids) - 1))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True, validate=True)
    components = mesh.split(only_watertight=False)
    mesh = max(components, key=lambda part: len(part.faces)) if len(components) else mesh
    centered = mesh.vertices - mesh.vertices.mean(0)
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    planar = centered @ basis.T
    aligned = planar[:, [0, 2, 1]]
    aligned *= 0.66 / np.ptp(aligned[:, [0, 2]], axis=0).max()
    return aligned, np.asarray(mesh.faces, dtype=np.int64)


def panel_outline(path, name):
    from shapely import make_valid
    from shapely.geometry import Polygon

    data = json.loads(path.read_text(encoding="utf-8"))
    panel = data["pattern"]["panels"][name]
    vertices = np.asarray(panel["vertices"], dtype=float)
    contour = []
    t = np.linspace(0, 1, 13, endpoint=False)[:, None]
    for edge in panel["edges"]:
        a, b = vertices[edge["endpoints"]]
        curved = edge.get("curvature", {})
        kind = curved.get("type")
        delta = b - a
        perpendicular = np.array([-delta[1], delta[0]])
        if kind in ("quadratic", "cubic"):
            controls = [a + x * delta + y * perpendicular for x, y in curved["params"]]
            if kind == "quadratic":
                curve = (1 - t)**2 * a + 2 * (1 - t) * t * controls[0] + t**2 * b
            else:
                curve = ((1 - t)**3 * a + 3 * (1 - t)**2 * t * controls[0]
                         + 3 * (1 - t) * t**2 * controls[1] + t**3 * b)
            contour.extend(curve)
        elif kind == "circle":
            radius, large, right = curved["params"]
            length = np.linalg.norm(delta)
            radius = max(radius, length / 2)
            offset = np.sqrt(max(0.0, radius**2 - (length / 2)**2))
            sign = -1 if right else 1
            height = sign * (radius + offset if large else radius - offset)
            center_y = height - sign * radius
            start_angle = np.arctan2(-center_y, -length / 2)
            end_angle = np.arctan2(-center_y, length / 2)
            sweep = -sign * ((sign * (start_angle - end_angle)) % (2 * np.pi))
            phase = start_angle + sweep * t
            curve = a + (length / 2 + radius * np.cos(phase)) * delta / length
            curve += (center_y + radius * np.sin(phase)) * perpendicular / length
            contour.extend(curve)
        else:
            contour.append(a)
    contour = np.asarray(contour)
    contour = (contour - np.mean(contour, axis=0)) * (0.66 / np.ptp(contour, axis=0).max())
    result = make_valid(Polygon(contour))
    if result.geom_type == "MultiPolygon":
        result = max(result.geoms, key=lambda island: island.area)
    return result


def in_fold_frame(points, variant):
    angle = np.deg2rad(variant["angle_deg"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    result = (points @ rotation.T) * variant["signs"]
    center = (result.min(0) + result.max(0)) / 2
    return result - center - np.ptp(result, axis=0) * variant["offset"]


def transform_polygon(polygon, variant):
    from shapely.geometry import Polygon

    outline = np.asarray(polygon.exterior.coords)
    angle = np.deg2rad(variant["angle_deg"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    sign = np.asarray(variant["signs"])
    new_outline = in_fold_frame(outline, variant)
    shift = new_outline[0] - (outline[0] @ rotation.T) * sign
    holes = [(np.asarray(ring.coords) @ rotation.T) * sign + shift for ring in polygon.interiors]
    return Polygon(new_outline, holes)


def triangulate(polygon, spacing):
    import shapely
    from shapely.geometry import box

    polygon = polygon.simplify(spacing * 0.025, preserve_topology=True)
    xmin, zmin, xmax, zmax = polygon.bounds
    vertices, faces, seen = [], [], {}
    margin = max(xmax - xmin, zmax - zmin)
    for xa, xb in ((xmin - margin, 0), (0, xmax + margin)):
        for za, zb in ((zmin - margin, 0), (0, zmax + margin)):
            portion = polygon.intersection(box(xa, za, xb, zb))
            for piece in shapely.get_parts(portion):
                if piece.geom_type != "Polygon" or piece.area < 1e-8:
                    continue
                boundary = shapely.segmentize(piece, spacing * 0.9)
                rings = (boundary.exterior, *boundary.interiors)
                perimeter = np.concatenate([np.asarray(ring.coords)[:-1] for ring in rings])
                x0, z0, x1, z1 = piece.bounds
                xx, zz = np.meshgrid(np.arange(np.ceil(x0 / spacing), np.ceil(x1 / spacing)) * spacing,
                                     np.arange(np.ceil(z0 / spacing), np.ceil(z1 / spacing)) * spacing)
                inside = np.column_stack((xx.ravel(), zz.ravel()))
                keep = (shapely.contains_xy(piece, inside[:, 0], inside[:, 1])
                        & (shapely.distance(piece.boundary, shapely.points(inside)) > spacing * 0.26))
                points = np.unique(np.round(np.vstack((perimeter, inside[keep])), 8), axis=0)
                if len(points) < 3:
                    continue
                triangles = Delaunay(points).simplices
                cover = shapely.covers(piece.buffer(2e-8), shapely.polygons(points[triangles]))
                a, b, c = points[triangles].transpose(1, 0, 2)
                u, v = b - a, c - a
                twice_area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
                for tri in triangles[cover & (twice_area > spacing**2 * 0.007)]:
                    sampled = []
                    for vertex in points[tri]:
                        key = tuple(vertex)
                        if key not in seen:
                            seen[key] = len(vertices)
                            vertices.append([vertex[0], 0, vertex[1]])
                        sampled.append(seen[key])
                    faces.append(sampled)
    if not faces:
        raise ValueError("Cloth outline did not produce triangles")
    return np.asarray(vertices), np.asarray(faces, dtype=np.int64)


def prepare_surface(source, member, variant):
    import shapely

    if source.suffix == ".json":
        outline = panel_outline(source, member)
        return (*triangulate(transform_polygon(outline, variant), variant["spacing_m"]), "sewing_panel")
    rest, faces = obj_mesh(source)
    if member == "direct":
        rest[:, [0, 2]] = in_fold_frame(rest[:, [0, 2]], variant)
        rest[:, 1] = 0
        return rest, faces, "public_mesh_connectivity"
    if member == "layered":
        rest[:, [0, 2]] = in_fold_frame(rest[:, [0, 2]], variant)
        rest[:, 1] -= rest[:, 1].min()
        rest[:, 1] *= min(1, 0.010 / max(1e-8, rest[:, 1].max()))
        return rest, faces, "layered_garment"
    projected = rest[faces][..., [0, 2]]
    outline = shapely.make_valid(shapely.union_all(shapely.buffer(shapely.polygons(projected), 0)))
    parts = [piece for piece in shapely.get_parts(outline) if piece.geom_type == "Polygon"]
    return (*triangulate(transform_polygon(max(parts, key=lambda item: item.area), variant), variant["spacing_m"]),
            "single_layer_outline")


def guide_vertices(rest, spacing):
    plane = rest[:, [0, 2]]
    cells = np.floor((plane - plane.min(0)) / spacing).astype(int)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    selected = np.zeros(len(rest), dtype=bool)
    for cell in np.unique(inverse):
        nodes = np.flatnonzero(inverse == cell)
        center = plane[nodes].mean(0)
        selected[nodes[np.argmin(np.linalg.norm(plane[nodes] - center, axis=1))]] = True
    return selected


def controls(rest, variant, fps=300):
    first_s, first_end, handoff, second_s = variant.get("first_timing_s", (0.06, 0.83, 1.03, 1.28))
    second_end = second_s + variant["second_s"]
    release = second_end + 0.16
    time = np.arange(round((release + 0.15) * fps) + 1) / fps
    a = np.pi * blend(time, first_s, first_end)
    b = np.pi * blend(time, second_s, second_end)
    ax, az = variant["hinge_m"]
    first_height = rest[:, 1].max()
    first = np.stack([rounded_fold(rest, 0, angle, ax, first_height) for angle in a])
    settled = first[-1]
    targets = np.stack([rounded_fold(shape, 2, angle, az, settled[:, 1].max()) for shape, angle in zip(first, b)])
    guide = guide_vertices(rest, 0.080)
    direction_a, direction_b = variant["grip_tangent"]
    free_a = np.flatnonzero(rest[:, 0] > 0)
    contact_a = np.array([rest[:, 0].max() * 0.87, direction_a * np.ptp(rest[:, 2])])
    grip_a = free_a[np.argmin(np.linalg.norm(rest[free_a][:, [0, 2]] - contact_a, axis=1))]

    x_limit = max(rest[:, 0].min(), settled[rest[:, 0] > 0, 0].min())
    contact_b = np.array([x_limit * (0.55 + 0.45 * direction_b), settled[:, 2].max() * 0.79])
    grip_b = []
    for half in (rest[:, 0] < 0, rest[:, 0] > 0):
        options = np.flatnonzero(half & (settled[:, 2] > 0) & (settled[:, 0] < 0))
        if len(options) == 0:
            raise ValueError("The first fold leaves no stacked grasp site on the moving second half")
        grip_b.append(options[np.argmin(np.linalg.norm(settled[options][:, [0, 2]] - contact_b, axis=1))])
    holds = np.where((time < handoff)[:, None], rest[:, 0] <= 0, rest[:, 2] <= 0) | guide
    holds[time < handoff, grip_a] = True
    holds[np.ix_((time >= second_s) & (time < release), grip_b)] = True
    phase_names = ("first_fold", "first_hold", "handoff", "second_fold", "second_hold", "settle")
    phase = np.searchsorted([first_end, handoff, second_s, second_end, release], time, side="right").astype(np.int8)
    return time, targets, holds, phase, phase_names, (int(grip_a), *map(int, grip_b)), (first_end, second_end)


def layer_check(rest, faces, reference, measured, second):
    if second:
        groups = (rest[:, 0] > 0).astype(int) + 2 * (rest[:, 2] > 0).astype(int)
        n_groups = 4
    else:
        groups = (rest[:, 0] > 0).astype(int)
        n_groups = 2
    centroids = rest[faces].mean(1)
    labels = (centroids[:, 0] > 0).astype(int)
    if second:
        labels += 2 * (centroids[:, 2] > 0).astype(int)
    if len(np.unique(groups)) != n_groups:
        return {"reference_overlap_rays": 0, "matched_rays": 0, "match_ratio": 0.0}
    end = reference[:, [0, 2]]
    inset = np.ptp(end, axis=0) * 0.04
    low, high = end.min(0) + inset, end.max(0) - inset

    def collect(x):
        return np.array([[len(hit) for hit in probe_columns(x, faces[labels == i], low, high, count=13)]
                         for i in range(n_groups)])

    expected = collect(reference)
    checked = np.all(expected > 0, axis=0)
    matched = np.all(collect(measured) == expected, axis=0) & checked
    totals = expected[:, checked].sum(0)
    histogram = {int(key): int((totals == key).sum()) for key in np.unique(totals)}
    return {"reference_overlap_rays": int(checked.sum()), "matched_rays": int(matched.sum()),
            "match_ratio": float(matched.sum() / max(1, checked.sum())), "reference_layer_histogram": histogram}


def generate(directory, asset, variant):
    from check_nedo_fold import ipc

    source, member, split = ASSETS[asset]
    name = f"{asset}-{variant['name']}"
    rest, faces, mode = prepare_surface(directory / "sources" / source, member, variant)
    rest = np.ascontiguousarray(rest, dtype=np.float32).astype(np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    base = {"name": name, "split": split, "source_asset": source, "source_panel": member, "geometry": mode,
            "vertices": len(rest), "triangles": len(faces), "variant": variant,
            "teacher": "NeDO 10 + DAT with scripted grasp positions and sparse crease guides"}
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    cloth = ipc.CollisionMesh(np.asfortranarray(rest), edges.astype(np.int32), faces.astype(np.int32))
    if ipc.has_intersections(cloth, rest, ipc.SweepAndPrune()):
        return base | {"eligible": False, "rejected": "source rest pose intersects"}
    time, targets, masks, phase, phase_names, grips, endpoints = controls(rest, variant)
    path = directory / "episodes" / f"{name}.npz"
    teacher(path, rest, faces, masks, targets, floor=-0.01)
    with np.load(path) as stored:
        data = {key: stored[key] for key in stored.files}
    pos = data["positions"]
    report = audit_reference(pos, data["rest"], data["faces"], data["edges"])
    first = int(np.searchsorted(time, endpoints[0]))
    layers_a = layer_check(rest, faces, targets[first], pos[first], False)
    layers_b = layer_check(rest, faces, targets[-1], pos[-1], True)
    enough = layers_a["reference_overlap_rays"] >= 20 and layers_b["reference_overlap_rays"] >= 20
    completed = enough and layers_a["match_ratio"] >= 0.86 and layers_b["match_ratio"] >= 0.86
    number_bad = len(report["pose_intersections_frames"]) + len(report["unsafe_committed_frame_segments"])
    phase_counts = {label: int((phase == i).sum()) for i, label in enumerate(phase_names)}
    # Keep phase tags and the geometric reference in the same archive as the teacher states.
    output = path.with_suffix(".partial.npz")
    data.update(phase=phase, phase_names=np.asarray(phase_names), grip_ids=grips, guide_reference=targets.astype(np.float32))
    np.savez_compressed(output, **data)
    output.replace(path)
    write_json(path.with_suffix(".ccd.json"), report)
    pins = masks.copy()
    pin_peak = 1000 * np.linalg.norm((pos - data["pin_targets"])[pins], axis=-1).max()
    return base | {"path": manifest_path(path), "eligible": bool(number_bad == 0 and completed),
                   "independent_ipc": {"intersecting_poses": len(report["pose_intersections_frames"]),
                                       "unsafe_frame_paths": len(report["unsafe_committed_frame_segments"])},
                   "grip_ids": grips, "prescribed_pin_peak_error_mm": float(pin_peak), "phase_frames": phase_counts,
                   "frames": len(pos), "first_fold": layers_a, "second_fold": layers_b}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--assets", choices=ASSETS, nargs="+", default=list(ASSETS))
    parser.add_argument("--variants", nargs="+", choices=[v["name"] for v in VARIANTS],
                        help="Override the fold variants configured for the selected assets")
    parser.add_argument("--base-dataset", type=Path, default=ENDTOEND / "dataset.json")
    args = parser.parse_args()
    directory = args.output.resolve()
    sources = acquire(directory / "sources")
    index = directory / "public-folds.json"
    existing = json.loads(index.read_text(encoding="utf-8"))["episodes"] if index.is_file() else []
    episodes = {row["name"]: row for row in existing}
    for asset in args.assets:
        selected = args.variants or DEFAULT_VARIANTS.get(asset, ("cross", "offset"))
        for variant in (v for v in VARIANTS if v["name"] in selected):
            try:
                row = generate(directory, asset, variant)
            except (RuntimeError, ValueError) as error:
                row = {"name": f"{asset}-{variant['name']}", "eligible": False, "source_asset": ASSETS[asset][0],
                       "split": ASSETS[asset][2], "rejected": str(error)}
            episodes[row["name"]] = row
            print(json.dumps(row), flush=True)
            write_json(index, {"sources": sources, "episodes": list(episodes.values())})
    original = json.loads(args.base_dataset.read_text(encoding="utf-8"))
    original_episodes = [row for row in original["episodes"] if row["name"] not in episodes]
    write_json(directory / "dataset.json", original | {"public_fold_sources": sources,
              "episodes": original_episodes + [row for row in episodes.values() if row["eligible"]]})


if __name__ == "__main__":
    main()
