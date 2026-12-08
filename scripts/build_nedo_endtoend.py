"""Prepare public garment assets and offline teachers for single-pass cloth training."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfileobj
from types import SimpleNamespace
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

import numpy as np

from run_nedo_robot_four_layer import blend, rounded_fold, sheet, write_json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "nedo-endtoend"
LEGACY = ROOT / "outputs" / "nedo-multires-dataset"
SOURCES = {
    "hood.zip": "https://drive.google.com/file/d/1RdA4L6Fy50VsKZ8k7ySp5ps5YtWoHSgs/view",
    "contourcraft.zip": "https://drive.google.com/file/d/1NfxAeaC2va8TWMjiO_gbAcVPnZ8BYFPD/view",
    "vto-tshirt.obj": "https://github.com/isantesteban/vto-dataset/blob/2386902f7686599f01c31dbdd8377a8cfe4e04ca/tshirt/tshirt.obj",
    "vto-dress.obj": "https://github.com/isantesteban/vto-dataset/blob/2386902f7686599f01c31dbdd8377a8cfe4e04ca/dress/dress.obj",
    "vto-tshirt_shape00_01_01.pkl": "https://github.com/isantesteban/vto-dataset/blob/2386902f7686599f01c31dbdd8377a8cfe4e04ca/tshirt/simulations/tshirt_shape00_01_01.pkl",
    "vto-dress_shape00_01_01.pkl": "https://github.com/isantesteban/vto-dataset/blob/2386902f7686599f01c31dbdd8377a8cfe4e04ca/dress/simulations/dress_shape00_01_01.pkl",
}
GARMENTS = (
    ("hood-shorts", "hood.zip", "hood_data/aux_data/garment_meshes/hood/shorts.obj"),
    ("hood-longsleeve", "hood.zip", "hood_data/aux_data/garment_meshes/hood/longsleeve.obj"),
    ("contourcraft-scarf", "contourcraft.zip", "ccraft_data/aux_data/garment_meshes/smpl/ben_004::scarf.obj"),
    ("contourcraft-shortsleeve", "contourcraft.zip", "ccraft_data/aux_data/garment_meshes/smpl/shortsleeve.obj"),
    ("vto-tshirt", "vto-tshirt.obj", None),
    ("vto-dress", "vto-dress.obj", None),
)


def fetch_sources(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, link in SOURCES.items():
        path = directory / name
        if path.is_file():
            continue
        if name.endswith(".zip"):
            file_id = link.split("/")[-2]
            url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
        else:
            url = link.replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
        staging = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=120) as content, staging.open("wb") as file:
            if content.headers.get_content_type() == "text/html":
                raise ValueError(f"{name} returned a web page instead of the public asset")
            copyfileobj(content, file)
        if name.endswith(".zip") and not is_zipfile(staging):
            raise ValueError(f"{name} is not a complete ZIP archive")
        staging.replace(path)
        print(f"Downloaded {name}: {path.stat().st_size:,} bytes", flush=True)


def manifest_path(path):
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def mesh_for(source, member, limit):
    import fast_simplification
    import trimesh

    if member is None:
        # The VTO OBJs reference textures that are irrelevant to simulation.
        geometry = []
        for row in source.read_bytes().splitlines():
            if row.startswith(b"v "):
                geometry.append(row)
            elif row.startswith(b"f "):
                indices = [token.split(b"/", 1)[0] for token in row.split()[1:]]
                geometry.append(b"f " + b" ".join(indices))
        mesh = trimesh.load_mesh(BytesIO(b"\n".join(geometry)), file_type="obj", process=True)
    else:
        with ZipFile(source) as archive:
            mesh = trimesh.load_mesh(BytesIO(archive.read(member)), file_type="obj", process=True, skip_materials=True)
    vertices, faces = mesh.vertices, mesh.faces
    original_count = len(vertices)
    if original_count > limit:
        target_faces = int(len(faces) * limit / original_count)
        vertices, faces = fast_simplification.simplify(vertices.copy(), faces.copy(), target_count=target_faces)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True, validate=True)
    mesh.remove_unreferenced_vertices()
    rest = np.asarray(mesh.vertices).copy()
    rest -= np.mean(mesh.bounds, axis=0)
    return rest, np.asarray(mesh.faces), original_count


def garment_controls(rest, time, phase):
    support = rest[:, 1] >= np.quantile(rest[:, 1], 0.92)
    bottom = rest[:, 1] <= np.quantile(rest[:, 1], 0.10)
    grip = np.flatnonzero(bottom)[np.argmax(rest[bottom, 0])]
    mask = support.copy()
    mask[grip] = True
    envelope = blend(time, 0.05, 0.82)
    size = min(np.ptp(rest[:, 1]) * 0.36, 0.15)
    t = 2 * np.pi * time / time[-1]
    targets = np.broadcast_to(rest, (len(time), *rest.shape)).copy()
    targets[:, grip] += size * envelope[:, None] * np.column_stack((0.5 * np.sin(t + phase),
                                                                   0.42 * (1 - np.cos(t)), np.sin(t)))
    return np.broadcast_to(mask, targets.shape[:2]), targets


def two_fold_controls(rest, time, index):
    first = np.pi * blend(time, 0.08, 0.80 + 0.08 * index)
    second = np.pi * blend(time, 1.10 + 0.07 * index, time[-1] - 0.13)
    hinge_a, hinge_b = 0.012 + 0.002 * index, 0.017 + 0.002 * index
    first_height = float(2 * hinge_a / np.pi)
    targets = np.asarray([rounded_fold(rounded_fold(rest, 0, a, hinge_a, 0), 2, b, hinge_b, first_height)
                          for a, b in zip(first, second)])
    res = round(len(rest)**0.5)
    line = np.arange(res) % 4 == 0
    line[-1] = True
    passive_guides = (line[:, None] & line[None, :]).ravel()
    hold_x = (rest[:, 0] <= 0) | passive_guides
    hold_z = (rest[:, 2] <= 0) | passive_guides
    return np.where((time < 1.0 + 0.07 * index)[:, None], hold_x, hold_z), targets


def teacher(path, rest, faces, masks, targets, *, floor):
    import torch
    from run_nedo_fold import as_array, make_fold_problem
    from nedo.state import Control, State

    if path.is_file():
        with np.load(path) as saved:
            if (np.array_equal(saved["rest"], rest.astype(np.float32)) and np.array_equal(saved["faces"], faces)
                    and np.array_equal(saved["pinned"], masks) and float(saved["floor_m"]) == floor):
                return
    options = SimpleNamespace(device="cuda", iterations=10, max_scale=0.0015)
    rest = torch.tensor(rest, dtype=torch.float32)
    faces = torch.tensor(faces, dtype=torch.long)
    solver, _, _, _, _, physics = make_fold_problem(options, surface=(rest, faces, torch.tensor(masks[0].copy())))
    device = solver.model.rest.device
    solver.trace_enabled = False
    sequence = torch.as_tensor(targets, dtype=torch.float32, device=device)
    state = State(solver.model.rest.clone(), torch.zeros_like(solver.model.rest))
    empty = state.positions.new_empty((0, 3))
    snapshots, commands = [as_array(state.positions)], [targets[0]]
    previous = None
    with torch.no_grad():
        for k, mask in enumerate(masks[1:], 1):
            if not np.array_equal(mask, previous):
                previous = mask
                solver.model.pinned.copy_(torch.from_numpy(mask.copy()))
                solver.pin_indices = solver.model.pinned.nonzero().flatten()
                solver.has_pins = solver.pin_indices.numel() > 0
                offset = state.positions - sequence[k - 1]
                start = k - 1
            command = sequence[k] + (1 - blend(k, start, start + 45)) * offset
            control = Control(empty, empty, command[solver.pin_indices])
            solver.prepare(state, control)
            for _ in range(10):
                solver.accept(state, solver.iterate(state, control, compute_energy=False))
            solver.finish(state)
            snapshots.append(as_array(state.positions))
            commands.append(as_array(command))
    positions = np.asarray(snapshots)
    if not np.isfinite(positions).all():
        raise RuntimeError(f"Non-finite teacher episode {path.stem}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, rest=rest.numpy(), faces=faces.numpy(), edges=as_array(solver.model.edges),
                        positions=positions, pinned=masks, pin_targets=np.asarray(commands, np.float32),
                        time_s=np.arange(len(positions)) * physics.dt, floor_m=floor)
    temp.replace(path)


def records(output, legacy, max_vertices):
    archive_records = []
    source_dir = output / "sources"
    for filename, url in SOURCES.items():
        path = source_dir / filename
        entry = {"name": filename, "url": url, "downloaded": path.is_file()}
        if path.is_file():
            with path.open("rb") as file:
                entry.update(bytes=path.stat().st_size, sha256=hashlib.file_digest(file, "sha256").hexdigest())
        archive_records.append(entry)
    legacy_manifest = json.loads((legacy / "episodes.json").read_text(encoding="utf-8"))
    result = [{"name": v["episode"], "split": v["split"], "teacher": "NeDO 10 + DAT",
               "path": manifest_path((legacy / "episodes" / v["episode"] / "fold_trajectory.npz").resolve())}
              for v in legacy_manifest["episodes"] if v["split"] in ("train", "validation")]
    for idx, (label, filename, member) in enumerate(GARMENTS):
        if not (source_dir / filename).is_file():
            continue
        rest, faces, original = mesh_for(source_dir / filename, member, max_vertices)
        sides = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        _, incidence = np.unique(sides, axis=0, return_counts=True)
        if incidence.max() > 2:
            print(f"{label}: skipped a non-manifold remeshed asset", flush=True)
            continue
        time = np.arange(301) / 300
        masks, targets = garment_controls(rest, time, idx * 0.55)
        path = output / "episodes" / f"{label}.npz"
        teacher(path, rest, faces, masks, targets, floor=-10.0)
        result.append({"name": label, "split": "validation" if label == "vto-dress" else "train",
                       "teacher": "NeDO 10 + DAT, synthetic grasp controls", "asset": filename, "member": member,
                       "source_vertices": original, "teacher_vertices": len(rest), "path": manifest_path(path)})
        print(f"{label}: {original} -> {len(rest)} vertices, {len(time)-1} steps", flush=True)
    for idx, resolution in enumerate((13, 19, 23, 27)):
        rest, faces, _ = sheet(resolution)
        time = np.arange(571 + 24 * idx) / 300
        masks, targets = two_fold_controls(rest, time, idx)
        path = output / "episodes" / f"sequential-r{resolution}.npz"
        teacher(path, rest, faces, masks, targets, floor=-0.01)
        result.append({"name": path.stem, "split": "validation" if resolution == 27 else "train",
                       "teacher": "NeDO 10 + DAT, independent sequential fixture variant", "path": manifest_path(path)})
        print(f"{path.stem}: {len(time)-1} steps", flush=True)
    return {"sources": archive_records, "amass_cmu": {"status": "official account access required",
             "url": "https://amass.is.tue.mpg.de/"}, "exact_nedo_training_index_published": False,
            "vto_pickles": "downloaded reference motions; these clips are not training targets in this run",
            "episodes": result}


def audit_teachers(output):
    from run_nedo_robot_four_layer import audit_reference

    path = output / "dataset.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for entry in manifest["episodes"]:
        source = ROOT / entry["path"]
        old_audit = source.parent / "fold_ccd_summary.json"
        if source.name == "fold_trajectory.npz" and old_audit.is_file():
            report = json.loads(old_audit.read_text(encoding="utf-8"))
        else:
            with np.load(source) as data:
                report = audit_reference(*(data[k] for k in ("positions", "rest", "faces", "edges")))
        poses = len(report["pose_intersections_frames"])
        paths = len(report["unsafe_committed_frame_segments"])
        entry["independent_ipc"] = {"intersecting_poses": poses, "unsafe_frame_paths": paths}
        entry["eligible"] = poses == paths == 0
        print(entry["name"], entry["independent_ipc"], "eligible", entry["eligible"], flush=True)
    write_json(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--max-source-vertices", type=int, default=950)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fetch", action="store_true", help="Download missing public source assets before generation")
    args = parser.parse_args()
    if args.max_source_vertices < 300:
        parser.error("source mesh target must be at least 300 vertices")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.audit_only:
        audit_teachers(output)
        return
    if args.fetch:
        fetch_sources(output / "sources")
    manifest = records(output, LEGACY, args.max_source_vertices)
    write_json(output / "dataset.json", manifest)


if __name__ == "__main__":
    main()
