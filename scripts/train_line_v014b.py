"""Run the official NeDO training recipe with a width-48 LiNE model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import pickle
from shutil import copyfileobj
import subprocess
import sys
from time import sleep
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "outputs/nedo-upstream-training"
SOURCE_FILES = ROOT / "outputs/nedo-endtoend/sources"
NEDO_COMMIT = "5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4"
VTO_COMMIT = "2386902f7686599f01c31dbdd8377a8cfe4e04ca"
VTO_REPO = "isantesteban/vto-dataset"
WIDTH = 48
SMPL_FILES = ("basicmodel_f_lbs_10_207_0_v1.1.0.pkl", "basicmodel_m_lbs_10_207_0_v1.1.0.pkl",
              "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl")


def fetch(url):
    request = Request(url, headers={"User-Agent": "LiNE-v0.14B data preparation"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as response:
                return response.read()
        except (URLError, TimeoutError, OSError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def prepare_motions(motion_dir):
    tree = json.loads(fetch(f"https://api.github.com/repos/{VTO_REPO}/git/trees/{VTO_COMMIT}?recursive=1"))
    if tree["truncated"]:
        raise ValueError("The VTO source listing is incomplete")
    prefix = "dress/simulations/dress_shape01_"
    paths = sorted(row["path"] for row in tree["tree"] if row["path"].startswith(prefix) and row["path"].endswith(".pkl"))
    if not paths:
        raise ValueError("The pinned VTO revision has no official dress motions")
    motion_dir.mkdir(parents=True, exist_ok=True)

    def convert(path):
        target = motion_dir / (Path(path).stem + ".npz")
        if target.is_file():
            return
        data = pickle.loads(fetch(f"https://raw.githubusercontent.com/{VTO_REPO}/{VTO_COMMIT}/{quote(path)}"),
                            encoding="latin1")
        pose, translation = (np.asarray(data[key], dtype=np.float32) for key in ("pose", "translation"))
        if pose.shape != (len(translation), 72) or translation.shape[1:] != (3,):
            raise ValueError(f"Unexpected motion format in {path}")
        pending = target.with_suffix(".tmp")
        with pending.open("wb") as stream:
            np.savez_compressed(stream, pose=pose, translation=translation)
        pending.replace(target)
        print(f"Prepared VTO {target.name}", flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in pool.map(convert, paths):
            pass
    return len(paths)


def smpl_directory(source, default):
    if source is None:
        return default
    source = source.resolve()
    if source.suffix.lower() != ".zip":
        return source
    with ZipFile(source) as archive:
        members = {Path(name).name: name for name in archive.namelist() if Path(name).name in SMPL_FILES}
        if SMPL_FILES[0] not in members:
            raise ValueError("The SMPL ZIP does not contain the expected v1.1.0 female model")
        default.mkdir(parents=True, exist_ok=True)
        for name, member in members.items():
            target = default / name
            if target.is_file() and target.stat().st_size == archive.getinfo(member).file_size:
                continue
            pending = target.with_suffix(".tmp")
            with archive.open(member) as input_stream, pending.open("wb") as output_stream:
                copyfileobj(input_stream, output_stream)
            pending.replace(target)
    return default


def prepare_garments(config, source_files):
    from prepare_data import save_garment
    from nedo.train.smpl import transfer_smplx

    data = config.data
    found = 0
    hood = Path(data.hood_root) / "nedo_garments"
    hood.mkdir(parents=True, exist_ok=True)

    def save(raw, target):
        pending = target.with_suffix(".tmp")
        save_garment(raw, pending)
        pending.replace(target)

    if any(not (hood / f"{name}.pt").is_file() for name in data.hood_garments):
        # Stream the large HOOD dictionary directly from its official ZIP.
        with ZipFile(source_files / "hood.zip") as archive:
            with archive.open("hood_data/aux_data/garments_dict.pkl") as stream:
                garments = pickle.load(stream, encoding="latin1")
        for name in data.hood_garments:
            target = hood / f"{name}.pt"
            if not target.is_file():
                save(garments[name], target)
        del garments
    found += len(data.hood_garments)

    ccraft = Path(data.ccraft_root) / "nedo_garments"
    ccraft.mkdir(parents=True, exist_ok=True)
    canonical = "ccraft_data/aux_data/body_models/canonical_meshes"
    from nedo.train.smpl import resolve_smpl_file
    try:
        resolve_smpl_file(Path(data.smpl_root))
        model_available = True
    except (FileNotFoundError, ValueError):
        model_available = False
    with ZipFile(source_files / "contourcraft.zip") as archive:
        names = set(archive.namelist())
        for name in data.ccraft_garments:
            target = ccraft / f"{name}.pt"
            if not target.is_file():
                source = f"ccraft_data/aux_data/garment_dicts/smpl/{name}.pkl"
                if source in names:
                    with archive.open(source) as stream:
                        save(pickle.load(stream, encoding="latin1"), target)
                elif model_available:
                    canonical_dir = ccraft.parent.parent / canonical
                    canonical_dir.mkdir(parents=True, exist_ok=True)
                    for path in names:
                        if Path(path).parent.as_posix() == canonical and path.endswith(".obj"):
                            mesh = canonical_dir / Path(path).name
                            if not mesh.is_file():
                                mesh.write_bytes(archive.read(path))
                    source = f"ccraft_data/aux_data/garment_dicts/smplx/{name}.pkl"
                    with archive.open(source) as stream:
                        raw = pickle.load(stream, encoding="latin1")
                    save(transfer_smplx(raw, ccraft.parent.parent / canonical, data.smpl_root,
                                        config.physics.body_contact_radius), target)
                else:
                    print(f"SMPL needed for ContourCraft {name}", flush=True)
            found += target.is_file()
    return found


def check_inputs(config):
    import torch
    from nedo.train.smpl import resolve_smpl_file

    data = config.data
    missing = []
    genders = set()
    sources = [(data.hood_root, name) for name in data.hood_garments]
    sources += [(data.ccraft_root, name) for name in data.ccraft_garments]
    for root, name in sources:
        path = Path(root) / "nedo_garments" / f"{name}.pt"
        if path.is_file():
            genders.add(torch.load(path, map_location="cpu", weights_only=True)["gender"])
        else:
            missing.append(f"garment cache {name}")
    for gender in sorted(genders or {"female"}):
        try:
            resolve_smpl_file(Path(data.smpl_root), gender)
        except (FileNotFoundError, ValueError) as error:
            missing.append(str(error))
    count = len(list(Path(data.motion_root).glob("*.npz")))
    if count < 55:
        missing.append(f"VTO motion cache ({count}/55 files)")
    return missing, len(sources), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "train"))
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--data-root", type=Path, default=Path.home() / ".local/share/line-v014b/datasets")
    parser.add_argument("--smpl-root", type=Path)
    parser.add_argument("--source-files", type=Path, default=SOURCE_FILES)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/line-v0.14B")
    parser.add_argument("--steps", type=int, help="Stop after this upstream step without altering the training schedule")
    parser.add_argument("--resume", action="store_true", help="Continue the v0.14B run in the output directory")
    parser.add_argument("--graph-buckets", type=int, help="Limit cached CUDA graphs. Zero uses NeDO's dynamic batch path")
    args = parser.parse_args()
    if args.graph_buckets is not None and args.graph_buckets < 0:
        parser.error("--graph-buckets must be nonnegative")
    upstream = args.upstream.resolve()
    result = subprocess.run(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True, capture_output=True)
    if result.returncode or result.stdout.strip() != NEDO_COMMIT:
        parser.error(f"Expected the official NeDO training checkout at {NEDO_COMMIT}")
    sys.path.insert(0, str(upstream))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    from dataclasses import asdict, replace
    from nedo.nn.network import LearnedOptimizer
    from nedo.train import load_train_config, train

    args.output.mkdir(parents=True, exist_ok=True)
    data = args.data_root.resolve()
    smpl_path = smpl_directory(args.smpl_root, data / "SMPL_python_v.1.1.0")
    config_path = args.output / "train.yaml"
    config_path.write_text(yaml.safe_dump({
        "base_config": str(upstream / "train.yaml"),
        "network": {"width": WIDTH},
        "data": {
            "smpl_root": str(smpl_path),
            "hood_root": str(data / "hood_data"),
            "ccraft_root": str(data / "ccraft_data"),
            "vto_root": str(data / "vto-dataset/dress"),
            "motion_root": str(data / "vto-dataset/motions_dress_shape01_30hz"),
        },
    }, sort_keys=False), encoding="utf-8")
    original = load_train_config(upstream / "train.yaml")
    config = load_train_config(config_path)
    if replace(config, data=original.data, network=replace(config.network, width=original.network.width)) != original:
        raise ValueError("Only network width and dataset paths may change")
    if args.action == "prepare":
        count = prepare_motions(Path(config.data.motion_root))
        garments = prepare_garments(config, args.source_files)
        print(f"Prepared {count} motions and {garments} garment caches", flush=True)
    missing, garments, motions = check_inputs(config)
    parameters = sum(p.numel() for p in LearnedOptimizer(**asdict(config.network)).parameters())
    print(json.dumps({"version": "v0.14B", "parameters": parameters, "expected_garments": garments,
                      "vto_motions": motions, "missing": missing}, ensure_ascii=False), flush=True)
    if args.action == "train":
        if missing:
            parser.error("Training inputs are incomplete")
        checkpoint = args.output / "checkpoint.pt"
        if args.resume:
            from nedo.config import load_checkpoint
            if not checkpoint.is_file() or load_checkpoint(checkpoint)["config"] != config.to_dict():
                parser.error("The v0.14B checkpoint must match the current training configuration")
        elif checkpoint.exists() or (args.output / "train.jsonl").exists():
            parser.error("The output already contains a run")
        if args.graph_buckets is not None:
            from nedo.train import batch
            batch._MAX_STATIC_BUCKETS = args.graph_buckets
        train(config, args.output, steps=args.steps, resume=checkpoint if args.resume else None)
    elif args.action == "check" and missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
