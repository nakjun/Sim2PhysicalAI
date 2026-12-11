"""Run the official NeDO training recipe with a width-48 LiNE model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import pickle
from shutil import copyfile, copyfileobj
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
CHECKPOINT = "checkpoint.pt"
PREVIOUS_CHECKPOINT = "checkpoint.previous.pt"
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


def resume_checkpoint(output, config, load):
    expected = config.to_dict()
    for name in (CHECKPOINT, PREVIOUS_CHECKPOINT):
        path = output / name
        if not path.is_file():
            continue
        try:
            payload = load(path)
            saved = payload["config"]
            settings = dict(saved["train"], save_every=expected["train"]["save_every"])
            if dict(saved, train=settings) == expected:
                return path, payload["step"]
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, KeyError, TypeError, ValueError):
            continue
    raise ValueError("No readable v0.14B checkpoint matches the current training configuration")


def save_with_backup(save, resume, step):
    previous_step = step if resume and resume.name == CHECKPOINT else None
    backup_step = step if resume and resume.name == PREVIOUS_CHECKPOINT else None

    def write(path, payload):
        nonlocal previous_step, backup_step
        path = Path(path)
        if path.name != CHECKPOINT:
            return save(path, payload)
        if previous_step is not None and path.is_file():
            backup = path.with_name(PREVIOUS_CHECKPOINT)
            pending = backup.with_suffix(".tmp")
            copyfile(path, pending)
            pending.replace(backup)
            backup_step = previous_step
        save(path, payload)
        previous_step = payload["step"]
        progress = path.with_name("checkpoint-status.json")
        pending = progress.with_suffix(".tmp")
        pool = payload["pool"]["episodes"]
        robot_slots = sum(record["sequence"]["garment"].startswith("panda/") for record in pool)
        pending.write_text(json.dumps({"step": previous_step, "backup_step": backup_step, "robot_slots": robot_slots,
                                       "pool_size": len(pool)}) + "\n", encoding="utf-8")
        pending.replace(progress)
        print(json.dumps({"event": "checkpoint", "step": previous_step, "backup_step": backup_step}), flush=True)

    return write


def supervise(args):
    command = [sys.executable, "-Bu", str(Path(__file__).resolve()), "train"]
    for name in ("upstream", "data_root", "smpl_root", "source_files", "output", "steps",
                 "graph_buckets", "checkpoint_every"):
        value = getattr(args, name)
        if value is not None:
            command.extend(("--" + name.replace("_", "-"), str(value)))
    for key in ("robot_data", "robot_starts"):
        for path in getattr(args, key):
            command.extend(("--" + key.replace("_", "-"), str(path)))
    if args.robot_data:
        command.extend(("--robot-fraction", str(args.robot_fraction)))

    def checkpoint_signature():
        return tuple((name, (args.output / name).stat().st_mtime_ns) for name in (CHECKPOINT, PREVIOUS_CHECKPOINT)
                     if (args.output / name).is_file())

    stalled = 0
    while True:
        before = checkpoint_signature()
        resume = ["--resume"] if args.resume or before else []
        oom = False
        with subprocess.Popen(command + resume, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as child:
            for line in child.stdout:
                print(line, end="", flush=True)
                oom |= "OutOfMemoryError:" in line or "CUDA out of memory" in line
        if child.returncode == 0 or not oom:
            return child.returncode
        after = checkpoint_signature()
        stalled = 0 if after != before else stalled + 1
        if not after or stalled > args.max_restarts:
            return child.returncode
        print(json.dumps({"event": "retry", "reason": "CUDA out of memory", "unchanged_checkpoint_failures": stalled}),
              flush=True)
        sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "train", "recover"))
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--data-root", type=Path, default=Path.home() / ".local/share/line-v014b/datasets")
    parser.add_argument("--smpl-root", type=Path)
    parser.add_argument("--source-files", type=Path, default=SOURCE_FILES)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/line-v0.14B")
    parser.add_argument("--steps", type=int, help="Stop after this upstream step without altering the training schedule")
    parser.add_argument("--resume", action="store_true", help="Continue the v0.14B run in the output directory")
    parser.add_argument("--graph-buckets", type=int, help="Limit cached CUDA graphs. Zero uses NeDO's dynamic batch path")
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--max-restarts", type=int, default=2, help="CUDA OOM retries allowed without making a new save")
    parser.add_argument("--robot-data", type=Path, action="append", default=[], help="Additional 300 Hz Panda training manifests")
    parser.add_argument("--robot-starts", type=Path, action="append", default=[],
                        help="Audited classical physics poses used only to initialize robot clips")
    parser.add_argument("--robot-fraction", type=float, default=.25, help="Episode sampling probability for Panda")
    args = parser.parse_args()
    if args.graph_buckets is not None and args.graph_buckets < 0:
        parser.error("--graph-buckets must be nonnegative")
    if args.checkpoint_every < 1 or args.max_restarts < 0:
        parser.error("Checkpoint interval must be positive and retry limit nonnegative")
    if not 0 < args.robot_fraction < 1 or args.robot_starts and not args.robot_data:
        parser.error("Provide robot manifests and a mixed-sampling probability between zero and one")
    if args.action == "recover":
        sys.exit(supervise(args))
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
    robot_catalog, robot_plan = (), {}
    if args.robot_data:
        from line_v014_robot_data import read_catalog

        robot_catalog, robot_plan = read_catalog(args.robot_data, args.robot_starts, args.robot_fraction)
    version = "v0.16B" if robot_catalog else "v0.14B"
    print(json.dumps({"version": version, "parameters": parameters, "expected_garments": garments,
                      "vto_motions": motions, "missing": missing} | robot_plan, ensure_ascii=False), flush=True)
    if args.action == "train":
        if missing:
            parser.error("Training inputs are incomplete")
        checkpoint, resumed_step = None, None
        config = replace(config, train=replace(config.train, save_every=args.checkpoint_every))
        if args.resume:
            from nedo.config import load_checkpoint
            try:
                checkpoint, resumed_step = resume_checkpoint(args.output, config, load_checkpoint)
            except ValueError as error:
                parser.error(str(error))
        elif any((args.output / name).exists() for name in (CHECKPOINT, PREVIOUS_CHECKPOINT, "train.jsonl")):
            parser.error("The output already contains a run")
        if robot_catalog:
            from line_v014_robot_data import install_robot_sampler

            robot_manifest = args.output / "robot-data.json"
            if args.resume:
                if not robot_manifest.is_file() or json.loads(robot_manifest.read_text(encoding="utf-8")) != robot_plan:
                    parser.error("Panda sampling configuration changed after training started")
            else:
                pending = robot_manifest.with_suffix(".tmp")
                pending.write_text(json.dumps(robot_plan, indent=2) + "\n", encoding="utf-8")
                pending.replace(robot_manifest)
            install_robot_sampler(robot_catalog, args.robot_fraction)
        elif (args.output / "robot-data.json").exists():
            parser.error("Pass the original Panda data options when continuing mixed training")
        if args.graph_buckets is not None:
            from nedo.train import batch
            batch._MAX_STATIC_BUCKETS = args.graph_buckets
        from nedo.train import runner
        runner.save_checkpoint = save_with_backup(runner.save_checkpoint, checkpoint, resumed_step)
        if checkpoint:
            event = json.dumps({"event": "resume", "step": resumed_step, "checkpoint": checkpoint.name})
            with (args.output / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(event + "\n")
            print(event, flush=True)
        train(config, args.output, steps=args.steps, resume=checkpoint)
    elif args.action == "check" and missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
