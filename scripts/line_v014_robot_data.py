"""Add Panda controls to the native v0.14B episode sampler."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch


@lru_cache(maxsize=16)
def archive(path):
    with np.load(path, allow_pickle=False) as raw:
        return {key: raw[key] for key in raw.files}


@dataclass(frozen=True)
class RobotEpisode:
    name: str
    cloth: Path
    collider: Path
    physical_start: Path | None


def read_catalog(roots, physical_roots, probability):
    episodes, input_hashes, reference_hashes = {}, {}, {}
    known = {}
    for root in roots:
        source = root / "dataset.json"
        contents = source.read_bytes()
        digest = sha256(contents).hexdigest()
        inputs = json.loads(contents)
        if inputs["physics_hz"] != 300 or inputs["teacher_trajectories"]:
            raise ValueError(f"Expected 300 Hz control-only episodes in {source}")
        input_hashes[str(root.resolve())] = digest
        known[digest] = set()
        for row in inputs["episodes"]:
            if row["split"] != "train":
                continue
            name = row["name"]
            if name in episodes:
                raise ValueError(f"Duplicate Panda training episode {name}")
            cloth, collider = (root / row[k] for k in ("episode", "colliders"))
            if not cloth.is_file() or not collider.is_file():
                raise FileNotFoundError(f"Panda inputs are missing for {name}")
            episodes[name] = RobotEpisode(name, cloth, collider, None)
            known[digest].add(name)
    for folder in physical_roots:
        manifest = folder / "manifest.json"
        contents = manifest.read_bytes()
        cache = json.loads(contents)
        config = cache["config"]
        if config["solver"] != "Newton VBD" or config["dataset_sha256"] not in known:
            raise ValueError(f"Invalid independent physics cache {manifest}")
        allowed = known[config["dataset_sha256"]]
        targets = {}
        for name, checks in cache["results"].items():
            if name not in allowed:
                raise ValueError(f"Physics start is outside the training split: {name}")
            if checks["clean_through"] < 1:
                continue
            target = folder / f"{name}.npz"
            targets[name] = sha256(target.read_bytes()).hexdigest()
            episode = episodes[name]
            episodes[name] = RobotEpisode(name, episode.cloth, episode.collider, target)
        reference_hashes[str(folder.resolve())] = {"manifest": sha256(contents).hexdigest(), "starts": targets}
    if not episodes:
        raise ValueError("No Panda training episodes were supplied")
    catalog = tuple(episodes.values())
    return catalog, {"training_episodes": len(catalog), "physical_start_episodes": sum(e.physical_start is not None
                                                                                     for e in catalog),
                     "robot_episode_probability": probability, "input_manifest_sha256": input_hashes,
                     "physical_start_sha256": reference_hashes}


def starts_for(masks, steps, last):
    stops = np.flatnonzero((masks[1:last + 1] != masks[:last]).any(axis=1)) + 1
    boundaries = np.r_[0, stops, last + 1]
    return np.concatenate([np.arange(a, max(a, b - steps)) for a, b in zip(boundaries[:-1], boundaries[1:])])


def make_robot_sequence(episode, steps, generator, device, prefer_physics):
    from nedo.train.dataset import Sequence

    cloth = archive(episode.cloth)
    masks = cloth["masks"].astype(bool, copy=False)
    if len(masks) <= steps:
        return None
    if prefer_physics and episode.physical_start is not None:
        poses = archive(episode.physical_start)["positions"]
        eligible = starts_for(masks, steps, len(poses) - 1)
        if len(eligible):
            start = int(eligible[int(torch.randint(len(eligible), (), generator=generator))])
            initial = poses[start]
        else:
            return None
    elif np.array_equal(masks[:steps + 1], np.broadcast_to(masks[0], masks[:steps + 1].shape)):
        start, initial = 0, cloth["rest"]
    else:
        return None
    mask = masks[start].copy()
    controls = slice(start, start + steps + 1)
    targets = cloth["targets"][controls, mask] if mask.any() else None
    if targets is not None and float(np.abs(initial[mask] - targets[0]).max(initial=0.)) > .0002:
        return None
    robot = archive(episode.collider)
    if not np.array_equal(cloth["time_s"], robot["time_s"]):
        raise ValueError(f"Panda motion timeline does not match the cloth controls for {episode.name}")
    np.testing.assert_allclose(np.diff(cloth["time_s"][controls]), 1 / 300, rtol=0, atol=1e-8)
    pin_key = sha256(mask.tobytes()).hexdigest()[:12]
    def load(array, dtype):
        return torch.as_tensor(np.ascontiguousarray(array), device=device, dtype=dtype)

    return Sequence(load(cloth["rest"], torch.float32), load(cloth["faces"], torch.long),
                    load(initial, torch.float32), load(robot["body_positions"][controls], torch.float32),
                    load(robot["body_faces"], torch.long), load(mask, torch.bool),
                    None if targets is None else load(targets, torch.float32), 1 / 300,
                    f"panda/{episode.name}/{pin_key}")


def install_robot_sampler(catalog, probability):
    from nedo.train import pool

    parents = pool.GarmentDataset
    physics = tuple(e for e in catalog if e.physical_start is not None)

    class MixedGarmentDataset(parents):
        def __len__(self):
            return super().__len__() + len(catalog)

        def sample(self, generator, *, steps, factor):
            if float(torch.rand((), generator=generator)) >= probability:
                return super().sample(generator, steps=steps, factor=factor)
            want_physics = bool(physics) and float(torch.rand((), generator=generator)) < .5
            sources = physics if want_physics else catalog
            for entries, use_physics in ((sources, want_physics), (catalog, False)):
                for index in torch.randperm(len(entries), generator=generator)[:16].tolist():
                    sample = make_robot_sequence(entries[index], steps, generator, self.device, use_physics)
                    if sample is not None:
                        return sample
            return super().sample(generator, steps=steps, factor=factor)

    pool.GarmentDataset = MixedGarmentDataset
