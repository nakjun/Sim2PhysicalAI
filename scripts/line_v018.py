"""LiNE-C scratch profile. All local starts are independent of previous neural optimizers."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from line_v017_common import DATA, PRIOR, ROOT, atomic
from line_mixed_data import digest, prepare_manifest
from line_balanced_loss import LOSSES as BALANCED, PROFILE
from build_line_v017_data import synthetic, pose_safe
from nedo_compact import FiveUpdateCloth
from nedo.nn.network import LearnedOptimizer
from train_line_v014c import TrainingEpisode
from train_line_v017 import EpisodeCache

OUTPUT = ROOT / "outputs/line-v018"
LOCAL = OUTPUT / "local"
SEED = 18018
VERSION = "v0.18"
STAGES = [
    dict(id=1, name="일반 운동·자유 낙하", updates=10000, horizon=2, mix=[.7,.15,.15]),
    dict(id=2, name="자기접촉·신장", updates=20000, horizon=8, mix=[.3,.5,.2]),
    dict(id=3, name="로봇·외부 접촉", updates=20000, horizon=16, mix=[.2,.3,.5]),
]
LOSSES = BALANCED | dict(free_flight_weight=2.,
    balanced_objective=PROFILE | dict(physical_weight=1., stretch_weight=1.))


def rate(step):
    if step <= 500:
        return 1e-5 + 9e-5*(step-1)/499
    return 1e-6 + .5*9.9e-5*(1+math.cos(math.pi*(step-500)/49500))


def scratch():
    config = dict(width=48, depth=1, initial_scale=1e-4)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = LearnedOptimizer(**config)
    assert sum(p.numel() for p in model.parameters()) == 29142
    return dict(version=VERSION, config=config, network=model.state_dict(), initialization="adaptive",
                deterministic_energy=True, physical_iterations=5, dat=False, inertial_blend=1.,
                minimum_step_m=0., robot_contact_response="candidate-midpoint", training_steps=0,
                curriculum=True, mixed_original_data=True, from_scratch=True, seed=SEED)


def manifest():
    LOCAL.mkdir(exist_ok=True, parents=True)
    refs = json.loads((PRIOR/"references/manifest.json").read_text())["config"]
    assert refs["solver"] == "Newton VBD" and digest(DATA/"dataset.json") == refs["dataset_sha256"]
    dataset = {r["name"]:r for r in json.loads((DATA/"dataset.json").read_text())["episodes"]}
    rows = []
    for name in refs["training"]:
        source = dataset[name]
        assert source["split"] == "train" and digest(DATA/source["colliders"]) == source["colliders_sha256"]
        path = PRIOR/"references"/f"{name}.npz"
        with np.load(path) as ref, np.load(DATA/source["episode"]) as cloth:
            valid = ref["valid"]
            assert len(valid) == len(cloth["masks"]) and np.isfinite(ref["positions"][valid]).all()
            assert np.allclose(np.diff(cloth["time_s"]), 1/300, atol=1e-6)
            starts = [i for i in range(0,len(valid)-16,2)
                      if valid[max(0,i-2):i+2].all()]
            if not starts or starts[0] != 0:
                raise ValueError(f"No valid start for {name}")
        rows.append(dict(name=name, source=source, kind="robot_source", general=starts, robot=starts,
                         self=[], joint=[], source_sha256=digest(DATA/source["episode"]),
                         reference_sha256=digest(path), valid_frames=int(valid.sum())))
    for size in (9,13,17):
        for variant,gap in enumerate((.0011,.0013,.00145)):
            for joint in (False,True):
                name = f"{'joint' if joint else 'self'}-fold-{size}-{variant}"
                sample = synthetic(size, gap, joint, variant)
                pts, faces = sample["initial_positions"], sample["faces"]
                if joint:
                    faces = np.concatenate([faces, sample["body_faces"]+len(pts)])
                    pts = np.concatenate([pts, sample["body_positions"][0]])
                if not pose_safe(pts,faces):
                    raise ValueError(f"Intersecting generated start: {name}")
                sample["time_s"] = np.arange(97)/300
                path = LOCAL/f"{name}.npz"
                np.savez_compressed(path, **sample)
                rows.append(dict(name=name,kind="synthetic",general=[],self=[0],robot=[0] if joint else [],
                                 joint=[0] if joint else [],initial_ipc_clear=True,source_sha256=digest(path)))
    atomic(LOCAL/"manifest.json",dict(version=VERSION,protocol_version=2,complete=True,episodes=rows))
    return prepare_manifest(output=OUTPUT, local_root=LOCAL, version=VERSION,
                            verify_remote=not (OUTPUT/"data/vto-source-tree.json").exists())


class ReferenceStarts:
    def __init__(self, model, positions, valid, dt):
        self.model, self.pos, self.valid, self.dt = model, positions, valid, dt

    def __getitem__(self, i):
        if not self.valid[max(i-2,0):i+1].all():
            raise ValueError("Unsafe reference start")
        x = self.pos[i]
        v = (x-self.pos[i-1])/self.dt if i else torch.zeros_like(x)
        prior = (self.pos[i-1]-self.pos[i-2])/self.dt if i>1 else v
        return x, v, self.model.initial_history(x[None]), prior


class ScratchCache(EpisodeCache):
    def get(self, row):
        if row["kind"] == "synthetic" or row["name"] in self.items:
            return super().get(row)
        from train_line_v014c import load_episode
        if len(self.items) >= 2:
            self.items.popitem(last=False)
        sim, cloth, _ = load_episode(DATA, row["source"], self.model)
        with np.load(PRIOR/"references"/(row["name"]+".npz")) as f:
            pos = torch.as_tensor(f["positions"], device="cuda", dtype=torch.float32)
            valid = f["valid"]
        states = ReferenceStarts(self.model, pos, valid, sim.solver.model.config.dt)
        episode = TrainingEpisode(sim, cloth, states, np.array([]), np.array([]), direct_start=True)
        self.items[row["name"]] = (episode,pos,valid)
        return self.items[row["name"]]

    def release(self, row, frame, horizon):
        episode, _, _ = self.get(row)
        x,v,h,_ = episode.state[frame]
        targets = np.repeat(x.cpu().numpy()[None],horizon+1,axis=0)
        sim = FiveUpdateCloth(episode.cloth["rest"],episode.cloth["faces"],targets,
                              np.zeros(targets.shape[:2],bool),self.model)
        return TrainingEpisode(sim, {}, {0:(x,v,h)}, np.array([]), np.array([]))


def verify_assets(manifest):
    from line_mixed_data import data_config, public_dataset_type, UPSTREAM
    from train_line_v014b import VTO_COMMIT, NEDO_COMMIT
    import subprocess
    assert manifest["version"] == VERSION and manifest["vto_revision"] == VTO_COMMIT
    assert manifest["nedo_revision"] == NEDO_COMMIT == subprocess.check_output(
        ["git","-C",str(UPSTREAM),"rev-parse","HEAD"],text=True).strip()
    public_dataset_type()
    from nedo.train.smpl import resolve_smpl_file
    for body in manifest["smpl"]:
        assert digest(resolve_smpl_file(Path(data_config().smpl_root), body["gender"])) == body["sha256"]
    for row in manifest["episodes"]:
        if row["kind"] == "synthetic":
            assert digest(LOCAL/(row["name"]+".npz")) == row["source_sha256"]
        else:
            assert row["name"] not in manifest["held_out_robot_sequences"]
            assert digest(DATA/row["source"]["episode"]) == row["source_sha256"]
            assert digest(DATA/row["source"]["colliders"]) == row["source"]["colliders_sha256"]
            assert digest(PRIOR/"references"/(row["name"]+".npz")) == row["reference_sha256"]
