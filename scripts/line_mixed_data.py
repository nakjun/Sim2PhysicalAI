"""Mandatory original NeDO assets plus audited local manipulation episodes."""

from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'outputs/nedo-upstream-training'
DATA_ROOT = Path.home() / '.local/share/line-v014b/datasets'
LOCAL = ROOT / 'outputs/line-v017/data'
OUTPUT = ROOT / 'outputs/line-v017b'


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def data_config():
    data = yaml.safe_load((UPSTREAM / 'train.yaml').read_text())['data']
    return SimpleNamespace(**(data | {
        'hood_root': str(DATA_ROOT / 'hood_data'), 'ccraft_root': str(DATA_ROOT / 'ccraft_data'),
        'smpl_root': str(DATA_ROOT / 'SMPL_python_v.1.1.0'),
        'motion_root': str(DATA_ROOT / 'vto-dataset/motions_dress_shape01_30hz')}))


def public_dataset_type():
    # Reuse the pinned upstream data/SMPL implementation with the existing solver.
    # Do not import the upstream trainer or replace the inference checkout.
    import run_nedo_fold
    import nedo
    if 'nedo.train' not in sys.modules:
        package = ModuleType('nedo.train')
        package.__path__ = [str(UPSTREAM / 'nedo/train')]
        sys.modules['nedo.train'] = package
    return importlib.import_module('nedo.train.dataset').GarmentDataset


def prepare_manifest(*, verify_remote=True, output=None, local_root=None, version="v0.17B"):
    output, local_root = output or OUTPUT, local_root or LOCAL
    from train_line_v014b import NEDO_COMMIT, VTO_COMMIT, VTO_REPO, fetch
    from line_v017_common import atomic
    import subprocess
    revision = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != NEDO_COMMIT:
        raise ValueError('Original NeDO training revision changed')
    config = data_config()
    dataset = public_dataset_type()(config, device='cpu')
    garments = []
    for name, asset in dataset.garments.items():
        root = config.ccraft_root if name.startswith('ccraft/') else config.hood_root
        source = Path(root) / 'nedo_garments' / (name.removeprefix('ccraft/') + '.pt')
        garments.append({'name': name, 'path': str(source), 'sha256': digest(source),
                         'vertices': len(asset['rest_pos']), 'faces': len(asset['faces']),
                         'gender': asset['gender'], 'original_resolution': True})
    motions = [{'name': path.stem, 'path': str(path), 'sha256': digest(path),
                'frames_30hz': len(motion[0])} for path, motion in zip(dataset.paths, dataset.motions)]
    inventory = output / 'data/vto-source-tree.json'
    if verify_remote:
        tree = json.loads(fetch(f'https://api.github.com/repos/{VTO_REPO}/git/trees/{VTO_COMMIT}?recursive=1'))
        if tree.get('truncated'):
            raise ValueError('Incomplete VTO inventory')
        paths = sorted(r['path'] for r in tree['tree'] if r['path'].startswith('dress/simulations/dress_shape01_')
                       and r['path'].endswith('.pkl'))
        atomic(inventory, {'commit': VTO_COMMIT, 'paths': paths})
    else:
        cached = json.loads(inventory.read_text())
        if cached['commit'] != VTO_COMMIT:
            raise ValueError('Cached VTO revision differs from pinned commit')
        paths = cached['paths']
    expected = {Path(path).stem for path in paths}
    if {row['name'] for row in motions} != expected:
        raise ValueError('The public motion cache does not match the pinned VTO source inventory')
    from nedo.train.smpl import resolve_smpl_file
    bodies = [{'gender': gender, 'sha256': digest(resolve_smpl_file(Path(config.smpl_root), gender))}
              for gender in sorted({row['gender'] for row in garments})]
    local = json.loads((local_root / 'manifest.json').read_text())
    if not local['complete'] or local['protocol_version'] != 2:
        raise ValueError('Audited local manipulation data is incomplete')
    rows = local['episodes']
    robot = [r for r in rows if r['kind'] == 'robot_source']
    synthetic = [r for r in rows if r['kind'] == 'synthetic']
    if len(garments) != 15 or len(robot) != 9 or len(synthetic) != 18:
        raise ValueError('Required original and local source families are missing')
    # Assert evaluation sequence disjointness, including the held-out confirmation cases.
    from line_v017_common import PRIOR, DATA
    refs = json.loads((PRIOR / 'references/manifest.json').read_text())['config']
    held = set(refs['selection']) | set(refs['confirmation'])
    if held & {r['name'] for r in robot}:
        raise ValueError('Held-out robot sequence leaked into training')
    for row in rows:
        path = DATA / row['source']['episode'] if row['kind'] == 'robot_source' else local_root / f"{row['name']}.npz"
        if digest(path) != row['source_sha256']:
            raise ValueError(f"Local source changed: {row['name']}")
    manifest = {'version': version, 'complete': True, 'nedo_revision': revision,
        'vto_revision': VTO_COMMIT, 'garments': garments, 'motions': motions, 'smpl': bodies,
        'published_motion_count': 56, 'available_motion_count': len(motions),
        'motion_count_note': 'README reports 56; the pinned official prepare_data.py glob resolves to '
                             f'{len(motions)} public files. All are present, without duplication.',
        'dataset': {'body_shape_range': config.body_shape_range, 'dt': 1/300,
                    'resampling': 'Original NeDO quaternion SLERP, factor 10', 'teacher_targets': False},
        'local_manifest': str(local_root / 'manifest.json'), 'local_sha256': digest(local_root / 'manifest.json'),
        'episodes': rows, 'held_out_robot_sequences': sorted(held),
        'counts': {'public_garments': len(garments), 'public_motions': len(motions),
                   'robot_sources': len(robot), 'procedural_sources': len(synthetic)}}
    atomic(output / 'data/manifest.json', manifest)
    return manifest


class PublicEpisodes:
    """Sample original full-resolution garment/body windows, never cloth GT labels."""

    def __init__(self, model):
        self.model = model
        self.dataset = public_dataset_type()(data_config(), device='cpu')
        self.names = list(self.dataset.names)
        self.material_ranges = yaml.safe_load((UPSTREAM / 'train.yaml').read_text())['train']['material_ranges']

    def sample(self, index, horizon, rng):
        from nedo_compact import FiveUpdateCloth
        from train_line_v014c import TrainingEpisode
        motion_index = index % len(self.dataset.paths)
        name = self.names[(index + index // len(self.dataset.paths)) % len(self.names)]
        seed = int(rng.integers(2**31))
        generator = torch.Generator().manual_seed(seed)
        self.dataset.names = [name]
        # The official sampler draws from garments rather than names.
        original = self.dataset.garments
        self.dataset.garments = {name: original[name]}
        self.dataset.queue = [motion_index]
        try:
            seq = self.dataset.sample(generator, steps=horizon, factor=10)
        finally:
            self.dataset.garments = original
            self.dataset.names = self.names
        rest = seq.rest.cpu().numpy()
        faces = seq.faces.cpu().numpy()
        initial = seq.initial_positions.cpu().numpy()
        frames = seq.num_steps + 1
        targets = np.repeat(initial[None], frames, axis=0)
        mask = seq.pin_mask.cpu().numpy()
        if seq.pin_frames is not None:
            targets[:, mask] = seq.pin_frames.cpu().numpy()
        masks = np.broadcast_to(mask, (frames, len(mask))).copy()
        material = {key: float(np.exp(rng.uniform(np.log(lo), np.log(hi))) if key == 'edge_ke'
                               else rng.uniform(lo, hi)) for key, (lo, hi) in self.material_ranges.items()}
        sim = FiveUpdateCloth(rest, faces, targets, masks, self.model,
            body_motion=(seq.body_frames.cpu().numpy(), seq.body_faces.cpu().numpy()),
            body_surface_contacts=False, material_overrides=material,
            physics_overrides={'dt': seq.dt, 'damping_rate': 0., 'cloth_contact_radius': .002})
        pos = seq.initial_positions.cuda()
        history = self.model.initial_history(pos[None])
        episode = TrainingEpisode(sim, {'rest': rest, 'faces': faces, 'targets': targets, 'masks': masks},
                                  {0: (pos, torch.zeros_like(pos), history)}, np.array([]), np.array([0]))
        return episode, {'garment': name, 'motion': self.dataset.paths[motion_index].stem,
                         'sample_seed': seed, 'vertices': len(rest), 'material': material, 'horizon': seq.num_steps}


if __name__ == '__main__':
    result = prepare_manifest()
    print(json.dumps(result['counts'] | {'motion_note': result['motion_count_note']}), flush=True)
