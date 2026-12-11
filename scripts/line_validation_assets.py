"""Stage and verify held-out physical references before training or validation."""

from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2

import numpy as np


def file_digest(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_validation_references(output, prior):
    output, prior = Path(output), Path(prior)
    manifest = json.loads((prior/'references/manifest.json').read_text())
    config = manifest['config']
    selection, confirmation = config['selection'], config['confirmation']
    names = selection + confirmation
    if len(set(names)) != len(names) or set(names) & set(config['training']):
        raise ValueError('Training, selection and confirmation sequences must be disjoint')
    folder = output/'references'
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for name in names:
        source = prior/'references'/f'{name}.npz'
        target = folder/source.name
        source_hash = file_digest(source)
        with np.load(source, allow_pickle=False) as values:
            positions, valid = values['positions'], values['valid']
            if positions.ndim != 3 or positions.shape[-1] != 3 or valid.shape != (len(positions),):
                raise ValueError(f'Malformed validation reference: {name}')
            if valid.dtype != np.bool_ or not valid.any() or not np.isfinite(positions[valid]).all():
                raise ValueError(f'No usable audited reference frames: {name}')
            frames, audited = len(valid), int(valid.sum())
        if target.is_file():
            if file_digest(target) != source_hash:
                raise ValueError(f'Existing validation reference differs from its source: {name}')
        else:
            temporary = target.with_suffix('.tmp')
            copy2(source, temporary)
            temporary.replace(target)
        if file_digest(target) != source_hash:
            raise ValueError(f'Validation reference copy failed verification: {name}')
        records.append({'name': name, 'split': 'selection' if name in selection else 'confirmation',
                        'sha256': source_hash, 'frames': frames, 'audited_frames': audited})
    return {'passed': True, 'references': records, 'manifest': manifest}
