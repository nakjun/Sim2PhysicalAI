"""Regression checks for missing references and interrupted validation recovery."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from line_validation_assets import prepare_validation_references, file_digest
import train_line_v017b as trainer


def main():
    with TemporaryDirectory() as root:
        root=Path(root);prior=root/'prior';run=root/'run'
        (prior/'references').mkdir(parents=True)
        manifest={'config':{'selection':['held'],'confirmation':['confirmation'],'training':['train']}}
        (prior/'references/manifest.json').write_text(json.dumps(manifest))
        for name in ('held','confirmation'):
            np.savez(prior/'references'/f'{name}.npz',positions=np.zeros((3,4,3)),valid=np.array([True,False,True]))
        prepared=prepare_validation_references(run,prior)
        assert prepared['passed'] and len(prepared['references'])==2
        assert all((run/'references'/f'{name}.npz').is_file() for name in ('held','confirmation'))
        # Existing matching copies are reusable; mismatched copies must never silently pass.
        assert prepare_validation_references(run,prior)==prepared
        (run/'references/confirmation.npz').write_bytes(b'corrupt')
        try:prepare_validation_references(run,prior)
        except ValueError as error:assert 'differs' in str(error)
        else:raise AssertionError('Corrupted reference was accepted')
        (run/'references/manifest.json').write_text(json.dumps(manifest))
        weights=run/'step-000250.pt';weights.write_bytes(b'checkpoint-signature-fixture')
        (run/'validation').mkdir()
        result={'checkpoint_sha256':file_digest(weights),'cases':{'held':{}},'step':250}
        def evaluate(*_):
            torch.rand(7)
            (run/'validation/decision-000250.json').write_text(json.dumps(result))
            return result
        with patch.object(trainer,'OUTPUT',run),patch.object(trainer.previous,'validation',side_effect=evaluate) as call, \
             patch.object(torch.cuda,'get_rng_state_all',return_value=[]),patch.object(torch.cuda,'set_rng_state_all'):
            before=torch.get_rng_state().clone()
            assert trainer.validate_checkpoint(250,1,{})==result
            assert torch.equal(before,torch.get_rng_state())
            assert call.call_count==1
            assert trainer.validate_checkpoint(250,1,{})==result
            assert call.call_count==1
            weights.write_bytes(b'changed-checkpoint')
            try:trainer.validate_checkpoint(250,1,{})
            except ValueError as error:assert 'does not match' in str(error)
            else:raise AssertionError('Mismatched cached evaluation was accepted')
    print(json.dumps({'passed':True,'missing_references_staged':True,'corruption_rejected':True,
                     'pending_validation_replayed':True,'completed_validation_reused':True,
                     'rng_preserved':True,'checkpoint_mismatch_rejected':True}),flush=True)


if __name__=='__main__':main()
