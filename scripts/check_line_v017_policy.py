"""Verify the narrow, auditable switch from performance gates to diagnostics."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from line_v017_common import LEGACY_STAGE_GATE, STAGE_GATE, atomic, training_config


def main():
    with TemporaryDirectory() as folder:
        root=Path(folder);path=root/'config.json'
        before={'data_sha256':'unchanged-data','learning_rates':[3e-7,1e-6,3e-7],
                'calls_per_step':5,'stage_gate':LEGACY_STAGE_GATE}
        desired=before|{'stage_gate':STAGE_GATE}
        atomic(path,before)
        decision={'stage':1,'step':500,'passed':False,'reasons':['RMSE regression >10%']}
        atomic(root/'stage-1-gate.json',decision)
        assert training_config(path,desired)==desired
        assert json.loads((root/'config-before-advisory.json').read_text())==before
        assert json.loads((root/'stage-1-gate.json').read_text())==decision
        history=json.loads((root/'protocol-changes.json').read_text())
        assert len(history)==1 and history[0]['effective_after_update']==500
        assert training_config(path,desired)==desired
        assert json.loads((root/'protocol-changes.json').read_text())==history
        for changed in (desired|{'learning_rates':[1e-4]*3},desired|{'calls_per_step':10},
                        desired|{'data_sha256':'different-data'}):
            try:training_config(path,changed)
            except ValueError:pass
            else:raise AssertionError('Unrelated protocol change accepted')
        assert json.loads(path.read_text())==desired
    print('Policy migration, audit preservation, idempotence and unrelated-change rejection passed.')


if __name__=='__main__':main()
