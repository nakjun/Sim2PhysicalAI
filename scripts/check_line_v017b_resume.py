"""Replay the second mixed-data update from its complete recovery checkpoint."""
import json
from shutil import copy2, copytree
import subprocess
import sys
import torch
from line_mixed_data import OUTPUT, ROOT
from line_v017_common import atomic
from check_line_v017_resume import equal


def main():
    expected=torch.load(OUTPUT/'resume.pt',map_location='cpu',weights_only=True)
    previous=torch.load(OUTPUT/'resume-previous.pt',map_location='cpu',weights_only=True)
    if (previous['step'],expected['step'])!=(1,2):
        raise ValueError('Run recovery verification after exactly two diagnostic updates')
    folder=OUTPUT/'recovery-check';folder.mkdir(exist_ok=True)
    for name in ('config.json','preflight.json','initial.pt'):
        copy2(OUTPUT/name,folder/name)
    copy2(OUTPUT/'resume-previous.pt',folder/'resume.pt')
    copytree(OUTPUT/'data',folder/'data',dirs_exist_ok=True)
    subprocess.run([sys.executable,'-u',str(ROOT/'scripts/train_line_v017b.py'),
                    '--output',str(folder),'--stop-after','2'],cwd=ROOT,check=True)
    actual=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
    fields=('network','optimizer','rng','torch_rng','cuda_rng','stage_sums','counts')
    report={key+'_equal':equal(expected[key],actual[key]) for key in fields}
    report['passed']=all(report.values())
    report['source_step']=1;report['resumed_step']=actual['step']
    atomic(OUTPUT/'resume-check.json',report)
    print(json.dumps(report),flush=True)
    if not report['passed']:raise AssertionError('Mixed data recovery mismatch')


if __name__=='__main__':main()
