"""Re-run update 2 from update 1 in an isolated directory and compare full state."""
import json
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import sys
import torch
from line_v017_common import OUTPUT, ROOT, atomic


def equal(first,second):
    if isinstance(first,torch.Tensor):return isinstance(second,torch.Tensor) and torch.equal(first,second)
    if isinstance(first,dict):return first.keys()==second.keys() and all(equal(first[k],second[k]) for k in first)
    if isinstance(first,(list,tuple)):return len(first)==len(second) and all(equal(a,b) for a,b in zip(first,second))
    return first==second


def main():
    expected=torch.load(OUTPUT/'resume.pt',map_location='cpu',weights_only=True)
    previous=torch.load(OUTPUT/'resume-previous.pt',map_location='cpu',weights_only=True)
    if (previous['step'],expected['step'])!=(1,2):raise ValueError('Run this check immediately after the first two updates')
    folder=OUTPUT/'recovery-check';folder.mkdir(exist_ok=True)
    for filename in ('config.json','preflight.json','window-checks.json','initial.pt'):
        copy2(OUTPUT/filename,folder/filename)
    copy2(OUTPUT/'resume-previous.pt',folder/'resume.pt')
    copytree(OUTPUT/'data',folder/'data',dirs_exist_ok=True)
    subprocess.run([sys.executable,'-u',str(ROOT/'scripts/train_line_v017.py'),
                    '--output',str(folder),'--stop-after','2'],cwd=ROOT,check=True)
    actual=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
    error=max(float((p-actual['network'][key]).abs().max()) for key,p in expected['network'].items())
    result={'source_step':1,'resumed_step':actual['step'],'maximum_parameter_difference':error,
            'optimizer_equal':equal(expected['optimizer'],actual['optimizer']),
            'rng_equal':equal(expected['rng'],actual['rng']),
            'torch_rng_equal':equal(expected['torch_rng'],actual['torch_rng']),
            'cuda_rng_equal':equal(expected['cuda_rng'],actual['cuda_rng']),
            'stage_loss_equal':equal(expected['stage_sums'],actual['stage_sums']),
            'counts_equal':equal(expected['counts'],actual['counts'])}
    result['passed']=error==0 and all(value for key,value in result.items() if key.endswith('_equal'))
    atomic(OUTPUT/'resume-check.json',result)
    if not result['passed']:raise RuntimeError(f'Recovery mismatch: {result}')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
