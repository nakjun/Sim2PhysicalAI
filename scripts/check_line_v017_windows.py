"""Exercise real curriculum windows at each stage's unroll length before launch."""
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from math import isfinite
from line_v017_common import OUTPUT, PRIOR, atomic, status
from nedo_compact import load_optimizer
from train_line_v017 import EpisodeCache, LOSSES
from train_line_v014c import differentiable_window


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    model=load_optimizer(PRIOR/'initial.pt');model.robot_contact_response='candidate-midpoint'
    cache=EpisodeCache(model)
    rows=json.loads((OUTPUT/'data/manifest.json').read_text())['episodes']
    checks=[('general',r,8) for r in rows if r['general']]
    checks += [('self',next(r for r in rows if r['name']==f'self-fold-{n}-0'),16) for n in (9,13,17)]
    checks += [('joint',next(r for r in rows if r['name']==name),32) for name in
               ('joint-fold-9-0','hang-release-train-02-04','hang-release-train-03-06')]
    results=[]
    for kind,row,horizon in checks:
        status(phase='preparing',error=None,message=f'{horizon}스텝 학습 창·gradient 확인 · {row["name"]}')
        example,targets,valid=cache.get(row)
        start=row[kind][0];terms=[];calls=[]
        hook=model.register_forward_hook(lambda *_:calls.append(torch.is_grad_enabled()))
        try:
            loss,_,_=differentiable_window(example,model,start,horizon,True,diagnostics=terms,
                targets=targets,target_valid=valid,**LOSSES)
        finally:hook.remove()
        loss.backward()
        parts=torch.stack(terms).detach()
        norm=float(torch.stack([p.grad.square().sum() for p in model.parameters() if p.grad is not None]).sum().sqrt())
        value=float(loss.detach());peak=float(parts[:,0].max())
        assert sum(calls)==5*horizon and isfinite(value) and isfinite(norm)
        results.append({'kind':kind,'name':row['name'],'start':start,'horizon':horizon,'calls':sum(calls),
            'loss':value,'physical_peak':peak,'gradient_norm':norm,'eligible':value<=50 and peak<=5,
            'self_loss':float(parts[:,2].mean()),'robot_loss':float(parts[:,1].mean())})
        model.zero_grad(set_to_none=True)
        print(results[-1],flush=True)
    passed=all(any(x['kind']==kind and x['eligible'] for x in results) for kind in ('general','self','joint'))
    atomic(OUTPUT/'window-checks.json',{'passed':passed,'cases':results})
    if not passed:raise RuntimeError('At least one stage has no eligible checked window')


if __name__=='__main__':
    try:main()
    except Exception as error:
        status(phase='error',error=str(error));raise
