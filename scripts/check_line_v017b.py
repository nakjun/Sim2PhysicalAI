"""Validate original asset coverage, five-call parity and finite mixed-data gradients."""

import gc
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from line_mixed_data import OUTPUT, LOCAL, PublicEpisodes
from line_v017_common import PRIOR, atomic
from nedo_compact import load_optimizer
from nedo.state import State
from train_line_v014c import differentiable_window, configure_step
from train_line_v017 import EpisodeCache, LOSSES


def check(episode, model, horizon, *, parity=False, **weights):
    torch.cuda.reset_peak_memory_stats()
    calls=[];terms=[];metrics=[]
    hook=model.register_forward_hook(lambda *_:calls.append(torch.is_grad_enabled()))
    loss,_,final=differentiable_window(episode,model,0,horizon,True,diagnostics=terms,
        contact_metrics=metrics,activation_checkpointing=True,**(LOSSES|weights))
    hook.remove()
    if sum(calls)!=5*horizon:raise AssertionError('Five calls per forward physical step required')
    loss.backward()
    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf')))
    if not np.isfinite(float(loss.detach())) or not np.isfinite(norm) or norm<=0:
        raise AssertionError('Invalid mixed data gradient')
    report={'steps':horizon,'calls':sum(calls),'loss':float(loss.detach()),'gradient_norm':norm,
        'physical_peak':float(torch.stack(terms)[:,0].max()),
        'peak_allocated_mb':torch.cuda.max_memory_allocated()/1024**2,
        'self_active':any(m['active'] for m in metrics)}
    model.zero_grad(set_to_none=True)
    if parity:
        solver=episode.sim.solver
        pos,vel,history=episode.state[0]
        state=State(pos.clone(),vel.clone(),history=history.clone())
        inference_calls=[];hook=model.register_forward_hook(lambda *_:inference_calls.append(1))
        with torch.no_grad():
            for control in episode.sim.controls[:horizon]:
                _,command=configure_step(solver,control);solver.prepare(state,command)
                for _ in range(5):solver.accept(state,solver.iterate(state,command,compute_energy=False))
                solver.finish(state)
        hook.remove()
        error=float((final.detach()-state.positions).abs().max())
        report.update(max_difference_mm=error*1000,inference_calls=len(inference_calls))
        if error>1e-6 or len(inference_calls)!=5*horizon:raise AssertionError(report)
    return report


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    model=load_optimizer(PRIOR/'initial.pt');model.robot_contact_response='candidate-midpoint'
    public=PublicEpisodes(model);rng=np.random.default_rng(17017)
    manifest=json.loads((OUTPUT/'data/manifest.json').read_text())
    report={'passed':False,'cases':{},'original_resolution':True,'parameters':sum(p.numel() for p in model.parameters())}
    for index in range(15):
        episode,meta=public.sample(index,1,rng)
        row=check(episode,model,1,parity=index==0)
        report['cases'][meta['garment']]=row|meta
        atomic(OUTPUT/'preflight.json',report)
        print(meta['garment'],json.dumps(row),flush=True)
        del episode;gc.collect();torch.cuda.empty_cache()
    largest=max(range(15),key=lambda i:len(public.dataset.garments[public.names[i]]['rest_pos']))
    episode,meta=public.sample(largest,32,rng)
    report['cases']['largest-32']=check(episode,model,32,parity=True)|meta
    print('largest-32',json.dumps(report['cases']['largest-32']),flush=True)
    del episode;gc.collect();torch.cuda.empty_cache()
    cache=EpisodeCache(model,LOCAL)
    for joint in (False,True):
        row=next(r for r in manifest['episodes'] if r['kind']=='synthetic' and bool(r['joint'])==joint)
        episode,_,_=cache.get(row)
        report['cases'][row['name']]=check(episode,model,8,parity=True)
        print(row['name'],json.dumps(report['cases'][row['name']]),flush=True)
    report['passed']=True
    atomic(OUTPUT/'preflight.json',report)


if __name__=='__main__':main()
