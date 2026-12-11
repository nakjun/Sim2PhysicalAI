"""Check nonzero contact learning, pure five-call parity and synthetic start safety."""
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from build_line_v017_data import synthetic, load_synthetic, pose_safe
from line_v017_common import OUTPUT, PRIOR, atomic, status
from nedo_compact import load_optimizer
from nedo.state import State
from train_line_v014c import configure_step, differentiable_window


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    folder=OUTPUT/'checks';folder.mkdir(parents=True,exist_ok=True)
    model=load_optimizer(PRIOR/'initial.pt');model.robot_contact_response='candidate-midpoint'
    report={'passed':False,'parameters':sum(p.numel() for p in model.parameters()),'cases':{}}
    for joint in (False,True):
        name='joint' if joint else 'self'
        cloth=synthetic(9,.0011,joint,0)
        assert pose_safe(cloth['initial_positions'],cloth['faces'])
        path=folder/f'{name}.npz';np.savez_compressed(path,**cloth)
        episode=load_synthetic(path,model)
        counts=[];contacts=[];objectives=[];terms=[]
        hook=model.register_forward_hook(lambda *_:counts.append(torch.is_grad_enabled()))
        loss,_,final=differentiable_window(episode,model,0,8,True,diagnostics=terms,
            mask_inactive_contacts=True,isolate_contact_queries=True,self_proposal_weight=.03,robot_proposal_weight=.02 if joint else 0,
            contact_metrics=contacts,self_contact_objectives=objectives)
        hook.remove()
        assert sum(counts)==40
        direct=torch.stack(objectives).mean()
        if not direct.requires_grad or not float(direct.detach())>0:raise RuntimeError(f'No active self gradient: {name}')
        grads=torch.autograd.grad(direct,list(model.parameters()),retain_graph=True,allow_unused=True)
        norm=float(torch.stack([g.square().sum() for g in grads if g is not None]).sum().sqrt())
        assert norm>0 and np.isfinite(norm)
        loss.backward()
        assert all(p.grad is None or bool(p.grad.isfinite().all()) for p in model.parameters())
        model.zero_grad(set_to_none=True)
        solver=episode.sim.solver
        pos,vel,h=episode.state[0]
        state=State(pos.clone(),vel.clone(),history=h.clone())
        calls=[];hook=model.register_forward_hook(lambda *_:calls.append(1))
        with torch.no_grad():
            for control in episode.sim.controls[:8]:
                _,command=configure_step(solver,control);solver.prepare(state,command)
                for _ in range(5):solver.accept(state,solver.iterate(state,command,compute_energy=False))
                solver.finish(state)
        hook.remove()
        error=float((final.detach()-state.positions).abs().max())
        assert len(calls)==40 and error<=1e-6, (name,len(calls),error)
        parts=torch.stack(terms).detach()
        report['cases'][name]={'training_calls':sum(counts),'inference_calls':len(calls),'steps':8,
            'self_objective':float(direct.detach()),'self_parameter_gradient_norm':norm,
            'max_difference_mm':error*1000,'physical_peak':float(parts[:,0].max()),
            'robot_loss':float(parts[:,1].mean()),'self_loss':float(parts[:,2].mean()),
            'active_self_queries':sum(x['active']>0 for x in contacts),'initial_ipc_clear':True}
        if joint and not report['cases'][name]['robot_loss']>0:raise RuntimeError('No joint body learning signal')
        print(name,report['cases'][name],flush=True)
    report['passed']=True;atomic(OUTPUT/'preflight.json',report)
    status(phase='preparing',message='자기/외부 접촉 gradient·40회 호출·학습/추론 일치 검사 통과')


if __name__=='__main__':
    try:main()
    except Exception as error:
        status(phase='error',error=str(error));raise
