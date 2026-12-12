"""Audit v0.17C data, loss gradients, inference parity and full-size GPU memory."""
import json
from pathlib import Path
from shutil import copy2
import torch
import line_mixed_data as data
import check_line_v017b as suite
from line_balanced_loss import LOSSES, contact_objective, trajectory_objectives
from line_v017_common import atomic, PRIOR
from train_line_v017 import EpisodeCache
from train_line_v014c import differentiable_window
from nedo_compact import load_optimizer

OUTPUT = Path(__file__).resolve().parents[1]/'outputs/line-v017c'


def unit_checks():
    # A deeper penetration must increase loss, with a gradient pushing out.
    gaps=torch.tensor([-.003,-.001,.001,.004],requires_grad=True)
    value=contact_objective(gaps,.0015);value.backward()
    assert torch.isfinite(gaps.grad).all() and (gaps.grad[:3]<0).all() and gaps.grad[-1]==0
    assert contact_objective(torch.tensor([-.003]),.0015)>contact_objective(torch.tensor([-.001]),.0015)
    safe=torch.tensor([.004],requires_grad=True);contact_objective(safe,.0015).backward()
    assert safe.grad.item()==0
    x=torch.tensor([[.01,0.,0.],[4.,4.,4.]],requires_grad=True)
    target=torch.zeros_like(x);free=torch.tensor([True,False])
    pose,motion=trajectory_objectives(x,target,target,target,free)
    (pose+motion).backward()
    assert x.grad[0,0]>0 and x.grad[1].abs().sum()==0
    return {'contact_gradient_direction':True,'safe_zero_gradient':True,'pinned_shape_excluded':True}


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/'data').mkdir(exist_ok=True)
    copy2(data.OUTPUT/'data/vto-source-tree.json',OUTPUT/'data/vto-source-tree.json')
    data.OUTPUT=OUTPUT
    manifest=data.prepare_manifest(verify_remote=False)
    manifest['version']='v0.17C';atomic(OUTPUT/'data/manifest.json',manifest)
    unit=unit_checks()
    suite.OUTPUT=OUTPUT;suite.LOSSES=LOSSES
    suite.main()
    report=json.loads((OUTPUT/'preflight.json').read_text())
    report['passed']=False;atomic(OUTPUT/'preflight.json',report)
    # Audited local trajectory, alongside self-only/joint/public tests above.
    model=load_optimizer(PRIOR/'initial.pt');model.robot_contact_response='candidate-midpoint'
    cache=EpisodeCache(model,data.LOCAL)
    row=next(r for r in manifest['episodes'] if r['kind']=='robot_source' and r['general'])
    episode,targets,valid=cache.get(row);start=row['general'][0]
    objectives=[];calls=[]
    hook=model.register_forward_hook(lambda *_:calls.append(torch.is_grad_enabled()))
    loss,_,_=differentiable_window(episode,model,start,8,True,targets=targets,target_valid=valid,
        objective_metrics=objectives,activation_checkpointing=True,**LOSSES)
    hook.remove();loss.backward()
    assert sum(calls)==40 and any(m.get('shape_frames',0)>0 for m in objectives)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    report.update(passed=True,unit_checks=unit,shape_case={'episode':row['name'],'loss':float(loss.detach()),'objectives':objectives})
    atomic(OUTPUT/'preflight.json',report)
    print('Balanced shape/contact preflight passed',flush=True)


if __name__=='__main__': main()
