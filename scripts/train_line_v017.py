"""Three-stage teacher-free LiNE training; exactly five learned updates per step."""

import argparse
from collections import OrderedDict
import gc
from hashlib import sha256
import json
from math import isfinite
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from shutil import copy2
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import torch
import warp

from build_line_v017_data import load_synthetic
from line_v017_common import DATA, OUTPUT, PRIOR, STAGES, STAGE_GATE, atomic, status, training_config
from nedo_compact import load_optimizer
from nedo.state import History
from train_line_refinement import evaluate, gate
from train_line_v014c import TrainingEpisode, differentiable_window, load_episode, save_pt
from train_line_v014c_stability import PHYSICAL_LIMIT, RAW_LOSS_LIMIT

KINDS=('general','self','robot')
LOSSES={'position_weight':.02,'contact_weights':(.20,.12),'self_proposal_weight':.03,
        'robot_proposal_weight':.02,'mask_inactive_contacts':True,'isolate_contact_queries':True}


class EpisodeCache:
    def __init__(self,model,data_folder=None):
        self.model=model;self.items=OrderedDict();self.data_folder=data_folder or OUTPUT/'data'

    def get(self,row):
        key=row['name']
        if key in self.items:
            self.items.move_to_end(key);return self.items[key]
        # Keep at most two topology/contact allocations on the 8 GiB GPU.
        if len(self.items)>=2:
            self.items.popitem(last=False);gc.collect()
        if row['kind']=='synthetic':
            episode=load_synthetic(self.data_folder/f'{key}.npz',self.model)
            result=episode,None,None
        else:
            sim,cloth,_=load_episode(DATA,row['source'],self.model)
            saved=torch.load(self.data_folder/f'{key}.pt',map_location='cpu',weights_only=True)
            states={k:(p.cuda(),v.cuda(),History(*(t.cuda() for t in h))) for k,(p,v,h) in saved['state'].items()}
            episode=TrainingEpisode(sim,cloth,states,np.asarray(saved['events']),np.asarray(saved['contacts']))
            with np.load(PRIOR/'references'/f'{key}.npz') as f:
                targets=torch.as_tensor(f['positions'],device='cuda');valid=f['valid'].copy()
            result=episode,targets,valid
        self.items[key]=result
        return result


def checkpoint(base,model,optimizer,rng,step,stage,stage_step,sums,counts):
    return base|{'network':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':rng.bit_generator.state,
        'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'step':step,
        'stage':stage,'stage_step':stage_step,'stage_sums':sums,'counts':counts,'training_steps':step}


def validation(checkpoint_path,step):
    refs=json.loads((PRIOR/'references/manifest.json').read_text())['config']
    rows=[r for r in json.loads((DATA/'dataset.json').read_text())['episodes'] if r['name'] in refs['selection']]
    args=SimpleNamespace(output=OUTPUT,updates=step)
    version=json.loads((OUTPUT/'config.json').read_text()).get('version')
    tag='v018' if version=='v0.18' else 'v017'
    cases=evaluate(args,f'{tag}-{step:06d}',checkpoint_path,rows,repeats=2,
        progress=lambda name:status(phase='validation',message=f'고정 장면 IPC·유효 RMSE 검증 · {name}'))
    baseline=json.loads((PRIOR/'validation/baseline/summary.json').read_text())['cases']
    result={'step':step,'checkpoint_sha256':sha256(checkpoint_path.read_bytes()).hexdigest(),
            'cases':cases,'regressions':gate(cases,baseline),'adopted':False}
    atomic(OUTPUT/'validation-latest.json',result)
    atomic(OUTPUT/'validation'/f'decision-{step:06d}.json',result)
    if not result['regressions']:
        old=json.loads((OUTPUT/'best.json').read_text()) if (OUTPUT/'best.json').is_file() else None
        score=[sum(c['self_paths'] for c in cases.values()),sum(c['robot_paths'] for c in cases.values()),
               sum(c['audited_rmse_mm'] for c in cases.values())]
        if old is None or score<old['score']:
            copy2(checkpoint_path,OUTPUT/'best.tmp');(OUTPUT/'best.tmp').replace(OUTPUT/'best.pt')
            atomic(OUTPUT/'best.json',result|{'score':score,'note':'Selection eligible, not final adoption'})
    return result


def stage_decision(sid,step,result,counts):
    baseline=json.loads((PRIOR/'validation/baseline/summary.json').read_text())['cases']
    reasons=[]
    for name,case in result['cases'].items():
        if case['grasp_peak_mm']>.1:reasons.append(name+': grasp error')
        old=baseline[name]['audited_rmse_mm'];new=case['audited_rmse_mm']
        if new is None or new>old*1.1:reasons.append(name+': RMSE regression >10%')
        if sid>=2 and case['self_paths']>baseline[name]['self_paths']:reasons.append(name+': self path regression')
    if sid>=2 and not counts['self_active'].get(str(sid),0):reasons.append('No active self-contact training')
    decision={'stage':sid,'step':step,'passed':not reasons,'reasons':reasons,
              'continue_training':True,'policy':'diagnostic_only',
              'note':'Quality diagnostics do not stop the curriculum; final adoption is separate'}
    atomic(OUTPUT/f'stage-{sid}-gate.json',decision)
    return decision


def main():
    global OUTPUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--stop-after',type=int,help='Explicit diagnostic limit; normal training has 4,000 updates')
    args=parser.parse_args()
    OUTPUT=args.output
    import line_v017_common
    line_v017_common.OUTPUT=OUTPUT
    # A process lock prevents two jobs from appending to the same optimizer run.
    import fcntl
    run_lock=(OUTPUT/'training.lock').open('a')
    fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run_lock.seek(0);run_lock.truncate();run_lock.write(str(os.getpid()));run_lock.flush()
    from datetime import datetime, timezone
    from threading import Event, Thread
    heartbeat_stop=Event()
    def heartbeat():
        while not heartbeat_stop.is_set():
            atomic(OUTPUT/'heartbeat.json',{'pid':os.getpid(),'updated':datetime.now(timezone.utc).isoformat()})
            heartbeat_stop.wait(15)
    Thread(target=heartbeat,daemon=True).start()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    torch.manual_seed(17017)
    from check_nedo_fold import ipc
    ipc.set_logger_level(ipc.LoggerLevel.error)
    preflight=json.loads((OUTPUT/'preflight.json').read_text())
    if not preflight['passed']:raise RuntimeError('Contact/parity preflight required')
    if not json.loads((OUTPUT/'window-checks.json').read_text())['passed']:
        raise RuntimeError('Stage window/gradient checks required')
    data=json.loads((OUTPUT/'data/manifest.json').read_text())
    if not data['complete'] or data.get('protocol_version')!=2:raise RuntimeError('Curriculum data is incomplete')
    rows=data['episodes']
    pools={kind:[row for row in rows if row[kind] and
                 (kind!='self' or row['kind']=='robot_source' or not row['joint'])] for kind in KINDS}
    real_robot=[r for r in pools['robot'] if r['kind']=='robot_source']
    joint=[r for r in pools['robot'] if r['joint']]
    if not all(pools.values()) or not real_robot or not joint:raise RuntimeError('Missing training category')
    config={'version':'v0.17','stages':STAGES,'parameters':29142,'calls_per_step':5,'teacher_distillation':False,
        'source_sha256':sha256((PRIOR/'initial.pt').read_bytes()).hexdigest(),
        'data_sha256':sha256((OUTPUT/'data/manifest.json').read_bytes()).hexdigest(),
        'training':len(rows),'validation':6,'seed':17017,'accumulate':4,'learning_rates':[3e-7,1e-6,3e-7],
        'weight_decay':1e-6,'gradient_clip':.5,'losses':LOSSES,'validation_interval':250,
        'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),'warp':warp.__version__,
        'robot_response':'candidate-midpoint','shape_targets':'Audited independent VBD frames only',
        'stage_gate':STAGE_GATE,
        'joint_robot_fraction':.5,'data_note':'9 existing robot sources + 18 procedural initial-contact episodes'}
    config=training_config(OUTPUT/'config.json',config)
    status(stage_gate_policy='diagnostic_only',error=None,
           message='중간 성능 회귀는 기록하며 총 4,000업데이트 진행 · 수치·데이터 유효성 검사 유지')
    references=OUTPUT/'references';references.mkdir(exist_ok=True)
    reference_meta=json.loads((PRIOR/'references/manifest.json').read_text())
    for name in reference_meta['config']['selection']:
        destination=references/f'{name}.npz'
        if not destination.is_file():copy2(PRIOR/'references'/destination.name,destination)
    atomic(references/'manifest.json',reference_meta)
    (OUTPUT/'validation/baseline').mkdir(parents=True,exist_ok=True)
    copy2(PRIOR/'validation/baseline/summary.json',OUTPUT/'validation/baseline/summary.json')
    base=torch.load(PRIOR/'initial.pt',map_location='cpu',weights_only=True)|{
        'version':'v0.17','robot_contact_response':'candidate-midpoint','curriculum':True}
    initial=OUTPUT/'initial.pt';resume=OUTPUT/'resume.pt'
    if not initial.is_file():save_pt(initial,base)
    model=load_optimizer(resume if resume.is_file() else initial)
    assert sum(p.numel() for p in model.parameters())==29142
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-7,weight_decay=1e-6)
    rng=np.random.default_rng(17017)
    step=0;sums={str(s['id']):0. for s in STAGES}
    counts={'windows':0,'physics_steps':0,'stages':{},'self_active':{},'robot_active':{},'kinds':{},'episodes':{}}
    if resume.is_file():
        saved=torch.load(resume,map_location='cpu',weights_only=True)
        optimizer.load_state_dict(saved['optimizer']);rng.bit_generator.state=saved['rng']
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
        step=saved['step'];sums=saved['stage_sums'];counts=saved['counts']
    log=OUTPUT/'train.jsonl'
    if log.is_file():
        valid=[]
        for text in log.read_text().splitlines():
            try:
                item=json.loads(text)
                if item['step']<=step:valid.append(text)
            except ValueError:pass
        pending=log.with_suffix('.tmp');pending.write_text(''.join(x+'\n' for x in valid));pending.replace(log)
    cache=EpisodeCache(model)
    for stage in STAGES:
        sid=stage['id'];key=str(sid);horizon=stage['horizon']
        start=counts['stages'].get(key,0)
        if start>=stage['updates']:
            gate_path=OUTPUT/f'stage-{sid}-gate.json'
            if not gate_path.is_file():
                end_step=sum(s['updates'] for s in STAGES if s['id']<=sid)
                path=OUTPUT/f'step-{end_step:06d}.pt'
                if not path.is_file():save_pt(path,base|{'network':model.state_dict(),'training_steps':end_step,'stage':sid})
                result=validation(path,end_step)
                stage_decision(sid,end_step,result,counts)
            decision=json.loads(gate_path.read_text())
            if not decision['passed']:
                status(message=f'Stage {sid}의 기존 성능 악화 기록을 보존하고 다음 단계로 진행')
            continue
        if sid>1:
            gate_path=OUTPUT/f'stage-{sid-1}-gate.json'
            if not gate_path.is_file():
                raise RuntimeError(f'Stage {sid-1} validation record is missing')
        for group in optimizer.param_groups:group['lr']=config['learning_rates'][sid-1]
        for local in range(start+1,stage['updates']+1):
            begin=perf_counter();step+=1;optimizer.zero_grad(set_to_none=True)
            status(phase='training',error=None,stage=sid,step=step-1,stage_step=local-1,
                   message=f"{stage['name']} · {horizon}스텝 전개 · 5회 호출 고정")
            accepted=[];rejected=[]
            for slot in range(4):
                kind=str(rng.choice(KINDS,p=stage['mix']))
                candidates=(joint if rng.random()<.5 else real_robot) if kind=='robot' else pools[kind]
                for attempt in range(8):
                    row=candidates[int(rng.integers(len(candidates)))];name=row['name']
                    episode,targets,target_valid=cache.get(row)
                    frame=int(rng.choice(row[kind]))
                    terms=[];metrics=[];calls=[]
                    hook=model.register_forward_hook(lambda *_:calls.append(torch.is_grad_enabled()))
                    weights=dict(LOSSES)
                    # Warm in new terms while retaining all preceding objectives.
                    weights['self_proposal_weight']*=min(1.,local/50) if sid==2 else 1.
                    weights['robot_proposal_weight']*=min(1.,local/100) if sid==3 else 0.
                    try:
                        loss,_,_=differentiable_window(episode,model,frame,horizon,True,
                            diagnostics=terms,contact_metrics=metrics,targets=targets,target_valid=target_valid,
                            **weights)
                    finally:hook.remove()
                    if sum(calls)!=5*horizon:raise RuntimeError(f'Five-call constraint violated: {sum(calls)}')
                    parts=torch.stack(terms).detach();value=float(loss.detach());peak=float(parts[:,0].max())
                    item={'episode':name,'start':frame,'kind':kind,'loss':value if isfinite(value) else None,
                          'physical_peak':peak if isfinite(peak) else None}
                    if not isfinite(value) or not isfinite(peak) or value>RAW_LOSS_LIMIT or peak>PHYSICAL_LIMIT:
                        rejected.append(item);continue
                    (loss/4).backward()
                    accepted.append(item|{'terms':parts.mean(0).tolist(),'self_active':any(m['active'] for m in metrics),
                        'self_candidates':max((m['candidates'] for m in metrics),default=0),
                        'robot_active':bool((parts[:,1]>1e-8).any()),
                        'shape_frames':int((target_valid[frame:frame+horizon]&target_valid[frame+1:frame+horizon+1]).sum()) if target_valid is not None else 0})
                    break
                else:
                    atomic(OUTPUT/f'rejected-{step:06d}.json',rejected)
                    raise RuntimeError(f'No stable {kind} window at update {step}; previous checkpoint preserved')
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),.5))
            if not isfinite(norm):raise RuntimeError('Nonfinite gradient; previous checkpoint preserved')
            optimizer.step()
            mean=float(np.mean([x['loss'] for x in accepted]));sums[key]+=mean
            counts['windows']+=4;counts['physics_steps']+=4*horizon;counts['stages'][key]=local
            counts['self_active'][key]=counts['self_active'].get(key,0)+sum(x['self_active'] for x in accepted)
            counts['robot_active'][key]=counts['robot_active'].get(key,0)+sum(x['robot_active'] for x in accepted)
            for x in accepted:
                counts['kinds'][x['kind']]=counts['kinds'].get(x['kind'],0)+1
                counts['episodes'][x['episode']]=counts['episodes'].get(x['episode'],0)+1
            state=checkpoint(base,model,optimizer,rng,step,sid,local,sums,counts)
            if resume.is_file():
                copy2(resume,OUTPUT/'resume-previous.tmp');(OUTPUT/'resume-previous.tmp').replace(OUTPUT/'resume-previous.pt')
            save_pt(resume,state)
            record={'step':step,'stage':sid,'stage_step':local,'variant':f'stage-{sid}',
                'loss':mean,'stage_loss_sum':sums[key],'cumulative_loss':sum(sums.values()),
                'gradient_norm':norm,'self_active_fraction':counts['self_active'][key]/(4*local),
                'robot_active_fraction':counts['robot_active'][key]/(4*local),'horizon':horizon,
                'windows':accepted,'rejected':len(rejected),'seconds':perf_counter()-begin,'calls_per_step':5}
            with log.open('a') as stream:stream.write(json.dumps(record)+'\n')
            status(phase='training',stage=sid,stage_step=local,step=step,checkpoint=step,
                   stage_completed=counts['stages'],windows=counts['windows'],physics_steps=counts['physics_steps'],
                   seen_episodes=len(counts['episodes']),sampler_counts=counts['kinds'],
                   message=f"Stage {sid} {local}/{stage['updates']} · 평균 loss {sums[key]/local:.6g} · 복구 저장 완료")
            print(json.dumps({k:v for k,v in record.items() if k!='windows'}),flush=True)
            if step%50==0 or local==stage['updates']:
                save_pt(OUTPUT/f'step-{step:06d}.pt',base|{'network':model.state_dict(),'training_steps':step,'stage':sid})
            if step%250==0 or local==stage['updates']:
                checkpoint_path=OUTPUT/f'step-{step:06d}.pt'
                result=validation(checkpoint_path,step)
                cache.items.clear();gc.collect()
                if local==stage['updates']:
                    decision=stage_decision(sid,step,result,counts)
                    if not decision['passed']:
                        status(message='중간 검증 회귀 기록 · 학습 계속 · '+ '; '.join(decision['reasons']))
            if args.stop_after and step>=args.stop_after:
                status(phase='preparing',message=f'진단 실행 {step}회 저장 · 동일 설정으로 재개 가능');return
    status(phase='complete',message='3단계 학습 완료 · 최종 보류·속도·반복 평가 전 미채택')


if __name__=='__main__':
    try:main()
    except Exception as error:
        status(phase='error',error=str(error),message='학습 오류 · 마지막 원자적 체크포인트 보존');raise
