"""Original NeDO motions + local robot/contact curriculum, five calls, no distillation."""

import argparse
import gc
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
from shutil import copy2
from threading import Event, Thread
from time import perf_counter
from datetime import datetime, timezone

import numpy as np
import torch

from line_mixed_data import OUTPUT, LOCAL, PublicEpisodes, digest
from line_v017_common import PRIOR, STAGES, atomic
import line_v017_common as common
import train_line_v017 as previous
from train_line_v014c import differentiable_window, save_pt
from nedo_compact import load_optimizer
from line_validation_assets import prepare_validation_references

VERSION = 'v0.17B'


def validate_checkpoint(step, stage, counts):
    """Resume missed validation without changing the next training RNG state."""
    checkpoint = OUTPUT/f'step-{step:06d}.pt'
    decision = OUTPUT/'validation'/f'decision-{step:06d}.json'
    if decision.is_file():
        result = json.loads(decision.read_text())
        expected = json.loads((OUTPUT/'references/manifest.json').read_text())['config']['selection']
        if result['checkpoint_sha256'] != digest(checkpoint) or set(result['cases']) != set(expected):
            raise ValueError('Saved validation does not match its checkpoint or held-out scenes')
    else:
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        try:
            result = previous.validation(checkpoint, step)
        finally:
            torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(cuda_rng)
    if step == sum(item['updates'] for item in STAGES if item['id'] <= stage):
        previous.stage_decision(stage, step, result, counts)
    return result


def main():
    global OUTPUT, VERSION, STAGES, LOCAL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--profile', choices=('v017b', 'v017c', 'v018'), default='v017b')
    args = parser.parse_args()
    OUTPUT = args.output
    scratch = args.profile == 'v018'
    balanced = args.profile in ('v017c', 'v018')
    seed = 17017
    loss_weights = dict(previous.LOSSES)
    learning_rates = [3e-7,1e-6,3e-7]
    if scratch:
        import line_v018 as profile
        if args.output == profile.OUTPUT or args.output == profile.OUTPUT.resolve():
            OUTPUT = profile.OUTPUT
        elif args.output == Path(common.ROOT/'outputs/line-v017b'):
            raise ValueError("Specify an independent output folder for v0.18")
        VERSION, STAGES, LOCAL, seed = profile.VERSION, profile.STAGES, profile.LOCAL, profile.SEED
        loss_weights = profile.LOSSES
        learning_rates = [profile.rate(i) for i in (1, 10001, 30001)]
    elif balanced:
        from line_balanced_loss import LOSSES, STAGES as BALANCED_STAGES
        VERSION = 'v0.17C'
        STAGES = BALANCED_STAGES
        loss_weights = dict(LOSSES)
        learning_rates = [3e-7,3e-7,1e-7]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    common.OUTPUT = previous.OUTPUT = OUTPUT
    status = common.status
    import fcntl
    lock = (OUTPUT / 'training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.seek(0); lock.truncate(); lock.write(str(os.getpid())); lock.flush()
    stop = Event()
    def heartbeat():
        while not stop.is_set():
            atomic(OUTPUT / 'heartbeat.json', {'pid': os.getpid(), 'updated': datetime.now(timezone.utc).isoformat()})
            stop.wait(15)
    Thread(target=heartbeat, daemon=True).start()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(seed)
    from check_nedo_fold import ipc
    ipc.set_logger_level(ipc.LoggerLevel.error)
    manifest = json.loads((OUTPUT / 'data/manifest.json').read_text())
    if not manifest['complete'] or manifest['counts'] != {
        'public_garments': 15, 'public_motions': 55, 'robot_sources': 9, 'procedural_sources': 18}:
        raise ValueError('Required mixed dataset inventory is incomplete')
    if digest(LOCAL / 'manifest.json') != manifest['local_sha256']:
        raise ValueError('Local manifest changed after the mixed data audit')
    for group in ('garments', 'motions'):
        for row in manifest[group]:
            if digest(row['path']) != row['sha256']:
                raise ValueError('Original asset changed: ' + row['name'])
    preflight = json.loads((OUTPUT / 'preflight.json').read_text())
    if not preflight['passed']:
        raise ValueError('Mixed loader/gradient/parity checks are required')
    if scratch:
        profile.verify_assets(manifest)
        if (preflight['initial_sha256'] != digest(OUTPUT/'initial.pt') or
                preflight['data_sha256'] != digest(OUTPUT/'data/manifest.json')):
            raise ValueError("Scratch initialization or dataset differs from the verified setup")
    rows = manifest['episodes']
    pools = {kind: [r for r in rows if r[kind] and (kind != 'self' or r['kind']=='robot_source' or not r['joint'])]
             for kind in previous.KINDS}
    robot = [r for r in pools['robot'] if r['kind']=='robot_source']
    joint = [r for r in pools['robot'] if r['joint']]
    config = {'version': VERSION, 'stages': STAGES, 'parameters': 29142, 'calls_per_step': 5,
        'teacher_distillation': False, 'source_sha256': None if scratch else digest(PRIOR/'initial.pt'),
        'data_sha256': digest(OUTPUT/'data/manifest.json'), 'seed': seed, 'accumulate': 4,
        'learning_rates': learning_rates, 'weight_decay': 1e-6, 'gradient_clip': .5,
        'losses': loss_weights, 'validation_interval': 250, 'training': len(rows), 'validation': 6,
        'original_fraction': .5, 'original_slots_per_update': 2, 'local_slots_per_update': 2,
        'data_counts': manifest['counts'], 'public_original_resolution': True,
        'public_dt': 1/300, 'public_body_shape_range': [-3.,3.], 'activation_checkpointing': True,
        'public_horizons': [1,2,4,8,16,32], 'public_horizon_unlock_updates': 500,
        'public_max_edge_ratio': 4., 'public_max_bad_edge_fraction': .05,
        'stage_gate': 'diagnostic_only', 'robot_response': 'candidate-midpoint',
        'shape_targets': 'Audited VBD frames on local robot sources only; no NeDO labels',
        'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__)}
    if balanced:
        config.update(loss_profile='v017c', supervised_local_slots=1,
            per_window_gradient_clip=1.,
            local_sampling='one audited-shape robot window + one stage-mixture window',
            position_supervision='at least 25% valid frame pairs; mean over valid pairs only',
            loss_terms=['physical','pose','motion','terminal','self','robot','stretch','acceleration'])
    if scratch:
        config.update(loss_profile='v018', from_scratch=True, initial_sha256=preflight['initial_sha256'],
            initialization='adaptive', optimizer='AdamW', validation_interval=1000, first_validation=250,
            weight_interval=250, public_horizons=[1,2,4,8,16], public_horizon_unlock_updates=None,
            public_changes=[1,5001,10001,20001,30001], flight_every=4,
            lr_schedule='linear 1e-5 to 1e-4 at 500 then cosine to 1e-6 at 50000',
            local_sampling='one audited VBD start + stage mixture (every fourth release)',
            loss_terms=config['loss_terms']+['flight'])
    config = json.loads(json.dumps(config))
    config_path = OUTPUT/'config.json'
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise ValueError('Run configuration changed; keep checkpoints separate')
    atomic(config_path, config)
    status(stage_gate_policy='diagnostic_only', version=VERSION, error=None)
    references = prepare_validation_references(OUTPUT, PRIOR)
    atomic(OUTPUT/'references/manifest.json', references.pop('manifest'))
    atomic(OUTPUT/'validation-assets.json', references)
    (OUTPUT/'validation/baseline').mkdir(parents=True,exist_ok=True)
    copy2(PRIOR/'validation/baseline/summary.json',OUTPUT/'validation/baseline/summary.json')
    initial, resume = OUTPUT/'initial.pt', OUTPUT/'resume.pt'
    if scratch:
        base = profile.scratch()
        verified = torch.load(initial, map_location='cpu', weights_only=True)
        if not all(torch.equal(verified['network'][k],v) for k,v in base['network'].items()):
            raise ValueError("Initial weights do not match the seeded random network")
        base['initial_sha256'] = config['initial_sha256']
        base['data_sha256'] = config['data_sha256']
        if resume.exists():
            saved = torch.load(resume, map_location='cpu', weights_only=True)
            for k in ('version','from_scratch','seed','initialization','initial_sha256','data_sha256','physical_iterations','dat'):
                if saved.get(k) != base[k]:
                    raise ValueError(f'Incompatible scratch recovery field: {k}')
    else:
        base = torch.load(PRIOR/'initial.pt', map_location='cpu', weights_only=True) | {
            'version': VERSION, 'robot_contact_response': 'candidate-midpoint', 'curriculum': True,
            'mixed_original_data': True}
    if not initial.is_file(): save_pt(initial, base)
    model = load_optimizer(resume if resume.is_file() else initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-7, weight_decay=1e-6)
    rng = np.random.default_rng(seed)
    step = 0; sums = {str(s['id']): 0. for s in STAGES}
    counts = {'windows':0,'physics_steps':0,'stages':{},'self_active':{},'robot_active':{},
        'kinds':{},'episodes':{},'garments':{},'motions':{},'public_attempts':0,'public_accepted':0,
        'local_accepted':0,'public_rejected':0}
    if resume.is_file():
        saved = torch.load(resume,map_location='cpu',weights_only=True)
        optimizer.load_state_dict(saved['optimizer']);rng.bit_generator.state=saved['rng']
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
        step=saved['step'];sums=saved['stage_sums'];counts=saved['counts']
    log = OUTPUT/'train.jsonl'
    if log.is_file():
        valid = []
        for line in log.read_text().splitlines():
            try:
                if json.loads(line)['step'] <= step: valid.append(line)
            except ValueError: pass
        pending=log.with_suffix('.tmp');pending.write_text(''.join(x+'\n' for x in valid));pending.replace(log)
    def needs_validation(index):
        return index > 0 and (index % config['validation_interval'] == 0 or index == config.get('first_validation'))

    if step and (step % config.get('weight_interval',50)==0) and not (OUTPUT/f'step-{step:06d}.pt').exists():
        save_pt(OUTPUT/f'step-{step:06d}.pt',base|{'network':model.state_dict(),'training_steps':step,'stage':saved['stage']})
    if needs_validation(step):
        validate_checkpoint(step, saved['stage'], counts)
    public = PublicEpisodes(model)
    cache = (profile.ScratchCache if scratch else previous.EpisodeCache)(model, LOCAL)
    supervised = {}
    if balanced:
        # Training references only. No held-out frame influences sampling or loss.
        for stage in STAGES:
            eligible = []
            h = stage['horizon']
            for row in rows:
                if row['kind'] != 'robot_source': continue
                with np.load(PRIOR/'references'/f"{row['name']}.npz") as reference:
                    valid = reference['valid']
                starts = sorted(set(row['general']+row['self']+row['robot']))
                starts = [start for start in starts if start+h < len(valid)
                          and np.count_nonzero(valid[start:start+h]&valid[start+1:start+h+1]) >= max(1,h//4)]
                if starts: eligible.append((row, starts))
            if not eligible: raise ValueError('No audited position targets in training split')
            supervised[stage['id']] = eligible
        atomic(OUTPUT/'shape-sampling.json', {str(sid): {row['name']:len(starts) for row,starts in pool}
                                              for sid,pool in supervised.items()})
    for stage in STAGES:
        sid=stage['id'];key=str(sid);horizon=stage['horizon']
        for group in optimizer.param_groups: group['lr']=config['learning_rates'][sid-1]
        for local in range(counts['stages'].get(key,0)+1,stage['updates']+1):
            begin=perf_counter();step+=1;optimizer.zero_grad(set_to_none=True)
            if scratch:
                for group in optimizer.param_groups:
                    group['lr'] = profile.rate(step)
            accumulated = [torch.zeros_like(p) for p in model.parameters()] if balanced else None
            status(phase='training',error=None,stage=sid,stage_step=local-1,step=step-1,
                   message=f'원본 NeDO 50% + 자체 생성 50% · {horizon}스텝 · 5회 호출')
            accepted=[];rejected=[]
            for slot in range(4):
                kind='public' if slot<2 else ('shape' if balanced and slot==2 else str(rng.choice(previous.KINDS,p=stage['mix'])))
                if scratch and slot == 3 and step % config['flight_every'] == 0:
                    kind = 'flight'
                for attempt in range(8):
                    meta={};targets=target_valid=None
                    if kind=='public':
                        actual_horizon=min(horizon,2**min(5,(step-1)//500))
                        if scratch:
                            actual_horizon = 2**(sum(step>=i for i in config['public_changes'])-1)
                        episode,meta=public.sample(counts['public_attempts'],actual_horizon,rng)
                        counts['public_attempts']+=1
                        name='original/'+meta['garment']+'/'+meta['motion'];frame=0
                    else:
                        actual_horizon=horizon
                        if kind=='flight':
                            row=robot[(step//config['flight_every']-1+attempt)%len(robot)]
                            starts=row['general']
                        elif kind=='shape':
                            pool=supervised[sid]
                            row,starts=pool[(local-1+attempt)%len(pool)]
                        else:
                            candidates=(joint if rng.random()<.5 else robot) if kind=='robot' else pools[kind]
                            row=candidates[int(rng.integers(len(candidates)))];starts=row[kind]
                        name=row['name']
                        frame=int(rng.choice(starts))
                        if kind=='flight':
                            meta={'release_frame':frame}
                            episode=cache.release(row,frame,horizon)
                            frame=0
                        else:
                            episode,targets,target_valid=cache.get(row)
                    terms=[];metrics=[];calls=[];objectives=[]
                    hook=model.register_forward_hook(lambda *_:calls.append(torch.is_grad_enabled()))
                    weights=dict(loss_weights)
                    if not balanced:
                        weights['self_proposal_weight']*=min(1.,local/50) if sid==2 else 1.
                        weights['robot_proposal_weight']*=min(1.,local/100) if sid==3 else 0.
                    try:
                        loss,_,final=differentiable_window(episode,model,frame,actual_horizon,True,
                            diagnostics=terms,contact_metrics=metrics,targets=targets,target_valid=target_valid,
                            activation_checkpointing=True,objective_metrics=objectives if balanced else None,**weights)
                    finally: hook.remove()
                    if sum(calls)!=5*actual_horizon: raise RuntimeError('Five-call forward constraint violated')
                    parts=torch.stack(terms).detach();value=float(loss.detach());peak=float(parts[:,0].max())
                    with torch.no_grad():
                        edges=episode.sim.solver.model.edges;rest=episode.sim.solver.model.rest
                        rest_lengths=(rest[edges[:,1]]-rest[edges[:,0]]).norm(dim=-1).clamp_min(1e-12)
                        ratios=(final.detach()[edges[:,1]]-final.detach()[edges[:,0]]).norm(dim=-1)/rest_lengths
                        bad_fraction=float((ratios>4.).float().mean())
                    del final
                    item={'episode':name,'kind':kind,'start':frame,'loss':value if np.isfinite(value) else None,
                          'physical_peak':peak if np.isfinite(peak) else None,
                          'horizon':actual_horizon,'bad_edge_fraction':bad_fraction}|meta
                    invalid=(bad_fraction>.05 if kind=='public' or balanced else
                             value>previous.RAW_LOSS_LIMIT or peak>previous.PHYSICAL_LIMIT)
                    if not np.isfinite(value) or not np.isfinite(peak) or invalid:
                        rejected.append(item)
                        if kind=='public': counts['public_rejected']+=1
                        del loss,episode,terms;gc.collect()
                        continue
                    window_gradient_norm = None
                    if balanced:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        window_gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
                        if not np.isfinite(window_gradient_norm): raise RuntimeError('Nonfinite window gradient')
                        for total,parameter in zip(accumulated,model.parameters()):
                            if parameter.grad is not None: total.add_(parameter.grad,alpha=.25)
                    else:
                        (loss/4).backward()
                    accepted.append(item|{'terms':parts.mean(0).tolist(),'self_active':any(m['active'] for m in metrics),
                        'robot_active':bool((parts[:,1]>1e-8).any()),'forward_calls':sum(calls)})
                    if balanced:
                        accepted[-1]['gradient_norm_before_window_clip'] = window_gradient_norm
                        accepted[-1]['objectives'] = {key: float(np.mean([m[key] for m in objectives if key in m]))
                            for key in config['loss_terms'] if any(key in m for m in objectives)}
                        accepted[-1]['shape_frames'] = sum(m.get('shape_frames',0) for m in objectives)
                    if scratch:
                        accepted[-1]['flight_frames'] = sum(m.get('flight_frames',0) for m in objectives)
                        if kind == 'flight' and accepted[-1]['flight_frames'] != actual_horizon:
                            raise RuntimeError('Free flight augmentation contains external constraints')
                        if kind == 'shape' and accepted[-1]['shape_frames'] < max(1,horizon//4):
                            raise RuntimeError('Missing audited VBD trajectory targets')
                    del loss,episode,terms
                    break
                else:
                    atomic(OUTPUT/f'rejected-{step:06d}.json',rejected)
                    raise RuntimeError(f'No valid {kind} window; last checkpoint preserved')
            if balanced:
                for parameter,total in zip(model.parameters(),accumulated): parameter.grad=total
                counts['shape_frames']=counts.get('shape_frames',0)+sum(w['shape_frames'] for w in accepted)
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),.5))
            if not np.isfinite(norm): raise RuntimeError('Nonfinite parameter gradient')
            optimizer.step()
            mean=float(np.mean([x['loss'] for x in accepted]));sums[key]+=mean
            counts['windows']+=4;counts['physics_steps']+=sum(x['horizon'] for x in accepted);counts['stages'][key]=local
            counts['self_active'][key]=counts['self_active'].get(key,0)+sum(x['self_active'] for x in accepted)
            counts['robot_active'][key]=counts['robot_active'].get(key,0)+sum(x['robot_active'] for x in accepted)
            for item in accepted:
                for group,field in [('kinds','kind'),('episodes','episode')]:
                    label=item[field];counts[group][label]=counts[group].get(label,0)+1
                public_item=item['kind']=='public'
                counts['public_accepted' if public_item else 'local_accepted']+=1
                if public_item:
                    for group,field in [('garments','garment'),('motions','motion')]:
                        label=item[field];counts[group][label]=counts[group].get(label,0)+1
            if scratch:
                counts['flight_frames'] = counts.get('flight_frames',0)+sum(w['flight_frames'] for w in accepted)
                counts['lr'] = optimizer.param_groups[0]['lr']
            payload=previous.checkpoint(base,model,optimizer,rng,step,sid,local,sums,counts)
            if resume.is_file():
                copy2(resume,OUTPUT/'resume-previous.tmp');(OUTPUT/'resume-previous.tmp').replace(OUTPUT/'resume-previous.pt')
            save_pt(resume,payload)
            record={'step':step,'stage':sid,'stage_step':local,'variant':f'stage-{sid}','loss':mean,
                'stage_loss_sum':sums[key],'cumulative_loss':sum(sums.values()),'gradient_norm':norm,
                'self_active_fraction':counts['self_active'][key]/(4*local),
                'robot_active_fraction':counts['robot_active'][key]/(4*local),'horizon':horizon,
                'windows':accepted,'rejected':rejected,'seconds':perf_counter()-begin,'calls_per_step':5}
            if balanced:
                record['objective_means'] = {name:sum(w['objectives'].get(name,0.) for w in accepted)/4
                                             for name in config['loss_terms']}
                record['shape_frames'] = sum(w['shape_frames'] for w in accepted)
            with log.open('a') as stream: stream.write(json.dumps(record)+'\n')
            status(phase='training',stage=sid,stage_step=local,step=step,checkpoint=step,
                stage_completed=counts['stages'],windows=counts['windows'],physics_steps=counts['physics_steps'],
                seen_episodes=len(counts['episodes']),sampler_counts=counts['kinds'],
                data_coverage={'garments':len(counts['garments']),'motions':len(counts['motions']),
                    'public_windows':counts['public_accepted'],'local_windows':counts['local_accepted'],
                    'public_rejected':counts['public_rejected'],
                    'local_sources':sum(not name.startswith('original/') for name in counts['episodes'])},
                message=f'Stage {sid} {local}/{stage["updates"]} · 평균 loss {sums[key]/local:.6g} · 원본/자체 각 50%')
            if balanced:
                status(objective_means=record['objective_means'], shape_frames=record['shape_frames'],
                       flight_frames=counts.get('flight_frames',0), learning_rate=optimizer.param_groups[0]['lr'])
            print(json.dumps({k:v for k,v in record.items() if k not in ('windows','rejected')}),flush=True)
            if step%config.get('weight_interval',50)==0 or local==stage['updates']:
                save_pt(OUTPUT/f'step-{step:06d}.pt',base|{'network':model.state_dict(),'training_steps':step,'stage':sid})
            if needs_validation(step) or local==stage['updates']:
                cache.items.clear();gc.collect();torch.cuda.empty_cache()
                validate_checkpoint(step,sid,counts)
            if args.stop_after and step>=args.stop_after:
                status(phase='preparing',message=f'{step}업데이트 복구 검사 지점 · 체크포인트 보존');return
            if (OUTPUT/'training-stop').exists():
                status(phase='superseded',message='중단 표식 확인 · 업데이트 경계에서 복구 저장 완료');return
    status(phase='complete',message='통합 3단계 학습 완료 · 최종 채택은 별도 평가')


if __name__=='__main__':
    try: main()
    except Exception as error:
        common.status(phase='error',error=str(error));raise
