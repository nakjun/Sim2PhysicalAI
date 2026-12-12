"""Supervise mixed-source training and verify the configured completion evidence."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'outputs/line-v017b'


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def training_active(output):
    with (output/'training.lock').open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        fcntl.flock(handle,fcntl.LOCK_UN)
    return False


def target(config):
    return 50000 if config.get('version') == 'v0.18' else 4000


def completion(output):
    config=read(output/'config.json');status=read(output/'status.json')
    expected=sum(stage['updates'] for stage in config['stages'])
    if expected!=target(config):raise ValueError('Stage lengths do not match the training profile')
    if status.get('phase')!='complete':return None
    if status.get('step')!=expected or any(status['stage_completed'].get(str(s['id']))!=s['updates'] for s in config['stages']):
        raise ValueError('Completion status does not contain all three stages')
    evaluation=read(output/'validation'/f'decision-{expected:06d}.json')
    weights=output/f'step-{expected:06d}.pt'
    checksum=sha256(weights.read_bytes()).hexdigest()
    if evaluation.get('step')!=expected or evaluation.get('checkpoint_sha256')!=checksum:
        raise ValueError('Final checkpoint validation is missing or mismatched')
    import torch
    saved=torch.load(output/'resume.pt',map_location='cpu',weights_only=True)
    counts=saved['counts'];manifest=read(output/'data/manifest.json')
    expected_garments={r['name'] for r in manifest['garments']}
    expected_motions={r['name'] for r in manifest['motions']}
    expected_local={r['name'] for r in manifest['episodes']}
    missing={'garments':sorted(expected_garments-set(counts['garments'])),
             'motions':sorted(expected_motions-set(counts['motions'])),
             'local_sources':sorted(expected_local-set(counts['episodes']))}
    if saved['step']!=expected or saved.get('physical_iterations')!=5 or any(missing.values()):
        raise ValueError(f'Incomplete final checkpoint/data coverage: {missing}')
    if counts['public_accepted']!=2*expected or counts['local_accepted']!=2*expected:
        raise ValueError('Final mixed-data sampling counts differ from the fixed 50:50 protocol')
    if config.get('version') == 'v0.18':
        if not saved.get('from_scratch') or saved.get('initialization') != 'adaptive' or saved.get('dat') is not False:
            raise ValueError('Incorrect adaptive scratch checkpoint')
        if not counts.get('flight_frames') or counts['kinds'].get('flight') != expected//4:
            raise ValueError('Missing free-flight curriculum coverage')
    expected_cases=set(read(output/'references/manifest.json')['config']['selection'])
    if set(evaluation['cases'])!=expected_cases:
        raise ValueError('Final validation does not cover all selection scenes')
    return {'version':config['version'],'optimizer_updates':expected,'stages':counts['stages'],
            'physical_steps':counts['physics_steps'],'calls_per_physics_step':5,
            'original_windows':counts['public_accepted'],'generated_windows':counts['local_accepted'],
            'coverage':{'garments':len(expected_garments),'motions':len(expected_motions),'local_sources':len(expected_local)},
            'final_checkpoint_sha256':checksum,'validation':evaluation,'adopted':False,
            'note':'Training completion is separate from final model adoption and independent p95 evaluation.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    args=parser.parse_args();output=args.output.resolve()
    lock=(output/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=read(output/'config.json')
    limit=target(config)
    record=read(output/'supervisor.json')
    failures=record.get('attempts_without_progress',0);last_step=record.get('step',-1)
    restarts=record.get('restart_count',0);child=None
    def publish(phase, **fields):
        value={'phase':phase,'step':read(output/'status.json').get('step',0),
               'target':limit,'restart_count':restarts,'attempts_without_progress':failures,
               'updated':datetime.now(timezone.utc).isoformat(),**fields}
        write(output/'supervisor.json',value)
        return value
    while True:
        if (output/'supervisor-stop').exists():
            publish('stopped',message='Explicit stop marker found; automatic recovery disabled')
            return
        status=read(output/'status.json');step=status.get('checkpoint',0)
        if step>last_step:failures=0;last_step=step
        if training_active(output):
            publish('watching',message=f'기존 학습을 유지하며 {limit:,}업데이트와 최종 검증을 확인합니다.')
            time.sleep(30)
            continue
        if child is not None:
            child.wait();child=None
        try:
            result=completion(output)
        except (OSError,ValueError,KeyError,RuntimeError) as error:
            publish('needs_attention',error=str(error));raise
        if result is not None:
            write(output/'completion.json',result)
            publish('complete',message=f'{limit:,}업데이트·3단계·최종 검증·전체 원천 사용을 확인했습니다.')
            print(f'Verified {limit:,}-update completion',flush=True)
            return
        if failures>=3:
            publish('needs_attention',error='Same checkpoint failed recovery three times; inspect logs before changing data or loss')
            raise RuntimeError('Repeated recovery failure; checkpoint preserved')
        if not (output/'resume.pt').is_file():
            raise FileNotFoundError('Recovery checkpoint missing; refusing to start over')
        failures+=1;restarts+=1
        publish('recovering',message=f'{step}업데이트 체크포인트에서 동일 설정으로 복구합니다.')
        log=output/f'supervisor-restart-{restarts:03d}.log'
        name = config.get('loss_profile','v017b')
        if name not in ('v017b','v017c','v018'):
            raise ValueError("Unknown training profile")
        profile = ['--profile',name]
        with log.open('a') as stream:
            child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/train_line_v017b.py'),
                '--output',str(output),*profile],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        print(f'Resuming step {step}; log={log.name}',flush=True)
        time.sleep(30)


if __name__=='__main__':main()
