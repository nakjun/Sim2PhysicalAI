"""Mine general/contact windows and add collision-audited folded cloth starts."""

import gc
from hashlib import sha256
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import numpy as np
import torch

from line_v017_common import DATA, OUTPUT, PRIOR, atomic, status
from nedo_compact import FiveUpdateCloth, load_optimizer
from nedo.state import History, State
from train_line_refinement import cpu_states
from train_line_v014c import (TrainingEpisode, cloth_contact_terms, configure_step, roll_in_episode, save_pt)
from train_line_v014c_stability import stable_prefix
from check_nedo_fold import ipc


def box(center, half):
    verts = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                      [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=np.float32)
    faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                      [3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5]], dtype=np.int32)
    return verts * np.array(half, dtype=np.float32) + center, faces


def synthetic(size, gap, joint, variant):
    span = .24 + variant * .025
    x, z = np.meshgrid(np.linspace(-span/2, span/2, size), np.linspace(-span/2, span/2, size))
    rest = np.column_stack((x.ravel(), np.full(x.size, .8), z.ravel())).astype(np.float32)
    faces = []
    for row in range(size-1):
        for col in range(size-1):
            a=row*size+col
            faces.extend(([a,a+size,a+1],[a+1,a+size,a+size+1]))
    faces=np.asarray(faces,dtype=np.int32)
    radius=gap/2; s=rest[:,0]; arc=np.clip((s+np.pi*radius/2)/radius,0,np.pi)
    positions=rest.copy()
    positions[:,0]=np.where(s < -np.pi*radius/2,s+np.pi*radius/2,
                           np.where(s > np.pi*radius/2,-s+np.pi*radius/2,radius*np.sin(arc)))
    positions[:,1]+=(radius*(1-np.cos(arc)))
    # The fold is a safe initial geometry, not a supervised future trajectory.
    targets=np.repeat(positions[None],97,axis=0)
    masks=np.zeros((97,len(rest)),dtype=bool)
    pins=np.array([0,(size-1)*size])
    masks[:,pins]=True
    for frame in range(97):
        targets[frame,pins,1]+= .002*np.sin(frame/96*np.pi*2)
    initial_velocity=np.zeros_like(rest)
    initial_velocity[s>span/4,1]=-.01*(variant+1)
    if joint:
        body, body_faces=box(np.array([-span/4,.8,span/2+.011],dtype=np.float32),[span/3,.015,.01])
        motion=np.repeat(body[None],97,axis=0)
        motion[:,:,2]-=np.linspace(0,.002,97,dtype=np.float32)[:,None]
    else:
        body_faces=np.empty((0,3),dtype=np.int32);motion=np.empty((97,0,3),dtype=np.float32)
    return dict(rest=rest,faces=faces,targets=targets,masks=masks,initial_positions=positions,
                initial_velocity=initial_velocity,body_positions=motion,body_faces=body_faces,
                time_s=np.arange(97)/120,active_grasp=np.repeat([[True,False]],97,axis=0))


def load_synthetic(path, model):
    with np.load(path) as f: cloth={key:f[key] for key in f.files}
    body=(cloth['body_positions'],cloth['body_faces']) if len(cloth['body_faces']) else None
    sim=FiveUpdateCloth(*(cloth[k] for k in ('rest','faces','targets','masks')), model,
                        body_motion=body,body_surface_contacts=body is not None)
    pos=torch.as_tensor(cloth['initial_positions'],device='cuda')
    vel=torch.as_tensor(cloth['initial_velocity'],device='cuda')
    return TrainingEpisode(sim,cloth,{0:(pos,vel,model.initial_history(pos[None]))},np.array([]),np.array([0]))


def pose_safe(points, faces):
    edges=np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
    mesh=ipc.CollisionMesh(points.astype(float),edges.astype(np.int32),faces.astype(np.int32))
    return not ipc.has_intersections(mesh,points.astype(float),ipc.LBVH())


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    ipc.set_logger_level(ipc.LoggerLevel.error)
    folder=OUTPUT/'data';folder.mkdir(parents=True,exist_ok=True)
    model=load_optimizer(PRIOR/'initial.pt')
    model.robot_contact_response='candidate-midpoint'
    manifest_path=folder/'manifest.json'
    report=json.loads(manifest_path.read_text()) if manifest_path.is_file() else {'version':'v0.17','episodes':[], 'complete':False}
    report['complete']=False
    report['protocol_version']=2
    atomic(manifest_path,report)
    known={r['name'] for r in report['episodes']}
    names=json.loads((PRIOR/'references/manifest.json').read_text())['config']['training']
    rows=[r for r in json.loads((DATA/'dataset.json').read_text())['episodes'] if r['name'] in names]
    for row in rows:
        if row['name'] in known: continue
        status(phase='preparing',message=f"일반/접촉 창 분류 · {row['name']}")
        episode=roll_in_episode(DATA,row,model,clean_contact_sampling=True)
        maximum,bad=stable_prefix(episode,32)
        with np.load(PRIOR/'references'/f"{row['name']}.npz") as f: valid=f['valid']
        general,robot,self_starts,joint_starts=[],[],[],[]
        solver=episode.sim.solver
        for start in range(0,max(0,maximum)+1,8):
            pos,vel,history=episode.state[start]
            state=State(pos.clone(),vel.clone(),history=history.clone())
            fixed,control=configure_step(solver,episode.sim.controls[start])
            solver.prepare(state,control)
            self_loss=float(cloth_contact_terms(solver,state,pos,state.candidate))
            normal=state.body_contact.collision_normals
            gap=((state.candidate[:,None]-state.body_contact.collision_points)*normal).sum(-1)
            active=(normal.square().sum(-1)>.5)&~fixed[:,None]
            near=bool(((gap<.004)&active).any())
            if valid[start:start+33].all() and not near and self_loss<1e-8:general.append(start)
            if near:robot.append(start)
            if self_loss>1e-8:self_starts.append(start)
            if near and self_loss>1e-8:joint_starts.append(start)
        saved={'state':cpu_states(episode),'events':episode.events.tolist(),'contacts':episode.contacts.tolist()}
        save_pt(folder/f"{row['name']}.pt",saved)
        report['episodes'].append({'name':row['name'],'kind':'robot_source','source':row,
            'general':general,'self':self_starts,'robot':robot,'joint':joint_starts,
            'first_unstable':bad,'asset':row['asset'],'source_sha256':sha256((DATA/row['episode']).read_bytes()).hexdigest()})
        atomic(manifest_path,report)
        print(row['name'],{k:len(v) for k,v in [('general',general),('self',self_starts),('robot',robot)]},flush=True)
        del episode,solver,state;gc.collect();torch.cuda.empty_cache()
    for size in (9,13,17):
        for variant,gap in enumerate((.0011,.0013,.00145)):
            for joint in (False,True):
                name=f"{'joint' if joint else 'self'}-fold-{size}-{variant}"
                if name in known:continue
                status(phase='preparing',message=f"자기접촉 초기 형상 IPC 검사 · {name}")
                cloth=synthetic(size,gap,joint,variant)
                if not pose_safe(cloth['initial_positions'],cloth['faces']):
                    raise RuntimeError(f'Initial synthetic self intersection: {name}')
                if joint:
                    points=np.concatenate([cloth['initial_positions'],cloth['body_positions'][0]])
                    faces=np.concatenate([cloth['faces'],cloth['body_faces']+len(cloth['rest'])])
                    if not pose_safe(points,faces):raise RuntimeError(f'Initial external intersection: {name}')
                path=folder/f'{name}.npz'
                np.savez_compressed(path,**cloth)
                report['episodes'].append({'name':name,'kind':'synthetic','asset':f'procedural-square-{size}',
                    'general':[],'self':[0],'robot':[0] if joint else [],'joint':[0] if joint else [],
                    'initial_ipc_clear':True,'gap_mm':gap*1000,'vertices':size*size,
                    'source_sha256':sha256(path.read_bytes()).hexdigest()})
                atomic(manifest_path,report)
    # Classify a full 32-step window, not just its first sampled frame. The
    # existing sensor list ends at maximum_start, so reserve a further 32 steps.
    for row in report['episodes']:
        if row['kind']!='robot_source' or row.get('window_audited'):continue
        status(phase='preparing',error=None,message=f"32스텝 창·초기 자기교차 검사 · {row['name']}")
        saved=torch.load(folder/f"{row['name']}.pt",map_location='cpu',weights_only=True)
        sensor_self=set(row['self']);sensor_body=set(row['robot'])
        available=sorted(saved['state'])
        limit=min(available[-1]-64, (row['first_unstable']-72) if row['first_unstable'] else available[-1]-64)
        original_general=set(row['general'])
        groups={key:[] for key in ('general','self','robot','joint')}
        with np.load(DATA/row['source']['episode']) as original:faces=original['faces']
        rejected=0
        for start in range(0,max(-1,limit)+1,8):
            times=set(range(start,start+33,8))
            self_near=bool(times&sensor_self);body_near=bool(times&sensor_body)
            categories=[]
            if start in original_general and not self_near and not body_near:categories.append('general')
            if self_near and not body_near:categories.append('self')
            if body_near:categories.append('robot')
            if body_near and self_near:categories.append('joint')
            if categories and not pose_safe(saved['state'][start][0].numpy(),faces):
                rejected+=1;continue
            for key in categories:groups[key].append(start)
        row.update(groups);row['window_audited']=True;row['initial_self_intersection_rejections']=rejected
        atomic(manifest_path,report)
    report['complete']=True
    report['counts']={key:sum(len(r[key]) for r in report['episodes']) for key in ('general','self','robot','joint')}
    if not all(report['counts'].values()):raise RuntimeError(f'Missing curriculum category {report["counts"]}')
    atomic(manifest_path,report)
    status(phase='preparing',message=f"학습 데이터 {len(report['episodes'])}개 준비 · 범주별 창 {report['counts']}")
    print(report['counts'],flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        status(phase='error',error=str(error));raise
