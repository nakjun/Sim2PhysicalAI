"""Export mixed-data startup evidence without assets or checkpoint tensors."""
from datetime import datetime, timezone
import json
from line_mixed_data import OUTPUT, ROOT, digest
from line_v017_common import atomic


def main():
    read=lambda name:json.loads((OUTPUT/name).read_text())
    data=read('data/manifest.json')
    status=read('status.json')
    names=('line_mixed_data.py','train_line_v017b.py','train_line_v014c.py',
           'nedo_compact.py','run_nedo_fold.py','check_line_v017b.py','check_line_v017b_resume.py')
    report={'exported_utc':datetime.now(timezone.utc).isoformat(),'version':'v0.17B',
        'adopted':False,'config':read('config.json'),'counts':data['counts'],
        'original_source_revision':data['nedo_revision'],'vto_revision':data['vto_revision'],
        'motion_count_note':data['motion_count_note'],
        'garments':[{k:v for k,v in row.items() if k!='path'} for row in data['garments']],
        'motions':[{k:v for k,v in row.items() if k!='path'} for row in data['motions']],
        'local_sources':[{'name':r['name'],'kind':r['kind'],'sha256':r['source_sha256']} for r in data['episodes']],
        'held_out_robot_sequences':data['held_out_robot_sequences'],
        'preflight':read('preflight.json'),'recovery':read('resume-check.json'),
        'training_snapshot':{key:status.get(key) for key in ('step','stage','checkpoint','data_coverage','error')},
        'code_sha256':{name:digest(ROOT/'scripts'/name) for name in names}}
    atomic(ROOT/'docs/benchmarks/line-v0.17b-startup.json',report)
    print(json.dumps(report['training_snapshot']),flush=True)


if __name__=='__main__':main()
