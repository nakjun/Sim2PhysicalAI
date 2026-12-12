"""Verify completion checks reject partial stages and missing final evidence."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from supervise_line_v017b import completion, read, write


def main():
    with TemporaryDirectory() as folder:
        root=Path(folder)
        for name in ('data','validation','references'):(root/name).mkdir()
        stages=[{'id':1,'updates':500},{'id':2,'updates':1500},{'id':3,'updates':2000}]
        write(root/'config.json',{'version':'v0.17B','stages':stages})
        write(root/'status.json',{'phase':'training','step':250})
        assert completion(root) is None
        write(root/'status.json',{'phase':'complete','step':4000,'stage_completed':{'1':500,'2':1500,'3':2000}})
        weights=root/'step-004000.pt';weights.write_bytes(b'final-checkpoint-fixture')
        report={'step':4000,'checkpoint_sha256':sha256(weights.read_bytes()).hexdigest(),'cases':{'held':{}}}
        write(root/'validation/decision-004000.json',report)
        write(root/'references/manifest.json',{'config':{'selection':['held']}})
        write(root/'data/manifest.json',{'garments':[{'name':'shirt'}],'motions':[{'name':'motion'}],
                                       'episodes':[{'name':'local'}]})
        counts={'garments':{'shirt':8000},'motions':{'motion':8000},'episodes':{'local':8000},
                'public_accepted':8000,'local_accepted':8000,'stages':{'1':500,'2':1500,'3':2000},'physics_steps':100000}
        checkpoint={'step':4000,'physical_iterations':5,'counts':counts}
        torch.save(checkpoint,root/'resume.pt')
        assert completion(root)['optimizer_updates']==4000
        report['step']=3750;write(root/'validation/decision-004000.json',report)
        try:completion(root)
        except ValueError:pass
        else:raise AssertionError('Missing final validation was accepted')
        report['step']=4000;write(root/'validation/decision-004000.json',report)
        checkpoint['counts']['motions']={};torch.save(checkpoint,root/'resume.pt')
        try:completion(root)
        except ValueError:pass
        else:raise AssertionError('Missing motion coverage was accepted')
        checkpoint['counts']['motions']={'motion':8000};checkpoint['physical_iterations']=10
        torch.save(checkpoint,root/'resume.pt')
        try:completion(root)
        except ValueError:pass
        else:raise AssertionError('Wrong call budget was accepted')
        write(root/'config.json',{'version':'v0.18','stages':[
            {'id':1,'updates':10000},{'id':2,'updates':20000},{'id':3,'updates':20000}]})
        counts.update(stages={'1':10000,'2':20000,'3':20000},public_accepted=100000,local_accepted=100000,
                      kinds={'flight':12500},flight_frames=125000)
        write(root/'status.json',{'phase':'complete','step':50000,'stage_completed':counts['stages']})
        (root/'step-050000.pt').write_bytes(weights.read_bytes())
        write(root/'validation/decision-050000.json',report|{'step':50000})
        checkpoint.update(step=50000,physical_iterations=5,initialization='adaptive',from_scratch=True,dat=False)
        torch.save(checkpoint,root/'resume.pt')
        assert completion(root)['optimizer_updates']==50000
        torch.save(checkpoint|{'initialization':'inertial'},root/'resume.pt')
        try:completion(root)
        except ValueError:pass
        else:raise AssertionError('Missing adaptive initialization was accepted')
    print('PASS: partial run, final evaluation, data coverage and five-call completion checks',flush=True)


if __name__=='__main__':main()
