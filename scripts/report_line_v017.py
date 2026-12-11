"""Export the v0.17 launch evidence without trained or teacher weights."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from line_v017_common import ROOT, OUTPUT, atomic


def main():
    report={'version':'v0.17','captured_at':datetime.now(timezone.utc).isoformat(),'adopted':False}
    for key,name in {'configuration':'config.json','preflight':'preflight.json','window_checks':'window-checks.json',
                     'resume_check':'resume-check.json','data':'data/manifest.json','status':'status.json'}.items():
        path=OUTPUT/name
        if path.is_file():report[key]=json.loads(path.read_text(encoding='utf-8'))
    records=[]
    log=OUTPUT/'train.jsonl'
    if log.is_file():
        for line in log.read_text(encoding='utf-8').splitlines():
            try:records.append(json.loads(line))
            except ValueError:continue  # A live writer may not have completed its last record.
    report['training_snapshot']={'updates':records[-1]['step'] if records else 0,'first_updates':records[:2],
                                 'latest':records[-1] if records else None}
    files=['scripts/train_line_v017.py','scripts/build_line_v017_data.py','scripts/train_line_v014c.py',
           'scripts/check_line_v017.py','scripts/check_line_v017_windows.py','scripts/line_v017_common.py']
    report['code_sha256']={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    report['checkpoint_sha256']={name:sha256((OUTPUT/name).read_bytes()).hexdigest()
                                 for name in ('initial.pt',) if (OUTPUT/name).is_file()}
    atomic(ROOT/'docs/benchmarks/line-v0.17-startup.json',report)


if __name__=='__main__':main()
