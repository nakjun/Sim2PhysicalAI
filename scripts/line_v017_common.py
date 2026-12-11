"""Fixed v0.17 protocol and atomic progress records."""

from datetime import datetime, timezone
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/line-v017"
PRIOR = ROOT / "outputs/line-v014c-refinement"
DATA = ROOT / "outputs/line-v014c/stability/data-draped"
STAGES = [
    {"id": 1, "name": "일반 천 운동", "updates": 500, "horizon": 8, "mix": [1., 0., 0.]},
    {"id": 2, "name": "자기접촉 + 일반 운동", "updates": 1500, "horizon": 16, "mix": [.3, .7, 0.]},
    {"id": 3, "name": "로봇·외부 접촉 + 자기접촉", "updates": 2000, "horizon": 32, "mix": [.2, .3, .5]},
]
LEGACY_STAGE_GATE = 'Finite rollouts/grip; <=10% scene RMSE regression; stage 2 self paths nonregressing'
STAGE_GATE = 'Diagnostic only; continue all 4000 updates despite intermediate quality regression'


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def status(**updates):
    path = OUTPUT / "status.json"
    old = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    if "message" in updates:
        updates["activity"] = (old.get("activity", []) + [updates.pop("message")])[-8:]
    atomic(path, old | updates | {"updated": datetime.now(timezone.utc).isoformat()})


def training_config(path, config):
    """Allow only the user-requested stopping-policy migration on an existing run."""
    config = json.loads(json.dumps(config))
    old = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    if old.get('data_sha256') and old != config:
        changed = {key for key in old.keys() | config.keys() if old.get(key) != config.get(key)}
        if changed != {'stage_gate'} or old.get('stage_gate') != LEGACY_STAGE_GATE or config.get('stage_gate') != STAGE_GATE:
            raise ValueError('Training protocol changed; do not mix checkpoints')
        archived = path.with_name('config-before-advisory.json')
        if not archived.is_file():
            atomic(archived, old)
        history_path = path.with_name('protocol-changes.json')
        history = json.loads(history_path.read_text(encoding='utf-8')) if history_path.is_file() else []
        change = {'field': 'stage_gate', 'from': LEGACY_STAGE_GATE, 'to': STAGE_GATE,
                  'reason': 'User requested continuation through all three stages after the 500-update stop',
                  'effective_after_update': 500}
        if not any(all(row.get(k) == v for k, v in change.items()) for row in history):
            history.append(change | {'updated': datetime.now(timezone.utc).isoformat()})
            atomic(history_path, history)
    atomic(path, config)
    return config
