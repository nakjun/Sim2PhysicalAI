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
