"""Read the v0.17 curriculum without importing GPU training dependencies."""

from datetime import datetime, timezone
import json


def curriculum_state(run, read_json, tail, version='v0.17'):
    config = read_json(run / "config.json") or {}
    status = read_json(run / "status.json") or {}
    stage = status.get("stage", 1)
    records = []
    for line in tail(run / "train.jsonl", 1000000):
        try:
            row = json.loads(line)
            if row["stage"] == stage:
                row["average_loss"] = row["stage_loss_sum"] / row["stage_step"]
                records.append(row)
        except (ValueError, KeyError):
            continue
    stages = config.get("stages", [])
    counts = status.get("stage_completed", {})
    progress = [{**item, "completed": counts.get(str(item["id"]), 0)} for item in stages]
    phases = {"preparing": "데이터·접촉 gradient 검사 중", "training": "누적 커리큘럼 학습 중",
              "validation": "고정 장면 검증 중", "complete": "학습 완료 · 채택 평가 확인",
              "error": "학습 중단 · 복구 체크포인트 보존", "superseded": "학습 중단 · 복구 체크포인트 보존",
              "gate_failed": "단계 진입 기준 미달 · 검토 필요"}
    heartbeat = read_json(run / "heartbeat.json") or {}
    timestamps = [x for x in (status.get("updated"), heartbeat.get("updated")) if x]
    updated = max(timestamps) if timestamps else None
    fresh = bool(updated and (datetime.now(timezone.utc) - datetime.fromisoformat(updated)).total_seconds() < 180)
    validation = read_json(run / "validation-latest.json") or {}
    history = []
    for path in sorted((run / 'validation').glob('decision-*.json')):
        item = read_json(path)
        if item and item.get('cases'):
            history.append(item)
    baseline = read_json(run / 'validation/baseline/summary.json') or {}
    return {"version": version, "phase": f"{stage}/3단계 · {phases.get(status.get('phase'), '준비 중')}",
            "errors": [status["error"]] if status.get("error") else [], "report": f"/report?run={version}",
            "log": status.get("activity", []), "scenes": [], "rmse": None, "refinement": None,
            "curriculum": {"stages": progress, "current": stage, "status": status,
                           "preflight": read_json(run / "preflight.json"), "validation": validation,
                           "validation_history": history, "validation_baseline": baseline.get('cases', {}),
                           "coverage": read_json(run / "data/manifest.json"), "config": config,
                           "supervisor": read_json(run / "supervisor.json")},
            "robot": {"total": sum(item["updates"] for item in stages) or 1,
                      "latest": records[-1] if records else {"step": status.get("step", 0)},
                      "checkpoint": status.get("checkpoint"), "updated": updated, "fresh": fresh and status.get("phase") != "superseded",
                      "points": records[-80:], "variant": f"stage-{stage}", "prepared": config.get("training", 0),
                      "train": config.get("training", 0), "validation": config.get("validation", 0),
                      "parameters": 29142, "recent": None, "history": False, "stage_average": True}}
