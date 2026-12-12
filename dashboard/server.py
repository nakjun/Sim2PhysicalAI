"""Serve the local NeDO run monitor and bridge one existing Codex chat."""

import argparse
from collections import deque
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite
import os
from pathlib import Path
import re
import secrets
import shutil
from statistics import median
import subprocess
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import UUID
from curriculum import curriculum_state


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
DEFAULT_RUN = ROOT / "outputs" / "nedo-endtoend" / "nedo15-mixed" / "v0.13"
CASES = {
    "robot-square": "양팔 사각 천 접기", "robot-tshirt": "양팔 티셔츠 접기", "robot-skirt": "스커트 들기·정지",
    "diagonal_slide": "대각선 접기·밀기", "delayed_twist": "두 점 시차 비틀기",
    "reopen_refold": "펼쳤다 다시 접기", "diffcloth-flag-cross": "깃발 교차축 접기",
    "diffcloth-flag-offset": "깃발 비대칭 접기",
}
EPOCH_LINE = re.compile(r"^Epoch (\d+)/(\d+) \| (\d+) steps \| loss ([\d.eE+-]+) \| ([\d.]+)s")
TIMING_LINE = re.compile(r"^([a-z_-]+) (\{.+\})$")
OFFICIAL_VERSION = "v0.14B"
ROBOT_VERSION = "v0.14C"
ROBOT_RUN = ROOT / "outputs" / "line-v014c"
SCRATCH_VERSION = "v0.15A"
SCRATCH_RUN = ROOT / "outputs" / "line-v015a"
EXTENDED_VERSION = "v0.15B"
JOINT_VERSION = "v0.16"
ROBOT_SCRATCH_VERSION = "v0.16B-pilot"
NATIVE_ROBOT_VERSION = "v0.16B"
REFINEMENT_VERSION = "v0.14C-refinement"
REFINEMENT_RUN = ROOT / "outputs" / "line-v014c-refinement"
CURRICULUM_RUN = ROOT / "outputs" / "line-v017"
CURRICULUM_RUNS = {"v0.17": CURRICULUM_RUN, "v0.17B": ROOT / "outputs" / "line-v017b",
                   "v0.17C": ROOT / "outputs" / "line-v017c"}
NATIVE_ROBOT_EVALUATION = ROOT / "outputs" / "line-v016b-native-evaluation"
RETIRED_VERSIONS = {JOINT_VERSION, ROBOT_SCRATCH_VERSION, NATIVE_ROBOT_VERSION}
LOCAL_TRAINING = {REFINEMENT_VERSION: REFINEMENT_RUN,
                  ROBOT_SCRATCH_VERSION: ROOT / "outputs" / "line-v016b", JOINT_VERSION: ROOT / "outputs" / "line-v016",
                  EXTENDED_VERSION: ROOT / "outputs" / "line-v015b", SCRATCH_VERSION: SCRATCH_RUN}
PHYSICAL_VALIDATION_VERSIONS = (EXTENDED_VERSION, JOINT_VERSION, ROBOT_SCRATCH_VERSION, REFINEMENT_VERSION)
ROBOT_CASES = {"robot-dangle": "한 점 매달기", "robot-square": "양팔 사각 천 접기"}
NECK_LIFT = "robot-tshirt-neck-lift"
NECK_LIFT_LABEL = "티셔츠 목둘레 들기·당기기"
ROBOT_SUITE_CASES = ROBOT_CASES | CASES
SCRATCH_CASES = {key: CASES[key] for key in ("diagonal_slide", "delayed_twist", "reopen_refold", "robot-skirt")}
SCRATCH_CASES[NECK_LIFT] = NECK_LIFT_LABEL
OFFICIAL_STEPS = 500_000
OFFICIAL_BATCH_SIZE = 8
WEIGHTS_NAME = re.compile(r"^weights_(\d+)\.pt$")
TRAINING_ERROR = re.compile(r"^(?:[\w.]+\.)?(?:OutOfMemoryError|RuntimeError|ValueError|FileNotFoundError|AssertionError|OSError):")


def tail(path, limit=256_000):
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, 2)
            handle.seek(max(0, size - limit))
            if size > limit:
                handle.readline()
            return handle.read().decode("utf-8-sig", errors="replace").splitlines()
    except OSError:
        return []


@lru_cache(maxsize=96)
def read_version(path, modified, size):
    return json.loads(path.read_text(encoding="utf-8"))


def read_json(path):
    try:
        stat = path.stat()
        return read_version(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError):
        return None


def last_update(path):
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    except OSError:
        return None


def training_diagnostic(path):
    for line in reversed(tail(path, 24_000)):
        if line.startswith('{"event": "retry"'):
            return None, True
        if line.startswith(('{"step":', '{"event": "start"')):
            break
        if line.startswith('{"event": "resume"'):
            return None, True
        if "OutOfMemoryError:" in line:
            return "CUDA 메모리 부족으로 학습이 중단됐습니다.", False
        if TRAINING_ERROR.match(line):
            return line[:220], False
    return None, False


def official_state(run, runtime_log, version=OFFICIAL_VERSION):
    log = run / "train.jsonl"
    points = []
    mixed = version == NATIVE_ROBOT_VERSION
    full_window = max(256_000, log.stat().st_size + 1) if mixed and log.is_file() else 256_000
    for line in tail(log, full_window):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or type(row.get("step")) is not int:
            continue
        if row.get("event") == "resume":
            while points and points[-1]["step"] > row["step"]:
                points.pop()
            continue
        while points and points[-1]["step"] >= row["step"]:
            points.pop()
        loss = row.get("loss")
        points.append({"step": row["step"], "loss": loss if isinstance(loss, (int, float)) and isfinite(loss) else None,
                       "accepted": row.get("accepted"), "contact_scale": row.get("contact_scale")})
    if mixed:
        total_loss = observations = 0
        for point in points:
            if point["loss"] is not None:
                total_loss += point["loss"]
                observations += 1
            point["average_loss"] = total_loss / observations if observations else None
    points = points[-80:]
    latest = points[-1] if points else None
    checkpoint = max((int(match[1]) for path in run.glob("weights_*.pt")
                      if (match := WEIGHTS_NAME.fullmatch(path.name)) and path.is_file()), default=None)
    saved = read_json(run / "checkpoint-status.json") or {}
    checkpoint = saved.get("step", checkpoint)
    now, updated = datetime.now(timezone.utc), last_update(log)
    error_time = last_update(runtime_log)
    error, retrying = (training_diagnostic(runtime_log) if error_time and (updated is None or error_time >= updated)
                       else (None, False))
    retrying = retrying and (now - error_time).total_seconds() < 90
    fresh = bool(updated and (now - updated).total_seconds() < 90)
    evaluation = (read_json(NATIVE_ROBOT_EVALUATION / "status.json") or {}) if mixed else {}
    if checkpoint is not None and checkpoint >= OFFICIAL_STEPS:
        phase = ("학습·검증 완료" if evaluation.get("phase") == "complete" else
                 "학습 완료 · 독립 검증 중" if evaluation else "학습 완료")
    elif error:
        phase = "학습 중단"
    elif retrying:
        phase = "체크포인트에서 재개 중"
    elif fresh:
        phase = "학습 로그 갱신 중"
    elif latest:
        phase = "학습 로그 갱신 대기"
    else:
        phase = "첫 학습 로그 대기"
    loss_key = "average_loss" if mixed else "loss"
    label = "기록 평균 손실" if mixed else "손실"
    activity = [f"{row['step']:,}스텝 · {label} {row[loss_key]:.5g}" for row in points[-5:]
                if row[loss_key] is not None]
    robot_data = read_json(run / "robot-data.json") or {} if mixed else {}
    if mixed and type(saved.get("robot_slots")) is int:
        activity.insert(0, f"저장 시점의 Panda 에피소드 {saved['robot_slots']}/{saved['pool_size']}")
    recent_rows = points[-40:] if mixed else []
    recent_losses = sorted(row["loss"] for row in recent_rows if row["loss"] is not None)
    recent = ({"median": median(recent_losses), "p95": recent_losses[(95 * len(recent_losses) + 99) // 100 - 1],
               "count": len(recent_losses),
               "rejected": sum(OFFICIAL_BATCH_SIZE - row["accepted"] for row in recent_rows
                               if type(row.get("accepted")) is int)} if recent_losses else None)
    validation = (read_json(NATIVE_ROBOT_EVALUATION / "rmse-validation" / "summary.json") or {}) if mixed else {}
    return {"version": version, "phase": phase, "time": now.isoformat(), "rmse": validation.get("cases"),
            "errors": [error] if error else [], "report": f"/report?run={version}", "log": activity,
            "official": {"total": OFFICIAL_STEPS, "latest": latest, "checkpoint": checkpoint,
                         "backup": saved.get("backup_step"),
                         "updated": updated.isoformat() if updated else None, "fresh": fresh and not (error or retrying),
                         "batch_size": OFFICIAL_BATCH_SIZE, "points": points, "logged_average": mixed,
                         "robot_episodes": robot_data.get("training_episodes"), "recent": recent}}


def robot_training_state(run, version=ROBOT_VERSION):
    scratch = version in LOCAL_TRAINING
    stabilizing = (run / "stability" / "status.json").is_file()
    multi = (run / "stability" / "multi" / "status.json").is_file()
    full = (run / "full" / "status.json").is_file()
    training = run / "stability" / "multi" if multi else run / "stability" if stabilizing else run / "full" if full else run
    tag = ("v0.14C 형상·로봇 접촉 미세조정" if version == REFINEMENT_VERSION else
           "무작위 초기화 · 확장 Panda 조작" if version == ROBOT_SCRATCH_VERSION else
           "형상·천 접촉·로봇 접촉" if version == JOINT_VERSION else
           "v0.15A에서 이어 학습" if version == EXTENDED_VERSION else "무작위 초기화" if scratch else
           "양팔 포함 안정화 탐색" if multi else "안정화 탐색" if stabilizing else "본학습" if full else "파일럿")
    status_path = training / "status.json"
    status = read_json(status_path) or {}
    variant = status.get("variant")
    log = training / "train.jsonl"
    trace = []
    for line in tail(log):
        try:
            row = json.loads(line)
            if type(row.get("step")) is int and row["step"] > 0 and isfinite(row["cumulative_loss"]):
                row["average_loss"] = row["cumulative_loss"] / row["step"]
                trace.append(row)
        except (ValueError, TypeError, KeyError):
            continue
    points = [row for row in trace if row.get("variant") == variant]
    history = not points and bool(trace) and status.get("phase") in ("evaluation", "rendering", "complete")
    if history:
        variant = trace[-1]["variant"]
        points = [row for row in trace if row.get("variant") == variant]
    updated = last_update(status_path) or last_update(run / "dataset.json")
    recent_losses = sorted(point["loss"] for point in points[-40:]
                           if isinstance(point.get("loss"), (int, float)) and isfinite(point["loss"]))
    recent = ({"median": median(recent_losses), "p95": recent_losses[max(0, (95 * len(recent_losses) + 99) // 100 - 1)],
               "count": len(recent_losses), "rejected": sum(point.get("rejected", 0) for point in points[-40:])}
              if recent_losses else None)
    suite = run / "evaluation" if scratch else run / "stability" / "full-suite"
    previews = sorted((folder for folder in suite.glob("checkpoint-*")
                       if re.fullmatch(r"checkpoint-\d{4,}", folder.name) and (folder / "setup.json").is_file()),
                      key=lambda folder: int(folder.name.removeprefix("checkpoint-")), reverse=True) if version in PHYSICAL_VALIDATION_VERSIONS else []
    pickup = run / "stability" / "tshirt-neck-lift-final" / NECK_LIFT
    suite_active = (suite / "setup.json").is_file()
    pickup_ready = (pickup / "metrics.json").is_file() and (pickup / "gt_pred.gif").is_file()
    board_cases = SCRATCH_CASES if scratch else ROBOT_SUITE_CASES if suite_active else ROBOT_CASES
    if pickup_ready:
        board_cases = {NECK_LIFT if key == "robot-tshirt" else key:
                       NECK_LIFT_LABEL if key == "robot-tshirt" else name for key, name in board_cases.items()}
        board_cases[NECK_LIFT] = NECK_LIFT_LABEL
    scenes = []
    for key, name in board_cases.items():
        if key not in ROBOT_CASES:
            folder = pickup if key == NECK_LIFT and not scratch else suite / key
            checkpoint = None
            if previews and not (folder / "gt_pred.gif").is_file():
                for preview in previews:
                    if (preview / key / "metrics.json").is_file():
                        folder = preview / key
                        checkpoint = preview.name.removeprefix("checkpoint-")
                        break
            record = read_json(folder / "metrics.json") or read_json(folder / "timing.json") or {}
            methods = record.get("methods", {})
            student, teacher = (methods.get(method, {}) for method in ("student", "teacher10"))
            ccd, robot = student.get("ccd"), student.get("robot_contact_ccd")
            updated = max((stamp for stamp in (updated, last_update(folder / "metrics.json"),
                                               last_update(folder / "timing.json")) if stamp), default=None)
            comparison = f"&checkpoint={checkpoint}" if checkpoint else ""
            settling = record.get("jitter", {}).get("methods", {}).get("student", {}).get("by_cutoff_hz", {})
            previous_rmse, previous_video = None, None
            if version in PHYSICAL_VALIDATION_VERSIONS and record.get("mesh_sha256"):
                former_suite = "tshirt-neck-lift-final" if key == NECK_LIFT else "full-suite"
                former = ROBOT_RUN / "stability" / former_suite / key
                former_result = read_json(former / "metrics.json") or {}
                same_inputs = (all(former_result.get(field) == record.get(field) for field in ("mesh_sha256", "control_sha256"))
                               and former_result.get("robot_contact", {}).get("colliders_sha256")
                               == record.get("robot_contact", {}).get("colliders_sha256"))
                if same_inputs:
                    previous_rmse = former_result.get("methods", {}).get("student", {}).get("free_final_rmse_mm")
                    if (former / "gt_pred.gif").is_file():
                        previous_video = f"/media/{key}?run={ROBOT_VERSION}&basis=suite"
            scenes.append({"name": name, "student": student.get("timing", {}).get("p95_ms"),
                           "teacher": teacher.get("timing", {}).get("p95_ms"), "audited": ccd is not None,
                           "poses": len(ccd["pose_intersections_frames"]) if ccd is not None else None,
                           "paths": len(ccd["unsafe_committed_frame_segments"]) if ccd is not None else None,
                           "robot_paths": len(robot["unsafe_frame_paths"]) if robot is not None else None,
                           "jitter": student.get("refinement_ccd", {}).get("ordinary_to_traced_final_rmse_mm"),
                           "direction": None, "basis": "suite",
                           "checkpoint": int(checkpoint) if checkpoint else None,
                           "final_reference_rmse_mm": student.get("free_final_rmse_mm"),
                           "previous_final_reference_rmse_mm": previous_rmse, "previous_video": previous_video,
                           "settling_mm": settling.get("20", {}).get("settling", {}).get("rms_mm"),
                           "video": f"/media/{key}?run={version}&basis=suite{comparison}"
                           if (folder / "gt_pred.gif").is_file() and (folder / "gt_pred.mp4").is_file() else None})
            continue
        options = [("multi", run / "stability" / "multi" / "evaluation" / key),
                   ("stability", run / "stability" / "evaluation" / key), ("full", run / "full" / "evaluation" / key)]
        basis, folder = next(((basis, path) for basis, path in options if (path / "repeatability.json").is_file()
                              and (path / "gt_pred.gif").is_file()), ("pilot", run / "evaluation" / key))
        record = read_json(folder / "repeatability.json") or {}
        methods = record.get("methods", {})
        student, teacher = (methods.get(method, {}) for method in ("student", "teacher10"))
        scenes.append({"name": name, "student": student.get("p95_ms"), "teacher": teacher.get("p95_ms"),
                       "poses": student.get("self_pose_max"), "paths": student.get("self_path_max"),
                       "robot_paths": student.get("robot_path_max"),
                       "jitter": student.get("final_rmse_pair_max_mm"), "direction": student.get("final_angle_pair_max_deg"),
                       "basis": basis, "audited": bool(record),
                       "video": (f"/media/{key}?run={ROBOT_VERSION}&basis={basis}"
                                 if (folder / "gt_pred.gif").is_file() else None)})
    if stabilizing:
        data_file = run / "stability" / ("data-draped" if multi else "data-repaired") / "dataset.json"
    else:
        data_file = run / "dataset.json"
    dataset = (read_json(data_file) or {}).get("episodes", [])
    prepared = len(dataset) or len(list((run / "episodes").glob("*.npz")))
    train_count = sum(row["split"] == "train" for row in dataset)
    validation_count = len(dataset) - train_count
    if scratch:
        config = read_json(run / "config.json") or {}
        train_count, validation_count = config.get("training", 0), config.get("validation", 0)
        if version == REFINEMENT_VERSION and not config:
            references = (read_json(run / "references/manifest.json") or {}).get("config", {})
            train_count = len(references.get("training", []))
            validation_count = len(references.get("selection", [])) + len(references.get("confirmation", []))
        if version == ROBOT_SCRATCH_VERSION:
            expansion = read_json(run / "robot-expansion.json") or {}
            train_count += expansion.get("episodes", 0)
        prepared = train_count + validation_count
    phases = {"reproducibility": "동일 입력 재현성 진단 중", "data": "MuJoCo 학습 데이터 준비 중", "training": "무증류 학습 중", "validation": "검증 장면 재생 중",
              "evaluation": "보류 장면 반복 평가 중", "rendering": "비교 GIF 생성 중", "complete": "학습·평가 완료",
              "error": "실행 오류 확인 중", "cancelled": "사용자 요청으로 학습 중지"}
    if version in (JOINT_VERSION, ROBOT_SCRATCH_VERSION):
        phases["training"] = "물리 타깃 학습 중"
    if version == REFINEMENT_VERSION:
        phases["data"] = "재현성·독립 물리 기준 검사 중"
    phase = phases.get(status.get("phase"), phases["data"])
    if status.get("phase") in ("training", "validation"):
        phase = f"{tag} · {phase}"
    if suite_active and status.get("phase") in ("evaluation", "rendering", "complete"):
        count = len(scenes)
        timed = sum(scene["student"] is not None for scene in scenes)
        audited = sum(scene["audited"] for scene in scenes)
        rendered = sum(bool(scene["video"]) for scene in scenes)
        phase = f"전체 테스트 · 속도 {timed}/{count} · IPC {audited}/{count} · GIF {rendered}/{count}"
    rmse = ((read_json(run / "rmse-validation" / "summary.json") or {}).get("cases")
            if version in PHYSICAL_VALIDATION_VERSIONS else None)
    if version == REFINEMENT_VERSION and not rmse:
        before = (read_json(run / "validation/baseline/summary.json") or {}).get("cases", {})
        rmse = {name: {"methods": {"before": row, "line": None}} for name, row in before.items()} or None
    activity = [line.partition(" · 누적 손실 ")[0] for line in status.get("activity", [])]
    refinement = None
    if version == REFINEMENT_VERSION:
        replay = read_json(run / "reproducibility.json") or {}
        trials = {}
        for path in run.glob("*-lr*/validation.json"):
            trials[path.parent.name] = read_json(path) or {}
        previews = [{"trial": path.parent.name, "case": path.stem,
                     "url": f"/refinement-preview?trial={path.parent.name}&case={path.stem}"}
                    for path in sorted((run / "validation").glob("*/*.gif")) if not path.name.endswith(".tmp.gif")]
        timings = {path.stem: read_json(path) for path in (run / "timings").glob("[AB]*-lr*.json")}
        refinement = {"replays": replay, "runtime": read_json(run / "runtime-check.json"), "trials": trials,
                      "previews": previews, "timings": timings, "resume": read_json(run / "resume-check.json")}
    return {"version": version, "phase": phase, "rmse": rmse, "refinement": refinement,
            "errors": [status["error"]] if status.get("error") else [], "report": f"/report?run={version}",
            "log": activity + [f"{p['step']:,} 업데이트 · 전체 평균 손실 {p['average_loss']:.5g}" for p in points[-4:]],
            "robot": {"total": max(1, status.get("total", 15000)), "latest": points[-1] if points else None,
                      "checkpoint": points[-1]["step"] if history and stabilizing else status.get("checkpoint"),
                      "updated": updated.isoformat() if updated else None,
                      "fresh": bool(updated and status.get("phase") != "cancelled"
                                    and (datetime.now(timezone.utc) - updated).total_seconds() < 120),
                      "points": points[-80:], "variant": variant, "prepared": prepared, "train": train_count,
                      "validation": validation_count, "parameters": status.get("parameters", 29142),
                      "recent": recent if stabilizing or scratch else None, "history": history,
                      "seen_episodes": (len({window["episode"] for row in trace for window in row.get("windows", [])
                                             if isinstance(window, dict) and "episode" in window})
                                        if version == REFINEMENT_VERSION else 0)}, "scenes": scenes}


def training_stage(path, name, total):
    lines = tail(path / "train.log")
    report = read_json(path / "training.json") or {}
    epochs = [{"epoch": int(m[1]), "horizon": int(m[3]), "loss": float(m[4]), "seconds": float(m[5])}
              for line in lines if (m := EPOCH_LINE.match(line))]
    validation = []
    for row in report.get("validation", []):
        cases = list(row["cases"].values())
        validation.append({"epoch": row["epoch"], "unsafe": sum(x["unsafe_paths"] for x in cases),
                           "clean": sum(x["unsafe_paths"] == 0 for x in cases),
                           "count": len(cases), "rmse": sum(x["rmse_mm"] for x in cases) / len(cases)})
    ready = bool(validation and validation[-1]["epoch"] == total)
    error = next((line[:220] for line in reversed(lines)
                  if re.match(r"^(RuntimeError|ValueError|FileNotFoundError|AssertionError):", line)), None)
    return {"name": name, "total": total, "epochs": epochs, "validation": validation,
            "selected": report.get("selected_epoch"), "baseline": report.get("baseline"), "elapsed": report.get("seconds"),
            "ready": ready, "started": bool(lines), "error": error}


def video_path(run, key):
    if key.startswith("robot-"):
        return ROOT / "docs" / "assets" / f"{run.name}-{key}.gif"
    return run / "trained" / "evaluation" / key / "gt_before_after.gif"


def dashboard_state(run):
    stages = [training_stage(run / key, name, total) for key, name, total in
              (("trained", "교사 궤적 증류", 12), ("energy", "NeDO 증분 포텐셜 학습", 4))]
    evaluation = run / "trained" / "evaluation"
    timing_log = tail(evaluation.parent / "timing.log")
    audit_log = tail(evaluation.parent / "audit.log")
    rows = []
    for key, title in CASES.items():
        path = evaluation / key
        result = read_json(path / "metrics.json")
        timing = result or read_json(path / "timing.json")
        before, after = (timing["methods"][method]["timing"]["p95_ms"] if timing else None
                         for method in ("teacher10", "student"))
        tracks = result["methods"] if result else {}
        ccd = tracks.get("student", {}).get("ccd", {})
        jitter = result["jitter"]["methods"]["student"]["by_cutoff_hz"]["20"] if result else {}
        rows.append({"name": title, "vertices": timing["vertices"] if timing else None,
                     "teacher": before, "student": after,
                     "paths": len(ccd["unsafe_committed_frame_segments"]) if ccd else None,
                     "poses": len(ccd["pose_intersections_frames"]) if ccd else None,
                     "jitter": jitter.get("settling", {}).get("rms_mm"),
                     "clean": tracks.get("student", {}).get("meets_self_collision_goal"),
                     "video": f"/media/{key}" if video_path(run, key).is_file() else None})
    selection = read_json(run / "selection.json")
    timed = sum(x["student"] is not None for x in rows)
    audited = sum(x["paths"] is not None for x in rows)
    rendered = sum(x["video"] is not None for x in rows)
    errors = [stage["error"] for stage in stages if stage["error"]]
    for label, lines in (("속도 평가", timing_log), ("자기교차 검사", audit_log)):
        if any("Traceback (most recent call last)" in line for line in lines):
            errors.append(f"{label} · {lines[-1][:200]}")
    if errors:
        phase = "오류 확인 중"
    elif rendered == len(CASES):
        phase = "평가 및 영상 완료"
    elif audited == len(CASES):
        phase = "비교 영상 생성 중"
    elif audit_log:
        phase = "연속 경로 자기교차 검사 중"
    elif timing_log or selection:
        phase = "보류 장면 속도 평가 중"
    else:
        phase = next((s["name"] for s in reversed(stages) if s["started"]), "학습 대기")
    activity = []
    for stage in stages:
        activity.extend(f"{stage['name']} · epoch {e['epoch']}/{stage['total']} · loss {e['loss']:.5f}"
                        for e in stage["epochs"][-3:])
    for line in timing_log:
        if (m := TIMING_LINE.match(line)) and m[1] in CASES:
            activity.append(f"{CASES[m[1]]} · 속도 계측 완료")
    for line in audit_log:
        if (m := TIMING_LINE.match(line)) and m[1] in CASES:
            activity.append(f"{CASES[m[1]]} · IPC 검사 완료")
    return {"version": run.name, "phase": phase, "training": stages, "scenes": rows, "selection": selection,
            "counts": {"timed": timed, "audited": audited, "rendered": rendered, "total": len(CASES)},
            "log": activity[-9:], "errors": errors, "time": datetime.now(timezone.utc).isoformat(),
            "report": "/report" if (ROOT / "docs" / f"nedo-{run.name}-five-updates.md").is_file() else None}


def find_transcript(codex_home, thread):
    return next((codex_home / "sessions").rglob(f"*{thread}.jsonl"), None)


def find_codex():
    native = shutil.which("codex.exe")
    if native:
        return Path(native)
    npm = Path(os.environ.get("APPDATA", "")) / "npm" / "node_modules" / "@openai" / "codex"
    return next(npm.glob("node_modules/@openai/codex-win32-*/vendor/*/bin/codex.exe"), None)


class ThreadBridge:
    def __init__(self, thread, transcript, executable, pending_path):
        self.thread, self.transcript, self.executable = thread, transcript, executable
        self.pending_path = pending_path
        self.lock = Lock()
        self.messages = deque(maxlen=30)
        saved = read_json(pending_path) or {}
        self.pending = deque(saved.get("pending", []) if saved.get("thread") == thread else [], maxlen=20)
        self.offset = 0

    def persist(self):
        temp = self.pending_path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps({"thread": self.thread, "pending": list(self.pending)}, ensure_ascii=False),
                            encoding="utf-8")
            temp.replace(self.pending_path)
        except OSError:
            return

    def snapshot(self):
        with self.lock:
            if self.transcript:
                self.refresh()
            seen = [m for m in self.messages if m["role"] == "user"]
            pending = [m for m in self.pending if not any(
                incoming["text"] == m["text"] and incoming["time"] and
                datetime.fromisoformat(incoming["time"]) >= datetime.fromisoformat(m["time"])
                for incoming in seen)]
            if len(pending) != len(self.pending):
                self.pending = deque(pending, maxlen=20)
                self.persist()
            return {"connected": bool(self.transcript and self.executable), "messages": list(self.messages),
                    "pending": pending}

    def refresh(self):
        try:
            with self.transcript.open("rb") as handle:
                size = handle.seek(0, 2)
                if size < self.offset:
                    self.offset = 0
                    self.messages.clear()
                if size == self.offset:
                    return
                if self.offset == 0 and size > 4_000_000:
                    handle.seek(size - 4_000_000)
                    handle.readline()
                else:
                    handle.seek(self.offset)
                for line in iter(handle.readline, b""):
                    if not line.endswith(b"\n"):
                        break
                    self.offset = handle.tell()
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    item = row.get("payload", {})
                    role, phase = item.get("role"), item.get("phase")
                    if row.get("type") != "response_item" or item.get("type") != "message":
                        continue
                    if not (role == "user" or role == "assistant" and phase in ("commentary", "final_answer")):
                        continue
                    text = "\n".join(c["text"] for c in item.get("content", [])
                                     if c.get("type") in ("input_text", "output_text")).strip()
                    if not text or text.startswith(("<environment_context>", "::browser-complete")):
                        continue
                    self.messages.append({"id": item.get("id") or self.offset, "role": role,
                                          "phase": phase, "text": text[:4500], "time": row.get("timestamp")})
        except OSError:
            return

    def send(self, text):
        if not self.executable or not self.transcript:
            raise RuntimeError("Codex 세션 연결을 확인할 수 없습니다.")
        response = subprocess.run([str(self.executable), "queue", "--thread", self.thread, f"--message={text}"],
                                  cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=20,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if response.returncode != 0:
            raise RuntimeError("Codex가 메시지를 대기열에 넣지 못했습니다.")
        with self.lock:
            item = {"id": secrets.token_hex(8), "text": text,
                    "time": datetime.now(timezone.utc).isoformat(), "role": "user"}
            self.pending.append(item)
            self.persist()
        return item


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, _format, *_args):
        pass

    def send_body(self, status, content, media_type):
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(content)

    def response(self, status, obj):
        self.send_body(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def private(self):
        return self.headers.get("Host") in self.server.hosts

    def do_GET(self):
        if not self.private():
            return self.response(403, {"error": "로컬 주소로 접속하세요."})
        request = urlsplit(self.path)
        path = request.path
        query = parse_qs(request.query)
        run = query.get("run", [None])[0]
        if run is None:
            run = next((v for v, folder in reversed(list(CURRICULUM_RUNS.items()))
                        if (folder / "status.json").is_file()), None)
        if ROBOT_RUN.is_dir() and (run is None or run in RETIRED_VERSIONS):
            run = ROBOT_VERSION
        if run == ROBOT_VERSION and (REFINEMENT_RUN / "status.json").is_file():
            run = REFINEMENT_VERSION
        use_native_robot = bool(self.server.robot_full_run and (run == NATIVE_ROBOT_VERSION or
                                run is None and (self.server.robot_full_run / "robot-data.json").is_file()))
        local_version = run if run in LOCAL_TRAINING else next(
            (version for version, folder in LOCAL_TRAINING.items()
             if not use_native_robot and run is None and (folder / "status.json").is_file()), None)
        use_scratch = local_version is not None
        use_robot = run == ROBOT_VERSION or run is None and ROBOT_RUN.is_dir() and not use_scratch
        use_official = bool(self.server.official_run and not (use_robot or use_scratch) and (run is None or run == OFFICIAL_VERSION))
        if path == "/api/state":
            state = (curriculum_state(CURRICULUM_RUNS[run], read_json, tail, run) if run in CURRICULUM_RUNS else
                     official_state(self.server.robot_full_run, self.server.robot_full_log, NATIVE_ROBOT_VERSION)
                     if use_native_robot else robot_training_state(LOCAL_TRAINING[local_version], local_version) if use_scratch else
                     robot_training_state(ROBOT_RUN) if use_robot else
                     official_state(self.server.official_run, self.server.official_log) if use_official else
                     dashboard_state(self.server.run))
            available = [self.server.run.name] + ([OFFICIAL_VERSION] if self.server.official_run else [])
            available.extend(v for v, folder in CURRICULUM_RUNS.items() if (folder / "status.json").is_file())
            if ROBOT_RUN.is_dir():
                available.append(ROBOT_VERSION)
            available.extend(version for version, folder in reversed(list(LOCAL_TRAINING.items()))
                             if version not in RETIRED_VERSIONS and (folder / "status.json").is_file())
            if self.server.robot_full_run is not None and NATIVE_ROBOT_VERSION not in RETIRED_VERSIONS:
                available.append(NATIVE_ROBOT_VERSION)
            if run not in CURRICULUM_RUNS and not (use_native_robot or use_official or use_robot or use_scratch) and state["report"]:
                state["report"] = f"/report?run={self.server.run.name}"
            return self.response(200, state | {"available": available})
        if path == "/api/chat":
            data = self.server.bridge.snapshot()
            return self.response(200, data | {"token": self.server.token})
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/style.css": ("style.css", "text/css; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                  "/fonts/PretendardVariable.woff2": ("fonts/PretendardVariable.woff2", "font/woff2")}
        if path in static:
            filename, kind = static[path]
            return self.send_body(200, (BASE / filename).read_bytes(), kind)
        if path == "/refinement-preview":
            trial, case = query.get("trial", [""])[0], query.get("case", [""])[0]
            config = (read_json(REFINEMENT_RUN / "references/manifest.json") or {}).get("config", {})
            if re.fullmatch(r"[A-Z]+-lr[0-9e.-]+-\d{4}", trial) and case in config.get("selection", []) + config.get("confirmation", []):
                video = REFINEMENT_RUN / "validation" / trial / f"{case}.gif"
                if video.is_file():
                    return self.send_body(200, video.read_bytes(), "image/gif")
            return self.response(404, {"error": "비교 GIF가 아직 준비되지 않았습니다."})
        key = path.removeprefix("/media/")
        if run in LOCAL_TRAINING and key in SCRATCH_CASES:
            folder = LOCAL_TRAINING[run] / "evaluation"
            checkpoint = query.get("checkpoint", [None])[0]
            if checkpoint is not None:
                if run not in PHYSICAL_VALIDATION_VERSIONS or not re.fullmatch(r"\d{4,}", checkpoint):
                    return self.response(404, {"error": "요청한 체크포인트가 없습니다."})
                folder /= f"checkpoint-{checkpoint}"
            video = folder / key / "gt_pred.gif"
            if video.is_file():
                return self.send_body(200, video.read_bytes(), "image/gif")
        if run == ROBOT_VERSION and (key == NECK_LIFT or key in ROBOT_SUITE_CASES):
            basis = query.get("basis", ["pilot"])[0]
            base = (ROBOT_RUN / "stability" / "multi" if basis == "multi" else
                    ROBOT_RUN / basis if basis in ("full", "stability") else ROBOT_RUN)
            directory = ROBOT_RUN / "stability" / "full-suite" if basis == "suite" else base / "evaluation"
            if key == NECK_LIFT and basis == "suite":
                directory = ROBOT_RUN / "stability" / "tshirt-neck-lift-final"
            video = directory / key / "gt_pred.gif"
            if video.is_file():
                return self.send_body(200, video.read_bytes(), "image/gif")
        if path.startswith("/media/") and key in CASES:
            path = video_path(self.server.run, key)
            if path.is_file():
                return self.send_body(200, path.read_bytes(), "image/gif")
        if path == "/report":
            robot_report = next((name for name in ("line-v0.14c-full-suite.md", "line-v0.14c-stability.md",
                                                    "line-v0.14c.md", "line-v0.14c-training-guide.md")
                                 if (ROOT / "docs" / name).is_file()), "line-v0.14c-training-guide.md")
            filename = (f"line-{run.lower()}.md" if run in CURRICULUM_RUNS else
                        "line-v0.14c-refinement.md" if local_version == REFINEMENT_VERSION else
                        "line-v0.16b.md" if use_native_robot else
                        "line-v0.16b-pilot.md" if local_version == ROBOT_SCRATCH_VERSION else
                        "line-v0.16.md" if local_version == JOINT_VERSION else
                        "line-v0.15b.md" if local_version == EXTENDED_VERSION else "line-v0.15a.md" if use_scratch else
                        robot_report if use_robot else "line-v0.14b.md" if use_official else
                        f"nedo-{self.server.run.name}-five-updates.md")
            report = ROOT / "docs" / filename
            if report.is_file():
                return self.send_body(200, report.read_bytes(), "text/plain; charset=utf-8")
        return self.response(404, {"error": "요청한 항목이 없습니다."})

    def do_POST(self):
        if (not self.private() or self.headers.get("Origin") not in self.server.origins or
                not secrets.compare_digest(self.headers.get("X-Dashboard-Token", ""), self.server.token)):
            return self.response(403, {"error": "대시보드에서 메시지를 보내세요."})
        if self.path != "/api/chat":
            return self.response(404, {"error": "요청한 항목이 없습니다."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16_384:
                raise ValueError()
            text = json.loads(self.rfile.read(length))["message"].strip()
            if not 0 < len(text) <= 3000 or "\0" in text:
                raise ValueError()
        except (ValueError, KeyError, AttributeError, TypeError):
            return self.response(400, {"error": "1–3,000자의 메시지를 입력하세요."})
        try:
            return self.response(202, self.server.bridge.send(text))
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            return self.response(502, {"error": "Codex 대기열 응답을 확인하지 못했습니다. 세션 상태를 확인하세요."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5184)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--official-run", type=Path, help="Directory containing the v0.14B train.jsonl and weights")
    parser.add_argument("--official-log", type=Path, help="Combined v0.14B stdout and stderr log")
    parser.add_argument("--robot-full-run", type=Path, help="Native 500,000-update LiNE run with Panda control data")
    parser.add_argument("--robot-full-log", type=Path, help="Combined log for the native Panda run")
    parser.add_argument("--thread", default=os.environ.get("CODEX_THREAD_ID"))
    args = parser.parse_args()
    thread = str(UUID(args.thread)) if args.thread else None
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    transcript = find_transcript(home, thread) if thread else None
    server = DashboardServer(("127.0.0.1", args.port), Handler)
    server.run = args.run.resolve()
    server.official_run = args.official_run.resolve() if args.official_run else None
    server.official_log = ((args.official_log or server.official_run / "train.log").resolve()
                           if server.official_run else None)
    server.robot_full_run = args.robot_full_run.resolve() if args.robot_full_run else None
    server.robot_full_log = ((args.robot_full_log or server.robot_full_run / "train.log").resolve()
                             if server.robot_full_run else None)
    server.hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
    server.origins = {"http://" + host for host in server.hosts}
    server.token = secrets.token_urlsafe(24)
    server.bridge = ThreadBridge(thread, transcript, find_codex(), server.run / "dashboard-pending.json")
    print(f"Dashboard ready at http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
