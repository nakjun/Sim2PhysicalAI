"""Publish compact refinement evidence without checking trained weights into Git."""

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/line-v014c-refinement"


def main():
    source = ROOT / "outputs/line-v014c/stability/multi/selected.pt"
    dataset = ROOT / "outputs/line-v014c/stability/data-draped/dataset.json"
    report = {"source_sha256": sha256(source.read_bytes()).hexdigest(),
              "dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
              "calls_per_step": 5, "parameters": 29142, "adopted": False}
    for key, name in {"reproducibility": "reproducibility.json", "runtime_checks": "runtime-check.json",
                      "configuration": "config.json", "reference": "references/manifest.json",
                      "search": "search.json", "before_short_replay": "repro-before/summary.json",
                      "resume_check": "resume-check.json"}.items():
        path = RUN / name
        if path.is_file():
            report[key] = json.loads(path.read_text(encoding="utf-8"))
    report["inputs"] = {}
    for row in json.loads(dataset.read_text())["episodes"]:
        if row["name"] in report.get("reproducibility", {}):
            report["inputs"][row["name"]] = {field: sha256((dataset.parent / row[field]).read_bytes()).hexdigest()
                                             for field in ("episode", "colliders")}
    log = RUN / "train.jsonl"
    trials = {}
    if log.is_file():
        for line in log.read_text().splitlines():
            row = json.loads(line)
            entry = trials.setdefault(row["variant"], {"updates": 0, "episodes": set(), "rejected": 0, "windows": 0,
                                                     "robot_contact_windows": 0, "self_contact_windows": 0,
                                                     "shape_target_frames": 0, "sampler_kinds": {}, "peak_gradient_norm": 0.})
            entry["updates"] = row["step"]
            entry["mean_loss"] = row["cumulative_loss"] / row["step"]
            entry["rejected"] += row["rejected"]
            entry["windows"] += len(row["windows"])
            entry["episodes"].update(window["episode"] for window in row["windows"])
            entry["peak_gradient_norm"] = max(entry["peak_gradient_norm"], row["gradient_norm"])
            for window in row["windows"]:
                entry["robot_contact_windows"] += window["terms"][1] > 1e-8
                entry["self_contact_windows"] += window["terms"][2] > 1e-8
                entry["shape_target_frames"] += window.get("shape_target_frames", 0)
                kind = window["kind"]
                entry["sampler_kinds"][kind] = entry["sampler_kinds"].get(kind, 0) + 1
        for entry in trials.values():
            entry["episodes"] = sorted(entry["episodes"])
    report["training"] = trials
    report["coverage"] = {str(path.relative_to(RUN)): json.loads(path.read_text())
                          for path in RUN.glob("*-lr*/coverage-*.json")}
    report["timings"] = {path.stem: json.loads(path.read_text()) for path in (RUN / "timings").glob("[AB]*-lr*.json")}
    report["checkpoint_sha256"] = {str(path.relative_to(RUN)): sha256(path.read_bytes()).hexdigest()
                                   for path in [RUN / "initial.pt", *RUN.glob("*-lr*/step-*.pt")] if path.is_file()}
    report["reference_sha256"] = {path.name: sha256(path.read_bytes()).hexdigest()
                                  for path in (RUN / "references").glob("*.npz") if not path.name.endswith(".tmp.npz")}
    destination = ROOT / "docs/benchmarks/line-v0.14c-refinement.json"
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if "search" in report:
        search = report["search"]
        content = ["## 기록된 A/B 대조 결과", "", "- RMSE는 검증된 VBD 구간만 포함한다. 자기·로봇 교차 수는 전체 궤적의 위험 프레임 구간 수다.",
                   "- 아래 결과만으로 새 모델을 채택하지 않았다. 최종 자세 기준이 검증되지 않은 장면은 최종 RMSE 개선으로 판정하지 않는다.", "",
                   "| 조건 | 업데이트 | 장면 | 유효 구간 RMSE (mm) | 자기교차 경로 | 로봇 교차 경로 |",
                   "| --- | ---: | --- | ---: | ---: | ---: |"]
        def add_rows(label, step, cases):
            for name, case in cases.items():
                scene = "매달기" if name.startswith("hang") else "인계" if name.startswith("handoff") else "연속 접기"
                rmse = "—" if case["audited_rmse_mm"] is None else f"{case['audited_rmse_mm']:.3f}"
                content.append(f"| {label} | {step} | {scene} | {rmse} | {case['self_paths']} | {case['robot_paths']} |")
        add_rows("v0.14C · 재현성 수정", 0, search["baseline"])
        for name, checkpoints in search["trials"].items():
            for step, checkpoint in checkpoints.items():
                add_rows(name, step, checkpoint["cases"])
        content += ["", "- 연장 판단은 장면별로 한다. 한 장면의 개선으로 다른 장면의 회귀를 상쇄하지 않는다."]
        for trial, timing in report["timings"].items():
            content += ["", f"### 스텝 p95 · {trial}", "",
                        "- 학습·기준 생성·복원 검사·영상 생성을 종료한 뒤 60스텝 워밍업과 전체 궤적 3회 계측을 수행했다. 모델 로드·초기 커널 준비는 별도다. 표는 각 재생 p95의 중앙값이며, 재생별 수치와 전체 시간은 원자료에 있다.",
                        "- 동일 입력·FP32 highest·Warp 1.18.0이다. NeDO는 10회 + DAT, LiNE는 5회이며 준비·접촉 질의·gradient·신경망·상태 확정 비용을 포함한다. 영상 저장과 오프라인 IPC 검사는 계측에서 제외한다.", "",
                        "| 장면 | v0.14C 재현성 수정 (ms) | B 후보 (ms) | NeDO 10회 (ms) | B / NeDO |",
                        "| --- | ---: | ---: | ---: | ---: |"]
            for name, methods in timing["cases"].items():
                scene = "매달기" if name.startswith("hang") else "인계" if name.startswith("handoff") else "연속 접기"
                before, line, nedo = (methods[key]["p95_ms"] for key in ("before", "line", "nedo10"))
                content.append(f"| {scene} | {before:.2f} | {line:.2f} | {nedo:.2f} | {line/nedo:.3f} |")
            content += ["", "- 세 선정용 사각 천 장면의 속도다. 의복·최대 해상도 결과로 일반화하지 않으며, 이 표가 충돌·형상 품질 통과를 의미하지 않는다."]
            ratios = [methods["line"]["p95_ms"] / methods["nedo10"]["p95_ms"] for methods in timing["cases"].values()]
            slow = sum(methods["line"]["p95_ms"] > methods["before"]["p95_ms"] for methods in timing["cases"].values())
            if ratios:
                content += [f"- NeDO 대비 p95 감소는 **{100*(1-max(ratios)):.1f}–{100*(1-min(ratios)):.1f}%**다. 재현성 수정 v0.14C보다 느린 장면은 **{slow}/{len(ratios)}개**다."]
        doc = ROOT / "docs/line-v0.14c-refinement.md"
        text = doc.read_text(encoding="utf-8").split("<!-- refinement-results:start -->")[0].rstrip()
        doc.write_text(text + "\n\n<!-- refinement-results:start -->\n" + "\n".join(content) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
