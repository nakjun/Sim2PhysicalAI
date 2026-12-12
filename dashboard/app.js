const byId = id => document.getElementById(id);
const make = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
};
const n = new Intl.NumberFormat("ko-KR");
const compactNumber = new Intl.NumberFormat("ko-KR", {maximumSignificantDigits: 4});
const axisNumber = new Intl.NumberFormat("ko-KR", {notation: "compact", maximumSignificantDigits: 3});
const clock = new Intl.DateTimeFormat("ko-KR", {
  timeZone: "Asia/Seoul", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
});
const fmt = (value, digits = 2, suffix = "") => value == null ? "—" : `${value.toFixed(digits)}${suffix}`;
let token = "";
let connected = false;
let sending = false;
let displayed = "";
const route = new URLSearchParams(location.search);
const runQuery = route.has("run") ? `?${new URLSearchParams({run: route.get("run")})}` : "";

async function get(path, options) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "연결에 실패했습니다.");
  return body;
}

function progress(stage) {
  const last = stage.epochs.at(-1);
  const info = make("div", undefined, "stage-top");
  info.append(make("strong", stage.name), make("span", `${last?.epoch || 0} / ${stage.total} epoch`));
  const bar = make("progress");
  bar.max = stage.total;
  bar.value = last?.epoch || 0;
  bar.setAttribute("aria-label", stage.name);
  const status = stage.ready ? `학습 완료 · 선택 epoch ${stage.selected}`
    : last ? `${last.horizon}스텝 전개 · loss ${fmt(last.loss, 5)}` : stage.started ? "기준 검증 실행 중" : "대기";
  const element = make("div", undefined, "stage");
  element.append(info, bar, make("small", status));
  return element;
}

function officialProgress(data) {
  const step = data.latest?.step ?? 0;
  const progress = make("progress");
  progress.max = data.total;
  progress.value = step;
  progress.setAttribute("aria-label", "무증류 학습 진행률");
  const top = make("div", undefined, "stage-top");
  const stageName = data.history ? "마지막 학습 기록" : "무증류 학습";
  top.append(make("strong", data.variant ? `${stageName} · ${data.variant}` : "무증류 물리 학습"),
    make("span", `${n.format(step)} / ${n.format(data.total)} 스텝 · ${(100 * step / data.total).toFixed(2)}%`));
  const checkpoint = data.checkpoint == null ? "저장된 체크포인트 없음" : `복구 지점 ${n.format(data.checkpoint)}스텝`;
  const backup = data.backup == null ? "" : ` · 이전 저장본 ${n.format(data.backup)}스텝`;
  const batch = data.latest?.accepted == null ? "" : ` · 최근 유효 학습 샘플 ${data.latest.accepted}/${data.batch_size}`;
  const scale = data.latest?.contact_scale == null ? "" : ` · 접촉 강성 배율 ${fmt(data.latest.contact_scale, 3)}`;
  const displayedLoss = data.variant || data.logged_average ? data.latest?.average_loss : data.latest?.loss;
  const loss = displayedLoss == null ? "—" : compactNumber.format(displayedLoss);
  const node = make("div", undefined, "stage official-stage");
  const lossLabel = data.stage_average ? "단계 평균 손실" : data.logged_average ? "기록 평균 손실" : data.variant ? "전체 평균 손실" : "최근 손실";
  node.append(top, progress, make("small", `${lossLabel} ${loss} · ${checkpoint}${backup}${batch}${scale}`));
  if (data.recent) {
    const recent = data.recent;
    const sampleLabel = data.logged_average ? "기록 배치 샘플" : "학습 창";
    node.append(make("small", `최근 ${recent.count}개 중앙값 ${compactNumber.format(recent.median)} · p95 ${compactNumber.format(recent.p95)} · ${sampleLabel} 제외 ${recent.rejected}개`));
  }
  return node;
}

function plotLoss(history, average = false) {
  const points = history.map(point => ({step: point.step, loss: average ? point.average_loss : point.loss}))
    .filter(point => Number.isFinite(point.loss));
  const chart = byId("chart");
  if (!points.length) return chart.replaceChildren(make("p", "첫 손실 기록 대기 중"));
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const w = Math.max(240, chart.clientWidth);
  const scale = value => average ? value : Math.sign(value) * Math.log10(1 + Math.abs(value));
  const values = points.map(point => scale(point.loss));
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const padding = Math.max((maximum - minimum) * .08, Math.abs(maximum) * .002, 1e-9);
  const lo = average ? minimum - padding : Math.min(0, minimum);
  const hi = average ? maximum + padding : Math.max(0, maximum);
  const first = points[0].step;
  const last = points.at(-1).step;
  const x = step => 57 + (w - 70) * (step - first) / Math.max(1, last - first);
  const y = value => 82 - (value - lo) * 66 / (hi - lo || 1);
  svg.setAttribute("viewBox", `0 0 ${w} 110`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `${average ? "전체 평균" : "최근"} 학습 손실 추이, ${n.format(first)}~${n.format(last)}스텝`);
  const draw = (tag, attrs, content) => {
    const element = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, value));
    if (content !== undefined) element.textContent = content;
    svg.append(element);
  };
  for (const v of new Set([lo, (lo + hi) / 2, hi])) {
    draw("line", {x1: 57, x2: w - 13, y1: y(v), y2: y(v), class: "grid"});
    draw("text", {x: 48, y: y(v) + 4, "text-anchor": "end"},
      axisNumber.format(average ? v : Math.sign(v) * (10 ** Math.abs(v) - 1)));
  }
  draw("polyline", {points: points.map((point, i) => `${x(point.step)},${y(values[i])}`).join(" ")});
  draw("circle", {cx: x(last), cy: y(values.at(-1)), r: 3});
  draw("text", {x: 57, y: 105}, n.format(first));
  if (last !== first) draw("text", {x: w - 13, y: 105, "text-anchor": "end"}, n.format(last));
  chart.replaceChildren(svg);
}

function plot(stages) {
  const points = [];
  const baseline = stages[0].baseline;
  if (baseline) points.push(["학습 전", Object.values(baseline).reduce((a, row) => a + row.unsafe_paths, 0)]);
  for (const [index, stage] of stages.entries()) {
    for (const row of stage.validation) points.push([`${index ? "물리" : "증류"} ${row.epoch}`, row.unsafe]);
  }
  if (!points.length) return byId("chart").replaceChildren(make("p", "첫 검증 결과 대기 중"));
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const width = Math.max(275, byId("chart").clientWidth);
  const mx = Math.ceil(Math.max(1, ...points.map(p => p[1])) / 100) * 100;
  svg.setAttribute("viewBox", `0 0 ${width} 110`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", points.map(p => `${p[0]} ${p[1]}건`).join(", "));
  const draw = (tag, attributes, content) => {
    const element = document.createElementNS(ns, tag);
    for (const [key, val] of Object.entries(attributes)) element.setAttribute(key, val);
    if (content !== undefined) element.textContent = content;
    svg.append(element);
    return element;
  };
  const marks = points.map(([label, value], index) => ({
    label, value, x: 34 + index * (width - 68) / Math.max(1, points.length - 1), y: 85 - 65 * value / mx,
  }));
  for (const y of [20, 52, 85]) draw("line", {x1: 14, x2: width - 14, y1: y, y2: y, class: "grid"});
  draw("polyline", {points: marks.map(m => `${m.x},${m.y}`).join(" ")});
  for (const m of marks) {
    draw("circle", {cx: m.x, cy: m.y, r: 3.1});
    draw("text", {x: m.x, y: m.y - 7, "text-anchor": "middle", class: "value"}, n.format(m.value));
    draw("text", {x: m.x, y: 103, "text-anchor": "middle"}, m.label);
  }
  byId("chart").replaceChildren(svg);
}

function showValidation(data) {
  const panel = byId("validation-panel");
  panel.hidden = !data.curriculum;
  if (!data.curriculum) return;
  const curriculum = data.curriculum;
  const history = curriculum.validation_history || [];
  const select = byId("validation-checkpoint");
  const signature = `${data.version}:${history.map(item => item.step).join(",")}`;
  if (select.dataset.signature !== signature) {
    const previous = select.dataset.version === data.version ? select.value : "latest";
    const options = [make("option", "최신 완료 평가"), ...history.slice().reverse().map(item => {
      const option = make("option", `${n.format(item.step)} 업데이트`); option.value = String(item.step); return option;
    })];
    options[0].value = "latest";
    select.replaceChildren(...options);
    select.value = options.some(option => option.value === previous) ? previous : "latest";
    select.dataset.signature = signature; select.dataset.version = data.version;
  }
  select.onchange = () => showValidation(data);
  const result = select.value === "latest" ? curriculum.validation : history.find(item => String(item.step) === select.value);
  const names = {"hang-release-validation-00-01": "한 점 매달기·놓기", "handoff-validation-00-01": "양팔 인계", "sequential-fold-validation-00-01": "연속 접기"};
  const number = value => typeof value === "number" && Number.isFinite(value);
  const pair = (old, value, decimals = 2) => `${number(old) ? fmt(old, decimals) : "—"} → ${number(value) ? fmt(value, decimals) : "—"}`;
  const cell = (old, value, decimals = 2) => make("td", pair(old, value, decimals), number(old) && number(value) ? value > old ? "bad" : value < old ? "ok" : "" : "");
  const cases = Object.entries(result?.cases || {});
  const evaluating = curriculum.status.phase === "validation" ? ` · ${n.format(curriculum.status.step)}스텝 평가 진행 중` : "";
  byId("validation-status").textContent = cases.length
    ? `${n.format(result.step)} 업데이트 평가 · ${cases.length}장면 · ${result.adopted ? "채택" : "미채택"} · 기준 대비 회귀 ${result.regressions?.length || 0}항목${evaluating}`
    : `첫 검증은 ${curriculum.config?.first_validation || 250}업데이트, 이후 ${n.format(curriculum.config?.validation_interval || 250)}업데이트마다 평가합니다.${evaluating}`;
  byId("validation-comparison").replaceChildren(...cases.map(([name, item]) => {
    const old = curriculum.validation_baseline?.[name] || {};
    const delta = number(item.audited_rmse_mm) && number(old.audited_rmse_mm) && old.audited_rmse_mm > 0
      ? (item.audited_rmse_mm / old.audited_rmse_mm - 1) * 100 : null;
    const row = make("tr");
    row.append(make("td", names[name] || name), cell(old.audited_rmse_mm, item.audited_rmse_mm),
      make("td", delta === null ? "—" : `${delta > 0 ? "+" : ""}${fmt(delta, 1)}%`, delta > 0 ? "bad" : delta < 0 ? "ok" : ""),
      cell(old.self_paths, item.self_paths, 0), cell(old.robot_paths, item.robot_paths, 0),
      make("td", `${item.audited_frames ?? "—"} / ${item.reference_frames ?? "—"}`));
    return row;
  }));
  byId("validation-details").replaceChildren(...cases.map(([name, item]) => {
    const old = curriculum.validation_baseline?.[name] || {};
    const repeat = (item.repeatability || []).map(value => value.max_mm).filter(number);
    const row = make("tr");
    row.append(make("td", names[name] || name), make("td", repeat.length ? fmt(Math.max(...repeat), 3) : "—"),
      make("td", number(item.grasp_peak_mm) ? fmt(item.grasp_peak_mm, 3) : "—"),
      cell(old.jitter_acceleration_rms_m_s2, item.jitter_acceleration_rms_m_s2),
      make("td", item.final_reference_valid === true ? "유효" : item.final_reference_valid === false ? "무효 · 최종 자세 정확도 판단 제외" : "미확인"));
    return row;
  }));
  byId("validation-history").replaceChildren(...history.slice().reverse().flatMap(item => Object.entries(item.cases).map(([name, values]) => {
    const row = make("tr");
    row.append(make("td", n.format(item.step)), make("td", names[name] || name),
      make("td", number(values.audited_rmse_mm) ? fmt(values.audited_rmse_mm, 2) : "—"),
      make("td", values.self_paths ?? "—"), make("td", values.robot_paths ?? "—"));
    return row;
  })));
}

function showRun(data) {
  showValidation(data);
  const official = data.official;
  const robot = data.robot;
  const stream = robot || official;
  byId("curriculum-panel").hidden = !data.curriculum;
  const stopped = data.curriculum?.status.phase === "superseded";
  if (data.curriculum) {
    const curriculum = data.curriculum;
    byId("curriculum-title").textContent = `${data.version} · 3단계 누적 학습`;
    const policy = curriculum.status.stage_gate_policy === "diagnostic_only"
      ? `총 ${n.format(robot.total)}업데이트 · 중간 회귀는 기록하고 최종 채택은 별도 평가`
      : "단계별 검증 정책 확인 중";
    byId("curriculum-policy").textContent = stopped
      ? `${n.format(curriculum.status.step)}업데이트에서 중단 · 복구 체크포인트 보존`
      : policy;
    byId("curriculum-stages").replaceChildren(...curriculum.stages.map(stage => {
      const box = make("div", undefined, "stage");
      const top = make("div", undefined, "stage-top");
      top.append(make("strong", `${stage.id}. ${stage.name}`), make("span", `${n.format(stage.completed)} / ${n.format(stage.updates)}`));
      const bar = make("progress"); bar.max = stage.updates; bar.value = stage.completed;
      const mixLabel = curriculum.config?.supervised_local_slots ? "자체 두 번째 창 (낙하 25% 제외) 일반/자기/외부" : "일반/자기/외부";
      box.append(top, bar, make("small", `전개 ${stage.horizon}스텝 · ${mixLabel} ${stage.mix.map(x => Math.round(x * 100)).join("/")}%`));
      return box;
    }));
    byId("curriculum-detail").textContent = curriculum.status.activity?.at(-1) || "데이터 준비 중";
    const latest = robot.latest || {};
    const metrics = {"현재 단계 평균 loss": latest.average_loss, "자기접촉 활성 창 비율": latest.self_active_fraction,
      "로봇 접촉 활성 창 비율": latest.robot_active_fraction, "클리핑 전 gradient norm": latest.gradient_norm,
      "총 유효 학습 창": curriculum.status.windows, "총 미분 물리 스텝": curriculum.status.physics_steps,
      "실제 사용한 에피소드": curriculum.status.seen_episodes,
      "접촉 검사": curriculum.preflight?.passed ? "통과" : "진행 중"};
    if (curriculum.config?.from_scratch) {
      metrics["초기화"] = "LiNE-C · 적응형 중력 · 무작위 가중치";
      metrics["현재 학습률"] = curriculum.status.learning_rate?.toExponential(3) ?? "—";
      metrics["질량중심 손실 적용 누적 프레임"] = n.format(curriculum.status.flight_frames || 0);
    }
    if (curriculum.config?.supervised_local_slots) {
      metrics["자체 첫 번째 창"] = "유효 VBD 위치 목표 확보 · 학습 분할만 사용";
      metrics["최근 업데이트의 유효 위치 목표 프레임"] = curriculum.status.shape_frames;
      const labels = {physical:"물리",pose:"위치",motion:"이동",terminal:"마지막 유효 위치",self:"자기접촉",robot:"외부 접촉",stretch:"신장",acceleration:"가속도",flight:"자유 낙하 질량중심"};
      for (const [key,value] of Object.entries(curriculum.status.objective_means || {})) {
        metrics[`가중 loss · ${labels[key] || key}`] = value;
      }
    }
    if (curriculum.supervisor) {
      const phases = {watching: "완주 감시 중", recovering: "체크포인트 자동 복구 중", complete: `${n.format(robot.total)}업데이트·최종 검증 완료`, needs_attention: "복구 오류 확인 필요", stopped: "자동 복구 중지"};
      metrics["완주 관리"] = phases[curriculum.supervisor.phase] || curriculum.supervisor.phase;
      metrics["자동 재개 횟수"] = curriculum.supervisor.restart_count || 0;
    }
    if (curriculum.coverage?.counts?.public_garments) {
      const seen = curriculum.status.data_coverage || {};
      delete metrics["로봇 접촉 활성 창 비율"];
      Object.assign(metrics, {
        "외부 접촉 활성 창 비율 (인체 포함)": latest.robot_active_fraction,
        "원본/자체 창 비율": "매 업데이트 2개 / 2개 (50% / 50%)",
        "원본 / 자체 창 길이": `${latest.windows?.find(w => w.kind === "public")?.horizon ?? "—"} / ${latest.horizon ?? "—"} 물리 스텝`,
        "원본 의복 실제 사용": `${seen.garments || 0} / ${curriculum.coverage.counts.public_garments}`,
        "원본 동작 실제 사용": `${seen.motions || 0} / ${curriculum.coverage.counts.public_motions}`,
        "자체 원천 실제 사용": `${seen.local_sources || 0} / 27`,
        "원본 / 자체 유효 창": `${seen.public_windows || 0} / ${seen.local_windows || 0}`,
        "원본 동작 수 확인": "문서 56개 / 공개 파일 55개 · 공개 파일 전부 포함",
        "원본 창 제외 수": seen.public_rejected || 0,
      });
    }
    byId("curriculum-metrics").replaceChildren(...Object.entries(metrics).map(([key, value]) => {
      const row = make("tr"); row.append(make("td", key), make("td", typeof value === "number" ? fmt(value, 5) : value ?? "—")); return row;
    }));
  }
  byId("version").textContent = data.version;
  byId("phase").textContent = stopped
    ? `${data.curriculum.current}/3단계 · 학습 중단 · 복구 체크포인트 보존`
    : data.phase;
  byId("live-dot").classList.toggle("on", !stopped && (!stream || stream.fresh));
  const time = stream ? stream.updated : data.time;
  byId("live-time").textContent = time ? `${stream ? "최근 기록 " : ""}${clock.format(new Date(time))} KST` : "학습 기록 대기";
  byId("errors").hidden = data.errors.length === 0;
  byId("errors").textContent = data.errors.join(" · ");
  byId("report").hidden = !data.report;
  if (data.report) byId("report").href = data.report;
  const versions = byId("versions");
  versions.hidden = data.available.length < 2;
  if (versions.dataset.current !== data.version) {
    versions.replaceChildren(...data.available.map(version => {
      const link = make("a", version);
      link.href = `/?${new URLSearchParams({run: version})}`;
      if (version === data.version) link.setAttribute("aria-current", "page");
      return link;
    }));
    versions.dataset.current = data.version;
  }
  byId("budget-label").textContent = official ? "학습 반복 / 물리 스텝" : "신경망 호출 / 물리 스텝";
  byId("budget-value").textContent = official ? "10 · 20 · 30" : "5";
  byId("budget-detail").textContent = stream ? "무증류 · 추론 5회 · DAT 0회" : "NeDO 10회 · Student DAT 0회";
  byId("data-label").textContent = official?.robot_episodes ? "Panda 학습 장면" : official ? "학습 의복" : "학습 데이터";
  byId("data-value").textContent = robot ? n.format(robot.prepared) : official?.robot_episodes ? n.format(official.robot_episodes) : official ? "15" : "58";
  byId("data-detail").textContent = robot ? `학습 ${robot.train} · 검증 ${robot.validation}` : official?.robot_episodes ? "기존 의복 15종 · VTO 모션 55개" : official ? "VTO 인체 모션 55개" : "41,188프레임 · 검증 7장면";
  if (data.curriculum?.config?.from_scratch) {
    byId("data-label").textContent = "자체 학습 원천";
    byId("data-detail").textContent = "원본 의복 15종 · 동작 55개 · 보류 6장면";
  }
  if (robot && data.version === "v0.14C-refinement") {
    byId("data-detail").textContent = `학습 후보 ${robot.train} · 실제 사용 ${robot.seen_episodes} · 보류 ${robot.validation}`;
  }
  const parameters = robot?.parameters ?? 29142;
  byId("parameter-value").textContent = n.format(parameters);
  byId("parameter-detail").textContent = `NeDO 113,574개 대비 ${(100 * (1 - parameters / 113574)).toFixed(1)}% 감소`;
  byId("results").hidden = Boolean(official || data.curriculum);
  byId("rmse-results").hidden = !data.rmse;
  byId("refinement-results").hidden = !data.refinement;
  if (data.refinement) {
    const replays = Object.values(data.refinement.replays);
    byId("refinement-replays").textContent = replays.length
      ? `${replays.length}/3 조작 재현성 검사 완료 · 최대 정점 편차 ${fmt(Math.max(...replays.map(row => row.max_difference_mm)), 6)} mm · 신경망 5회/스텝`
      : "같은 프로세스와 독립 프로세스의 전체 궤적 일치 여부를 검사 중입니다.";
    const rows = [];
    for (const [name, checkpoints] of Object.entries(data.refinement.trials)) {
      for (const [step, result] of Object.entries(checkpoints)) {
        const cases = Object.values(result.cases);
        const tr = make("tr");
        const valid = cases.filter(row => row.audited_rmse_mm != null);
        const values = [name, step, fmt(valid.reduce((s, r) => s + r.audited_rmse_mm, 0) / valid.length, 2),
          cases.reduce((s, r) => s + r.self_paths, 0), cases.reduce((s, r) => s + r.robot_paths, 0),
          result.regressions.length ? `${result.regressions.length}항목 악화 · 미채택` : "회귀 없음 · 최종 확인 필요"];
        tr.append(...values.map(value => make("td", String(value))));
        rows.push(tr);
      }
    }
    byId("refinement-trials").replaceChildren(...rows);
    const timingRows = [];
    for (const [trial, timing] of Object.entries(data.refinement.timings || {})) {
      for (const [scene, methods] of Object.entries(timing.cases)) {
        const tr = make("tr");
        const values = [`${trial} / ${scene}`, fmt(methods.before.p95_ms, 2), fmt(methods.line.p95_ms, 2),
          fmt(methods.nedo10.p95_ms, 2), fmt(methods.line.p95_ms / methods.nedo10.p95_ms, 3)];
        tr.append(...values.map(value => make("td", value)));
        timingRows.push(tr);
      }
    }
    byId("refinement-timings").replaceChildren(...timingRows);
    byId("refinement-previews").replaceChildren(...(data.refinement.previews || []).map(preview => {
      const paragraph = make("p");
      const link = make("a", `${preview.trial} · ${preview.case} 비교 GIF`);
      link.href = preview.url;
      link.target = "_blank";
      link.rel = "noopener";
      paragraph.append(link);
      return paragraph;
    }));
  }
  if (data.rmse) {
    byId("rmse-title").textContent = data.refinement ? "검증된 물리 기준 구간의 자유 정점 RMSE" : "검증 자유 정점 RMSE";
    byId("rmse-before").textContent = data.version.startsWith("v0.16") || data.version === "v0.14C-refinement" ? "v0.14C" : "v0.15A";
    byId("rmse-line").textContent = data.version;
    byId("rmse-final").textContent = `최종 ${data.version} / NeDO`;
    byId("rmse-scenes").replaceChildren(...Object.entries(data.rmse).map(([name, row]) => {
      const tr = make("tr");
      const {before, line, nedo10} = row.methods;
      const key = data.refinement ? "audited_rmse_mm" : "rollout_mm";
      const final = data.refinement && !line ? "후보 평가 대기" : data.refinement && !line.final_reference_valid
        ? "최종 기준 미검증" : `${fmt(line?.final_mm, 2)} / ${fmt(nedo10?.final_mm, 2)}`;
      const vals = [name, fmt(before?.[key], 2), fmt(line?.[key], 2), fmt(nedo10?.[key], 2), final];
      tr.append(...vals.map(value => make("td", value)));
      return tr;
    }));
  }
  byId("progress-title").textContent = stream ? "학습 진행" : "학습과 검증";
  byId("chart-title").textContent = robot ? "전체 평균 학습 손실" : official?.logged_average ? "기록 평균 학습 손실" : official ? "최근 학습 손실" : "검증 위험 경로";
  byId("chart-context").textContent = robot ? "실행 시작부터의 평균 · 최근 80개 기록 · 선형 눈금" : official?.logged_average ? "100회마다 기록한 손실의 누적 평균" : official ? "최근 80개 기록 · 부호 로그 눈금" : "낮을수록 좋음 · IPC 0 mm";
  byId("log").replaceChildren(...data.log.map(line => make("li", line)));
  if (official) {
    byId("stages").replaceChildren(officialProgress(official));
    plotLoss(official.points, official.logged_average);
    return;
  }
  if (robot) {
    byId("stages").replaceChildren(officialProgress(robot));
    plotLoss(robot.points, true);
    if (data.curriculum) {
      byId("chart-title").textContent = `Stage ${data.curriculum.current} 평균 학습 손실`;
      byId("chart-context").textContent = "현재 단계 시작부터의 평균 · 최근 80개 기록";
    }
    const audited = data.scenes.filter(scene => scene.audited);
    const labels = {pilot: "파일럿", full: "본학습", stability: "안정화", multi: "안정화", suite: "전체"};
    const basis = audited.length && audited.every(scene => scene.basis === audited[0].basis) ? labels[audited[0].basis] : "";
    byId("counts").textContent = `${basis} 반복 평가 ${audited.length}/${data.scenes.length}`;
  } else {
    byId("stages").replaceChildren(...data.training.map(progress));
    plot(data.training);
    const {timed, audited, rendered, total} = data.counts;
    byId("counts").textContent = `속도 ${timed}/${total} · IPC ${audited}/${total} · GIF ${rendered}/${total}`;
  }
  byId("collision-heading").textContent = robot ? "위험 경로 천 / 로봇" : "교차 포즈 / 경로";
  const extended = ["v0.15B", "v0.16", "v0.16B", "v0.14C-refinement"].includes(data.version);
  byId("motion-heading").textContent = extended ? `최종 RMSE v0.14C → ${data.version} / 정착 RMS` : robot ? "반복 위치 / 방향 편차" : "정착 RMS";
  byId("scenes").replaceChildren(...data.scenes.map(scene => {
    const tr = make("tr");
    const name = scene.checkpoint == null ? scene.name : `${scene.name} · +${n.format(scene.checkpoint)}회`;
    const vals = [name, fmt(scene.teacher, 2, " ms"), fmt(scene.student, 2, " ms"),
      scene.paths == null ? "—" : robot ? `${n.format(scene.paths)} / ${scene.robot_paths == null ? "—" : n.format(scene.robot_paths)}` : `${n.format(scene.poses)} / ${n.format(scene.paths)}`,
      extended ? `${fmt(scene.previous_final_reference_rmse_mm, 2)} → ${fmt(scene.final_reference_rmse_mm, 2, " mm")} / ${fmt(scene.settling_mm, 3, " mm")}` :
      robot && scene.jitter != null ? `${fmt(scene.jitter, 2, " mm")} / ${fmt(scene.direction, 2, "°")}` : fmt(scene.jitter, 3, " mm")];
    for (const [idx, value] of vals.entries()) {
      const cell = make("td", value);
      if (idx === 3 && scene.clean != null) cell.className = scene.clean ? "ok" : "bad";
      tr.append(cell);
    }
    const media = make("td");
    if (scene.video) {
      const link = make("a", scene.previous_video ? `${data.version} ↗` : "보기 ↗");
      link.href = scene.video;
      link.target = "_blank";
      link.rel = "noopener";
      media.append(link);
    } else media.textContent = "—";
    if (scene.previous_video) {
      const previous = make("a", "v0.14C ↗");
      previous.href = scene.previous_video;
      previous.target = "_blank";
      previous.rel = "noopener";
      media.append(document.createTextNode(" · "), previous);
    }
    tr.append(media);
    return tr;
  }));
}

function showChat(data) {
  token = data.token;
  connected = data.connected;
  byId("send").disabled = !connected || sending;
  byId("chat-state").textContent = connected ? "현재 Codex 채팅에 연결됨" : "세션에 연결할 수 없음";
  const history = [...data.messages, ...data.pending.map(message => ({...message, pending: true}))];
  const signature = JSON.stringify(history.map(message => message.id));
  if (signature === displayed) return;
  displayed = signature;
  const container = byId("messages");
  const nearEnd = container.scrollHeight - container.scrollTop - container.clientHeight < 100;
  container.replaceChildren(...history.map(message => {
    const bubble = make("article", undefined, `message ${message.role}${message.pending ? " pending" : ""}`);
    const header = make("header");
    const label = message.pending ? "전송 대기" : message.role === "user" ? "나" : "Codex";
    header.append(make("strong", label), make("span", message.time ? clock.format(new Date(message.time)) : ""));
    bubble.append(header, make("p", message.text));
    return bubble;
  }));
  if (nearEnd || data.pending.length) container.scrollTop = container.scrollHeight;
}

async function refreshRun() {
  try { showRun(await get(`/api/state${runQuery}`)); }
  catch { byId("live-dot").classList.remove("on"); byId("live-time").textContent = "데이터 연결 재시도 중"; }
}

async function refreshChat() {
  try { showChat(await get("/api/chat")); }
  catch {
    connected = false;
    byId("chat-state").textContent = "세션 연결 재시도 중";
    byId("send").disabled = true;
  }
}

byId("composer").addEventListener("submit", async event => {
  event.preventDefault();
  const box = byId("message");
  const message = box.value.trim();
  if (!message || !connected || sending) return;
  sending = true;
  byId("send").disabled = true;
  byId("send-status").textContent = "메시지 전송 중";
  try {
    await get("/api/chat", {method: "POST", headers: {"Content-Type": "application/json", "X-Dashboard-Token": token},
      body: JSON.stringify({message})});
    if (box.value.trim() === message) box.value = "";
    byId("send-status").textContent = "현재 세션 대기열에 추가됨";
    await refreshChat();
  } catch (error) { byId("send-status").textContent = error.message; }
  finally { sending = false; byId("send").disabled = !connected; }
});

refreshRun();
refreshChat();
setInterval(refreshRun, 5000);
setInterval(refreshChat, 4000);
