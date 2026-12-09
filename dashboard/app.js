const byId = id => document.getElementById(id);
const make = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
};
const n = new Intl.NumberFormat("ko-KR");
const clock = new Intl.DateTimeFormat("ko-KR", {
  timeZone: "Asia/Seoul", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
});
const fmt = (value, digits = 2, suffix = "") => value == null ? "—" : `${value.toFixed(digits)}${suffix}`;
let token = "";
let connected = false;
let sending = false;
let displayed = "";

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

function showRun(data) {
  byId("version").textContent = data.version;
  byId("phase").textContent = data.phase;
  byId("live-dot").classList.add("on");
  byId("live-time").textContent = `${clock.format(new Date(data.time))} KST · 5초 간격`;
  byId("errors").hidden = data.errors.length === 0;
  byId("errors").textContent = data.errors.join(" · ");
  byId("report").hidden = !data.report;
  byId("stages").replaceChildren(...data.training.map(progress));
  plot(data.training);
  const {timed, audited, rendered, total} = data.counts;
  byId("counts").textContent = `속도 ${timed}/${total} · IPC ${audited}/${total} · GIF ${rendered}/${total}`;
  byId("scenes").replaceChildren(...data.scenes.map(scene => {
    const tr = make("tr");
    const vals = [scene.name, fmt(scene.teacher, 2, " ms"), fmt(scene.student, 2, " ms"),
      scene.paths == null ? "—" : `${n.format(scene.poses)} / ${n.format(scene.paths)}`,
      fmt(scene.jitter, 3, " mm")];
    for (const [idx, value] of vals.entries()) {
      const cell = make("td", value);
      if (idx === 3 && scene.clean != null) cell.className = scene.clean ? "ok" : "bad";
      tr.append(cell);
    }
    const media = make("td");
    if (scene.video) {
      const link = make("a", "보기 ↗");
      link.href = scene.video;
      link.target = "_blank";
      link.rel = "noopener";
      media.append(link);
    } else media.textContent = "—";
    tr.append(media);
    return tr;
  }));
  byId("log").replaceChildren(...data.log.map(line => make("li", line)));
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
  try { showRun(await get("/api/state")); }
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
