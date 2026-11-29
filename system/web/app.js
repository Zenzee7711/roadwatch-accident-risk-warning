// RoadWatch dashboard — plain JavaScript, polls /api/state every 0.5 s
const CLASSES = ["Head-on", "Pedestrian", "Rear-end", "Run-off-road", "Side-impact/Intersection"];
const $ = (id) => document.getElementById(id);
let state = {};
let currentPage = "overview";
let videoStarted = false;

// ---------------- helpers ----------------
function pct(v) { return v == null ? "—" : (v * 100).toFixed(0) + "%"; }
function num(v, d = 2) { return v == null || v === "" ? "—" : Number(v).toFixed(d); }
function mmss(s) {
  s = Math.max(0, Math.floor(s || 0));
  return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
}
function short(c) { return esc(String(c ?? "").replace("/Intersection", "")); }
function esc(t) { return String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
// toast(msg) or toast(msg, { html: true, ms: 5000, kind: "event", action: { label: "Undo", fn } })
function toast(msg, opt = {}) {
  const t = $("toast");
  t.className = "toast" + (opt.kind ? " " + opt.kind : "");
  if (opt.html) t.innerHTML = msg; else t.textContent = msg;
  if (opt.action) {
    const b = document.createElement("button");
    b.className = "toast-btn"; b.textContent = opt.action.label;
    b.onclick = () => { t.classList.add("hidden"); opt.action.fn(); };
    t.appendChild(b);
  }
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.add("hidden"), opt.ms || 2600);
}

// small "i" help bubbles: one tooltip element, placed next to the hovered / focused icon
function showTip(el) {
  const tip = $("tip"); tip.textContent = el.dataset.tip; tip.classList.remove("hidden");
  const r = el.getBoundingClientRect();
  const left = Math.min(window.innerWidth - tip.offsetWidth - 12, Math.max(12, r.left - 10));
  tip.style.left = left + "px"; tip.style.top = (r.bottom + 8) + "px";
}
function hideTip() { $("tip").classList.add("hidden"); }
document.addEventListener("mouseover", (e) => { const el = e.target.closest(".info"); if (el) showTip(el); });
document.addEventListener("mouseout", (e) => { if (e.target.closest(".info")) hideTip(); });
document.addEventListener("focusin", (e) => { const el = e.target.closest(".info"); if (el) showTip(el); });
document.addEventListener("focusout", (e) => { if (e.target.closest(".info")) hideTip(); });

// presentation mode: hide the technical cards (remembered in this browser)
function setPresent(on) {
  document.body.classList.toggle("present", on);
  $("btnPresent").classList.toggle("on", on);
  $("btnPresent").textContent = on ? "Presentation mode: on" : "Presentation mode";
  try { localStorage.setItem("rw_present", on ? "1" : "0"); } catch (e) { /* storage blocked: fine */ }
}
$("btnPresent").onclick = () => setPresent(!document.body.classList.contains("present"));
try { if (localStorage.getItem("rw_present") === "1") setPresent(true); } catch (e) { /* ignore */ }
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  return r.json();
}
function snapshotUrl(runId, path) { return path ? `/runs/${runId}/${path}` : ""; }

// ---------------- navigation ----------------
const PAGE_NAMES = { overview: "Traffic monitoring", events: "Event review", sample: "Review sample", inputs: "Model inputs", camera: "Camera details", evaluation: "Evaluation" };
document.querySelectorAll(".nav-item").forEach((a) => a.addEventListener("click", () => showPage(a.dataset.page)));
function showPage(page) {
  currentPage = page;
  document.querySelectorAll(".nav-item").forEach((a) => a.classList.toggle("active", a.dataset.page === page));
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("hidden", p.id !== "page-" + page));
  $("crumbPage").textContent = PAGE_NAMES[page];
  if (page === "events") loadRuns();
  if (page === "evaluation") loadEvaluation();
  if (page === "sample") loadSample();
}

// ---------------- ML model (SMOTE / Random Oversampling) ----------------
// One choice for the whole dashboard: new runs, Review sample, Evaluation and the report all use it.
let MODEL = "random_over";
let MODEL_NAMES = {};
async function loadModels() {
  const r = await (await fetch("/api/models")).json();
  MODEL = r.default;
  r.models.forEach((m) => (MODEL_NAMES[m.key] = m.name));
  document.querySelectorAll(".model-select").forEach((sel) => {
    sel.innerHTML = r.models.map((m) =>
      `<option value="${m.key}" ${m.found ? "" : "disabled"}>${esc(m.name)}${m.found ? "" : " (missing)"}</option>`).join("");
    sel.onchange = () => setModel(sel.value);
  });
  setModel(MODEL, false);
}
function setModel(model, reload = true) {
  const changed = MODEL !== model;
  MODEL = model;
  document.querySelectorAll(".model-select").forEach((s) => (s.value = model));
  document.querySelectorAll(".report-link").forEach((a) => (a.href = "/report?model=" + model));
  document.querySelectorAll(".report-pdf").forEach((a) => (a.href = "/report?print=1&model=" + model));
  $("modelChip").textContent = "Model: " + (MODEL_NAMES[model] || model);
  renderDemoOptions();
  renderModelWarnings();
  if (!reload) return;
  if (changed && isRunning()) toast("Model changed: it applies to the next run. The clip that is playing keeps its model.");
  if (currentPage === "evaluation") loadEvaluation();
  if (currentPage === "sample") loadSample();
  else refreshSampleCount();
}
function isRunning() { return state.status === "running" || state.status === "starting"; }
// Evaluation / Review sample show one model; warn if the clip on the Overview used the other one
function renderModelWarnings() {
  const runModel = state.ml_model;
  const show = !!(state.run_id && runModel && runModel !== MODEL);
  const text = show ? `The clip on the Overview ${isRunning() ? "is running" : "ran"} with <b>${esc(MODEL_NAMES[runModel] || runModel)}</b>, `
    + `but this page shows <b>${esc(MODEL_NAMES[MODEL] || MODEL)}</b>. Switch the model list above if you want its results.` : "";
  for (const id of ["sampleModelWarn", "evalModelWarn"]) {
    $(id).classList.toggle("hidden", !show);
    if (show) $(id).innerHTML = text;
  }
}
function refreshSampleCount() {
  fetch("/api/sample?model=" + MODEL).then((r) => r.json()).then((d) => {
    const items = d.items || [];
    const n = items.filter((e) => e.verdict).length;
    $("navSampleCount").textContent = items.length ? `${n}/${items.length}` : "—";
  }).catch(() => {});
}

// ---------------- controls ----------------
let CLIPS = {};             // clip key -> {name, start_time, ...}
async function loadClips() {
  const clips = await (await fetch("/api/clips")).json();
  clips.forEach((c) => (CLIPS[c.key] = c));
  $("clipSelect").innerHTML = clips.map((c) =>
    `<option value="${c.key}" ${c.video_found ? "" : "disabled"}>${esc(c.name)}${c.video_found ? "" : " (video missing)"}</option>`).join("");
  await loadDemos();
  checkTimes();
}

// ---- demo moments (demo_moments.json): short windows that show several risk classes ----
let DEMOS = [];
async function loadDemos() {
  try { DEMOS = await (await fetch("/api/demo")).json(); } catch (e) { DEMOS = []; }
  renderDemoOptions();
}
function renderDemoOptions() {
  const sel = $("demoSelect");
  if (!sel) return;
  const list = DEMOS.map((d, i) => ({ ...d, i })).filter((d) => d.model === MODEL);
  sel.innerHTML = `<option value="">${list.length ? "Demo moments…" : "No demo moments for this model"}</option>`
    + list.map((d) => `<option value="${d.i}">${esc(d.label)} (${esc(d.from)}–${esc(d.to)})</option>`).join("");
  sel.disabled = list.length === 0;
}
$("demoSelect").onchange = () => {
  const d = DEMOS[Number($("demoSelect").value)];
  if (!d) return;
  if (d.model && d.model !== MODEL) setModel(d.model);
  $("clipSelect").value = d.clip;
  $("startAt").value = d.from || "";
  $("endAt").value = d.to || "";
  checkTimes();
  toast(`Demo moment ready: ${d.label}. Press Start.`);
};

// ---- check the from / to boxes while typing (same formats as the server) ----
function parseTime(text, clipKey) {         // seconds in the video, null = empty, NaN = not valid
  const t = String(text || "").trim();
  if (!t) return null;
  const parts = t.split(":");
  if (parts.length > 3 || parts.some((p) => p === "" || isNaN(Number(p)))) return NaN;
  const n = parts.map(Number);
  if (parts.length === 3) {
    const st = (CLIPS[clipKey] || {}).start_time || "";
    const m = st.match(/(\d{2}):(\d{2}):(\d{2})/);
    if (!m) return NaN;
    const clock = n[0] * 3600 + n[1] * 60 + n[2], start = Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]);
    return ((clock - start) % 86400 + 86400) % 86400;
  }
  if (parts.length === 2) return n[0] * 60 + n[1];
  return n[0];
}
function describeTime(text) {
  const t = String(text || "").trim();
  return t.split(":").length === 3 ? `camera clock ${t}` : `video time ${t}`;
}
function checkTimes() {
  const clip = $("clipSelect").value;
  const a = parseTime($("startAt").value, clip), b = parseTime($("endAt").value, clip);
  const hint = $("timeHint");
  let msg = "", bad = false;
  if (Number.isNaN(a) || Number.isNaN(b)) { bad = true; msg = "Time not valid: use the camera clock 07:41:30, video time 11:10 or seconds."; }
  else if (a != null && b != null && b <= a) { bad = true; msg = "The stop time must be after the start time."; }
  else if (a != null || b != null) {
    msg = [a != null ? `Starts at ${describeTime($("startAt").value)} = ${mmss(a)} into the video` : "Starts at the beginning",
      b != null ? `stops at ${mmss(b)} (${Math.round(b - (a || 0))} s)` : "plays to the end"].join(" · ")
      + (a ? " · a run started in the middle is not used in the evaluation" : "");
  }
  hint.textContent = msg;
  hint.className = "time-hint" + (bad ? " bad" : msg ? " ok" : "");
  $("startAt").classList.toggle("bad", Number.isNaN(a));
  $("endAt").classList.toggle("bad", Number.isNaN(b) || (!bad ? false : a != null && b != null && b <= a));
  TIMES_OK = !bad;
  renderButtons();
}
let TIMES_OK = true;
for (const id of ["startAt", "endAt"]) {
  $(id).addEventListener("input", checkTimes);
  $(id).addEventListener("keydown", (e) => { if (e.key === "Enter") startRun(); });
}
$("clipSelect").addEventListener("change", () => { $("demoSelect").value = ""; checkTimes(); });

async function startRun() {
  if (isRunning()) { toast("A clip is already running. Press Stop first."); return; }
  if (!TIMES_OK) { toast("Check the from / to time first."); return; }
  const clipName = $("clipSelect").selectedOptions[0] ? $("clipSelect").selectedOptions[0].text : "";
  const r = await post("/api/start", { clip: $("clipSelect").value, realtime: true, start: $("startAt").value,
    end: $("endAt").value, model: MODEL });
  if (!r.ok) { toast(r.error || "Could not start"); return; }
  state.status = "starting"; renderButtons();
  toast(`Starting ${clipName}${r.start_s ? " from " + mmss(r.start_s) : ""}${r.end_s ? " to " + mmss(r.end_s) : ""} · ${MODEL_NAMES[MODEL] || MODEL}`);
  startVideo();
}
$("btnStart").onclick = startRun;
$("btnStartBig").onclick = startRun;
$("btnStop").onclick = async () => {
  if (!isRunning()) return;
  await post("/api/stop");
  toast("Stopped — run saved. Its events are on Event review.");
};
// Start only when nothing runs; Stop only while something runs
function renderButtons() {
  const run = isRunning();
  for (const id of ["btnStart", "btnStartBig"]) {
    $(id).disabled = run || !TIMES_OK;
    $(id).title = run ? "A clip is running: press Stop first" : (!TIMES_OK ? "Check the from / to time" : "Start processing this clip");
  }
  $("btnStop").disabled = !run;
  $("btnStop").title = run ? "Stop and save this run" : "Nothing is running";
}
async function toggleZones() {
  const r = await post("/api/zones", { show: !state.show_zones });
  state.show_zones = r.show_zones;
  renderZoneButtons();
}
$("btnZones").onclick = toggleZones;
$("btnZones2").onclick = toggleZones;
function renderZoneButtons() {
  for (const b of [$("btnZones"), $("btnZones2")]) {
    b.textContent = state.show_zones ? "Hide zones" : "Show zones";
    b.classList.toggle("on", !!state.show_zones);
  }
}
$("btnCapture").onclick = async () => {
  const r = await post("/api/capture");
  if (r.ok) toast(`Captured this moment · <a href="/${esc(r.file)}" target="_blank">open image</a> · saved in ${esc(r.file.replace(/[^/]*$/, ""))}`, { html: true, ms: 6000 });
  else toast(r.error || "Nothing is playing — start a clip first");
};
function closeModal() { $("modal").classList.add("hidden"); SAMPLE.open = null; REVIEW.open = null; }
$("modalClose").onclick = closeModal;
$("modal").onclick = (e) => { if (e.target.id === "modal") closeModal(); };

function startVideo() {
  if (!videoStarted) { $("video").src = "/video_feed"; videoStarted = true; }
}

// ---------------- polling ----------------
async function poll() {
  try {
    state = await (await fetch("/api/state")).json();
    render();
  } catch (e) { /* server restarting */ }
  setTimeout(poll, 500);
}

function render() {
  const s = state;
  const running = s.status === "running" || s.status === "starting";
  if (running || s.jpeg_seen) startVideo();

  // one status, in plain words, used everywhere (top chip, sidebar, video card, status card)
  const st = statusInfo(s);
  const chip = $("topChip");
  chip.className = "chip " + st.cls;
  chip.textContent = st.text;
  chip.title = st.long;
  $("topClock").textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) + " ICT";
  $("footDot").className = "dot " + (running ? "run" : s.status === "error" ? "err" : "");
  $("footStatus").textContent = st.text;
  renderButtons();
  renderModelWarnings();
  checkNewEvents(s);
  $("footDevice").textContent = s.device || "—";
  renderZoneButtons();
  $$(".setCv").forEach((e) => (e.textContent = s.settings.CV_HOLD_S));
  $$(".setEv").forEach((e) => (e.textContent = thresholdText(s.settings)));

  // banner
  const banner = $("banner");
  if (s.status === "error") { banner.className = "banner err"; banner.textContent = "Error: " + (s.error || "unknown"); }
  else if (s.status === "finished") { banner.className = "banner"; banner.innerHTML = `Clip finished · run saved to <b>runs/${esc(s.run_id)}</b> · see Event review and Evaluation.`; }
  else if (running) { banner.className = "banner"; banner.innerHTML = s.status === "starting" ? "Loading the models and opening the video…"
    : `Processing <b>${esc(s.clip_name || "")}</b> on ${esc(s.device || "")} · YOLO11m + ByteTrack → zone filter → ML row every ${s.settings.ROW_INTERVAL_S} s · zones are hidden but active.`; }
  else if (s.status === "stopped" || s.status === "partial") { banner.className = "banner"; banner.innerHTML = `${s.status === "stopped" ? "Stopped" : "Finished the chosen part"} · run saved to <b>runs/${esc(s.run_id || "")}</b> · its events are on Event review.`; }
  else { banner.className = "banner"; banner.innerHTML = "Choose a model and a clip (or a demo moment) and press <b>Start</b>. The clip is processed live (YOLO11m + ByteTrack → counts → ML)."; }

  // video card
  $("videoDot").className = "dot " + (running ? "run" : "");
  $("videoTag").textContent = st.tag;
  $("videoTag").className = "tag " + (running ? "green" : s.status === "error" ? "red" : "grey");
  $("videoState").textContent = running ? `${s.proc_fps ?? "—"} FPS processed · frame ${s.frame_no ?? 0}` : st.long;
  $("videoEmpty").classList.toggle("hidden", !!s.frame_no);
  $("videoTime").textContent = `${mmss(s.video_t)} / ${mmss(s.duration_s)}`;
  $("videoClock").textContent = "CAMERA CLOCK " + (s.clock || "—");
  $("progressBar").style.width = s.duration_s ? Math.min(100, (100 * (s.video_t || 0)) / s.duration_s) + "%" : "0";
  if (s.clip_key && !running && document.activeElement !== $("clipSelect")) $("clipSelect").value = s.clip_key;

  renderLed(s);
  renderAssessment(s);
  renderCounts(s.counts || {});
  renderRow(s);
  renderCv(s);
  renderLiveEvents(s);

  $("sysDot").className = "dot " + (running ? "run" : "ok");
  $("sysTitle").textContent = st.long;
  $("sysText").textContent = `${s.device || "—"} · processing ${s.proc_fps ?? "—"} FPS · video ${s.fps_video ?? "—"} FPS`;

  if (currentPage === "inputs") renderInputs(s);
  if (currentPage === "camera") renderCamera(s);
}
function $$(sel) { return document.querySelectorAll(sel); }

// plain-language status: Idle -> Loading model... -> Running -> Finished
function statusInfo(s) {
  const clip = s.clip_name || "", model = MODEL_NAMES[s.ml_model] || "";
  const nEv = (s.events || []).length;
  switch (s.status) {
    case "starting": return { text: "Loading model…", tag: "LOADING", cls: "live", long: "Loading the models and opening the video…" };
    case "running": return { text: `Running · ${clip}`, tag: "LIVE", cls: "live", long: `Running ${clip}${model ? " · " + model : ""} · ${nEv} event${nEv === 1 ? "" : "s"} so far` };
    case "finished": return { text: `Finished · ${nEv} event${nEv === 1 ? "" : "s"}`, tag: "FINISHED", cls: "done", long: `Finished ${clip} · ${nEv} events · see Event review` };
    case "partial": return { text: `Finished (part) · ${nEv} event${nEv === 1 ? "" : "s"}`, tag: "FINISHED", cls: "done", long: `Finished the chosen part of ${clip} · ${nEv} events` };
    case "stopped": return { text: `Stopped · ${nEv} event${nEv === 1 ? "" : "s"}`, tag: "STOPPED", cls: "", long: `Stopped ${clip} · run saved · ${nEv} events` };
    case "error": return { text: "Error", tag: "ERROR", cls: "err", long: "Error: " + (s.error || "unknown") };
    default: return { text: "Idle", tag: "IDLE", cls: "", long: "Not running · choose a clip and press Start" };
  }
}

// new registered event -> toast + highlight its row for a few seconds
let SEEN = { run: null, ids: new Set() };
let FRESH = {};                                  // event_id -> time it appeared (ms)
function checkNewEvents(s) {
  const ev = s.events || [];
  if (s.run_id !== SEEN.run) { SEEN = { run: s.run_id, ids: new Set(ev.map((e) => e.event_id)) }; FRESH = {}; return; }
  for (const e of ev) {
    if (SEEN.ids.has(e.event_id)) continue;
    SEEN.ids.add(e.event_id);
    FRESH[e.event_id] = Date.now();
    const clock = String(e.start_clock || "").slice(11, 19);
    toast(`⚠ <b>${esc(e.risk_class)}</b> event registered${clock ? " · " + clock : ""} · camera check + ML ${pct(Number(e.ml_probability))}`,
      { html: true, ms: 4500, kind: "event" });
  }
}
function isFresh(id) { return FRESH[id] && Date.now() - FRESH[id] < 5000; }
function thresholdText(st, asPct) {           // "0.55 (Run-off-road 0.35)"
  const f = (v) => (asPct ? pct(v) : v);
  const ex = Object.entries(st.EVENT_ML_MIN_PROB_BY_CLASS || {}).map(([c, v]) => `${c} ${f(v)}`).join(", ");
  return f(st.EVENT_ML_MIN_PROB) + (ex ? ` (${ex})` : "");
}

let LED_SINCE = { msg: null, t: 0 };            // when (video time) the LED message last changed
function renderLed(s) {
  const led = s.led || { message: s.settings.DEFAULT_LED_MESSAGE, kind: "default" };
  if (led.message !== LED_SINCE.msg) LED_SINCE = { msg: led.message, t: s.video_t || 0 };
  $("led").className = "led " + led.kind;
  $("ledText").textContent = led.message;
  let hold = "";
  if (led.kind === "confirmed") {
    const active = (s.events || []).some((e) => e.risk_class === led.class && e.status === "active");
    const left = Math.max(0, s.settings.EVENT_LED_HOLD_S - ((s.video_t || 0) - LED_SINCE.t));
    hold = active ? " · stays on while the situation continues"
      : led.class === "Pedestrian" && left <= 0 ? " · stays on while the pedestrian is on the road"
        : ` · shown ${Math.ceil(left)} s more`;
  }
  $("ledSub").textContent = led.kind === "confirmed" ? `CONFIRMED EVENT · ${led.class} (camera check + ML)${hold}`
    : led.kind === "advisory" ? `ML advisory · ${led.class} stable ${s.settings.STABLE_ROWS} rows, ≥ ${s.settings.LED_MIN_PROB}`
      : (s.settings.LED_SHOW_ML_ADVISORY ? "Normal · no qualifying risk" : "Normal · no registered event");
}

function renderAssessment(s) {
  const sm = s.smoothed;
  $("assessTag").textContent = sm ? (s.road_empty ? "ROAD EMPTY" : "ML RUNNING") : "WAITING FOR TRAFFIC";
  $("assessTag").className = "tag " + (sm ? "green" : "");
  $("tendency").textContent = s.smooth_top ? s.smooth_top.replace("/Intersection", "") : "No risk type yet";
  const pill = $("stablePill");
  pill.textContent = s.stable_class ? "STEADY" : "STILL CHANGING";
  pill.className = "pill" + (s.stable_class ? " green" : "");
  $("probList").innerHTML = CLASSES.map((c) => {
    const v = sm ? sm[c] : 0;
    return `<div class="prob-row ${s.smooth_top === c ? "top" : ""}"><span>${c.replace("/Intersection", "")}</span>
      <div class="bar"><div style="width:${(v * 100).toFixed(0)}%"></div></div><span class="v">${sm ? pct(v) : "—"}</span></div>`;
  }).join("") + (s.settings.LED_SHOW_ML_ADVISORY
    ? `<div class="threshold-note">LED advisory needs the same top class ${s.settings.STABLE_ROWS} rows in a row and ≥ ${pct(s.settings.LED_MIN_PROB)}.</div>`
    : `<div class="threshold-note">ML tendency (dashboard only). The LED shows only registered events (CV + ML).</div>`);

  const active = (s.events || []).filter((e) => e.status === "active");
  const box = $("hazardBox");
  box.classList.toggle("on", active.length > 0);
  if (active.length) {
    $("hazardTitle").textContent = "Confirmed: " + active.map((e) => e.risk_class).join(", ");
    $("hazardText").textContent = active[0].cv_evidence + " · ML " + pct(active[0].ml_probability);
  } else {
    $("hazardTitle").textContent = "No confirmed hazard";
    $("hazardText").textContent = "A model tendency is not a confirmed traffic conflict.";
  }
}

function renderCounts(c) {
  $("cMoto").textContent = c.motorcycle ?? 0; $("cLight").textContent = c.light ?? 0;
  $("cHeavy").textContent = c.heavy ?? 0; $("cPed").textContent = c.pedestrian ?? 0;
  $("cParked").textContent = c.parked ?? 0; $("cStopped").textContent = c.stopped_on_road ?? 0;
  $("cOff").textContent = c.off_road ?? 0; $("cPedSafe").textContent = (c.ped_sidewalk ?? 0) + (c.ped_safe_area ?? 0);
  $("cRiders").textContent = c.riders ?? 0; $("cTurn").textContent = c.turning_area ?? 0;
}

const FEATURES = ["hour_sin", "hour_cos", "is_weekend", "province_clean", "weather_group", "road_type_group",
  "motorcycle_count", "total_light_vehicles", "total_heavy_vehicles", "has_pedestrian"];
const COUNT_FEATURES = ["motorcycle_count", "total_light_vehicles", "total_heavy_vehicles", "has_pedestrian"];
function renderRow(s) {
  const lr = s.last_row;
  const tag = $("rowTag");
  if (!lr) { tag.textContent = "NO ROW YET"; tag.className = "tag"; $("rowTable").innerHTML = ""; return; }
  tag.textContent = s.road_empty ? "EMPTY ROAD · NOT SENT" : "SENT TO ML";
  tag.className = "tag " + (s.road_empty ? "grey" : "green");
  $("rowMeta").textContent = `sent at video ${num(lr.video_s, 1)} s · 10 features`;
  if (state.ml_model_name) $("rowModel").textContent = state.ml_model_name;
  $("rowTable").innerHTML = FEATURES.map((f) =>
    `<tr class="${COUNT_FEATURES.includes(f) ? "count-feature" : ""}"><td>${f}</td><td>${esc(lr.row[f])}</td></tr>`).join("")
    + `<tr><td colspan="2" style="padding-top:12px;color:#6c7c86;font-family:inherit">ML output for this row (raw)</td></tr>`
    + CLASSES.map((c) => `<tr><td>${c}</td><td>${pct(lr.probs[c])}</td></tr>`).join("");
  $("rowNote").textContent = s.road_empty
    ? "Nobody on the road in the last second, so no row was sent (an empty row would wrongly give Run-off-road)."
    : "Counts = road users inside the road zones (most seen at once during the last 2 s).";
}

function renderCv(s) {
  const cv = s.cv_checks || {};
  const activeClasses = new Set((s.events || []).filter((e) => e.status === "active").map((e) => e.risk_class));
  $("cvList").innerHTML = CLASSES.map((c) => {
    const x = cv[c] || {};
    let st = "idle", label = "NOT SEEN";
    if (activeClasses.has(c)) { st = "event"; label = "⚠ EVENT"; }
    else if (x.held) { st = "held"; label = "HELD 1 s"; }
    else if (x.true_now) { st = "true"; label = "SEEN NOW"; }
    const ml = x.ml_support == null ? "—" : pct(x.ml_support);
    const ev = (x.evidence || []).length ? esc(x.evidence[0]) : "no evidence";
    return `<div class="cv-row"><div class="cv-top"><span>${c}</span><span><span class="muted small" style="font-weight:400">ML ${ml}</span> <span class="cv-state ${st}">${label}</span></span></div><div class="cv-ev">${ev}</div></div>`;
  }).join("");
}

let REVIEW = { runId: null, video: "", events: [], open: null };   // event review page state
// saved values stay "correct" / "wrong" (review.csv); the screen says Agree / Disagree
const VERDICT_TEXT = { correct: "✓ Agree", wrong: "✗ Disagree", unsure: "? Unsure" };
const COPIED_NOTE = "copied from SMOTE review";
function copiedTag(e) {
  return String(e.review_note || "").startsWith(COPIED_NOTE)
    ? `<span class="copied-note" title="${esc(e.review_note)}">copied from SMOTE review</span>` : "";
}
// a verdict you set yourself replaces a copied one: drop the "copied from SMOTE review (event N)" part of the note
function ownNote(note) { return String(note || "").replace(/^copied from SMOTE review \(event \d+\)(: )?/, ""); }
// ---- review controls (table + review window), shared by Event review and Review sample ----
const VERDICTS = [
  { v: "correct", cls: "agree", ico: "✓", label: "Agree", key: "1" },
  { v: "wrong", cls: "disagree", ico: "✕", label: "Disagree", key: "2" },
  { v: "unsure", cls: "unsure", ico: "?", label: "Unsure", key: "3" },
];
// compact segmented control for table rows; call(v) gives the onclick code
function verdictSeg(e, call) {
  return `<div class="rv-cell"><div class="seg" role="group" aria-label="Review">${VERDICTS.map((d) =>
    `<button class="seg-btn ${d.cls} ${e.verdict === d.v ? "on" : ""}" aria-pressed="${e.verdict === d.v}" onclick="${call(d.v)}"
      title="${d.label}"><span class="seg-ico">${d.ico}</span>${d.label}</button>`).join("")}</div>${copiedTag(e)}</div>`;
}
// large buttons in the review window
function decisionButtons(e, call) {
  return VERDICTS.map((d) =>
    `<button class="dec-btn ${d.cls} ${e.verdict === d.v ? "on" : ""}" aria-pressed="${e.verdict === d.v}" onclick="${call(d.v)}">
      <span class="dec-ico">${d.ico}</span><span class="dec-txt">${d.label}</span><span class="kbd">${d.key}</span></button>`).join("");
}
function decisionState(e) {
  if (!e.verdict) return `<span class="dot"></span>Not reviewed yet`;
  const d = VERDICTS.find((x) => x.v === e.verdict);
  return `<span class="dot ${d.cls}"></span>Saved: <b>${d.label}</b>${String(e.review_note || "").startsWith(COPIED_NOTE) ? " · copied from the SMOTE review" : ""}`;
}
function reviewButtons(e) { return verdictSeg(e, (v) => `setVerdict('${e.event_id}','${v}')`); }
const KEY_HINT = `<div class="kbd-hint modal-keys"><span class="kbd">V</span> snapshot / video · <span class="kbd">←</span> <span class="kbd">→</span> previous / next · <span class="kbd">Esc</span> close</div>`;

// evidence in plain words (the raw logged fields stay available below it)
function evidenceList(e) {
  const ml = Number(e.ml_probability);
  const top = e.ml_top_class && e.ml_top_class !== e.risk_class ? ` <span class="muted">· model's top class: ${esc(e.ml_top_class)}</span>` : "";
  const counts = e.motorcycle_count !== undefined && e.motorcycle_count !== ""
    ? `${e.motorcycle_count} motorcycles · ${e.total_light_vehicles} light · ${e.total_heavy_vehicles} heavy · ${String(e.has_pedestrian) === "1" ? "pedestrian on road" : "no pedestrian"}` : "";
  const rows = [
    ["Camera clock", `<span class="mono">${esc(String(e.start_clock || "").slice(11) || "—")}</span> <span class="muted">${esc(String(e.start_clock || "").slice(0, 10))}</span>`],
    ["In the video", `${mmss(e.start_s)} · lasted ${num(e.duration_s, 1)} s`],
    ["Road users", esc(e.participants)],
    ["Camera check", esc(e.cv_evidence)],
    ["ML support", `<b>${pct(ml)}</b> for ${esc(e.risk_class)}${top}`],
    ["LED showed", ledCell(e)],
    counts ? ["Counted for ML", counts + (e.road_type_group ? ` · ${esc(e.road_type_group)}` : "")] : null,
  ].filter(Boolean);
  return `<dl class="ev-list">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
}
const RAW_FIELDS = ["risk_class", "start_s", "end_s", "duration_s", "start_clock", "participants", "track_ids", "ml_probability",
  "ml_top_class", "cv_evidence", "led_message", "led_kind", "motorcycle_count", "total_light_vehicles", "total_heavy_vehicles",
  "has_pedestrian", "road_type_group"];

// one layout for every event window
//   o = { title, sub, pos, prev, next, decide(v) -> onclick code | null, video: bool, runId, noteChange }
function reviewModal(e, o) {
  const from = Math.max(0, Number(e.start_s) - 3), to = Number(e.end_s || e.start_s) + 3;
  // the snapshot is shown first; the video plays when you switch to it (press V)
  const snapFirst = !!e.snapshot;
  const snap = e.snapshot ? `<img id="rvmSnap" class="rvm-snap" src="${snapshotUrl(o.runId, e.snapshot)}" alt="Snapshot at the moment the event was registered">` : "";
  const video = o.video ? `<video id="evVideo" class="rvm-video ${snapFirst ? "hidden" : ""}" controls muted preload="metadata" src="${videoSrc(e, from, to)}"></video>` : "";
  const tabs = o.video && e.snapshot ? `<div class="rvm-tabs" role="tablist">
      <button class="on" data-tab="snap" onclick="rvmTab('snap')">Snapshot</button>
      <button data-tab="video" onclick="rvmTab('video')">Video <span class="kbd">V</span></button></div>` : "";
  const capSnap = "Snapshot at the moment the event was registered, with the LED board";
  const capVideo = `Video ${mmss(from)} – ${mmss(to)} · 3 s before to 3 s after the event${e.clip ? "" : " · no short clip yet (run review_clips.py)"}`;
  const cap = `<span id="capSnap" class="${snapFirst ? "" : "hidden"}">${capSnap}</span><span id="capVideo" class="${snapFirst ? "hidden" : ""}">${o.video ? capVideo : ""}</span>`;
  const nav = (o.prev || o.next) ? `<div class="rvm-nav"><span class="muted">${esc(o.pos || "")}</span>
      <button class="icon-btn" ${o.prev ? `onclick="${o.prev}"` : "disabled"} aria-label="Previous event">‹</button>
      <button class="icon-btn" ${o.next ? `onclick="${o.next}"` : "disabled"} aria-label="Next event">›</button></div>` : "";
  const decide = o.decide ? `<section class="rvm-decide">
      <div class="rvm-q">Is this a real <b>${esc(e.risk_class.replace("/Intersection", " / intersection").toLowerCase())}</b> situation?</div>
      <div class="dec" id="modalDecision">${decisionButtons(e, o.decide)}</div>
      <div class="dec-state" id="decState">${decisionState(e)}</div>
      <textarea id="reviewNote" class="note-input" rows="2" placeholder="Note (optional), e.g. bike was far, no conflict"
        ${o.noteChange ? `onchange="${o.noteChange}"` : ""}>${esc(ownNote(e.review_note))}</textarea>
      ${KEY_HINT}
    </section>` : "";
  $("modalBody").innerHTML = `<div class="rvm">
    <header class="rvm-head">
      <div><div class="rvm-title"><span class="cls-dot"></span>${o.title}</div><div class="rvm-sub">${o.sub}</div></div>${nav}
    </header>
    <div class="rvm-body">
      <div class="rvm-media">${tabs}<div class="rvm-frame">${video}${snap}</div><div class="rvm-cap">${cap}</div></div>
      <aside class="rvm-side">${decide}
        <section><div class="rvm-h">Evidence</div>${evidenceList(e)}</section>
        <details class="rvm-raw"><summary>All logged fields</summary><table class="kv">${RAW_FIELDS.map((k) =>
          `<tr><td>${k}</td><td>${esc(e[k])}</td></tr>`).join("")}</table></details>
      </aside>
    </div></div>`;
  $("modal").querySelector(".modal-box").classList.add("wide");
  $("modal").classList.remove("hidden");
  const v = $("evVideo");
  if (v && !snapFirst) v.addEventListener("loadedmetadata", () => v.play().catch(() => {}), { once: true });
}
window.rvmTab = function (name) {
  document.querySelectorAll(".rvm-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  const v = $("evVideo"), s = $("rvmSnap");
  if (!v || !s) return;
  v.classList.toggle("hidden", name !== "video");
  s.classList.toggle("hidden", name !== "snap");
  $("capVideo").classList.toggle("hidden", name !== "video");
  $("capSnap").classList.toggle("hidden", name !== "snap");
  if (name === "video") v.play().catch(() => {}); else v.pause();
};
function eventRow(e, runId, full) {
  const img = e.snapshot ? `<img src="${snapshotUrl(runId, e.snapshot)}" onclick="openEvent('${e.event_id}', '${runId}', ${full ? "true" : "false"})">` : "";
  const cls = `<span class="cls"><span class="cls-dot"></span>${esc(e.risk_class)}</span>`;
  if (!full) {
    return `<tr class="${isFresh(e.event_id) ? "fresh" : ""}"><td>${e.event_id}</td><td>${num(e.start_s, 1)} s</td><td>${cls}${e.status === "active" ? ' <span class="tag red">ACTIVE</span>' : ""}</td>
      <td>${esc(e.participants)}</td><td>${pct(e.ml_probability)}</td><td class="small">${esc(e.cv_evidence)}</td><td>${ledCell(e)}</td><td>${img}</td></tr>`;
  }
  return `<tr class="rv-row ${e.verdict ? "v-" + e.verdict : "v-todo"}"><td>${e.event_id}</td><td>${num(e.start_s, 1)} s</td><td class="mono small">${esc(e.start_clock)}</td><td>${cls}</td>
    <td>${num(e.duration_s, 1)} s</td><td>${esc(e.participants)}</td><td>${pct(Number(e.ml_probability))}</td>
    <td class="small">${esc(e.cv_evidence)}</td><td>${ledCell(e)}</td><td>${img}</td><td>${reviewButtons(e)}</td></tr>`;
}
function ledCell(e) {
  if (!e.led_message) return "—";
  return `<span class="led-chip ${esc(e.led_kind)}">${esc(e.led_message)}</span>`;
}
function renderLiveEvents(s) {
  const ev = s.events || [];
  $("eventTag").textContent = ev.length;
  $("navEventCount").textContent = ev.length;
  $("eventTableLive").querySelector("tbody").innerHTML = ev.slice(0, 8).map((e) => eventRow(e, s.run_id, false)).join("");
  $("eventEmptyLive").classList.toggle("hidden", ev.length > 0);
}

// short H.264 clip of the event if it exists (plays in every browser), otherwise the original video
function videoSrc(e, from, to) {
  if (e.clip) return `/runs/${e.run_id || REVIEW.runId}/${e.clip}`;
  return `/${encodeURI(e.video || REVIEW.video)}#t=${from},${to}`;
}
window.openEvent = function (eventId, runId, review) {
  const list = review ? filteredEvents() : (state.events || []);
  const all = review ? REVIEW.events : list;
  const e = all.find((x) => String(x.event_id) === String(eventId));
  if (!e) return;
  REVIEW.open = review ? String(e.event_id) : null;
  const i = list.findIndex((x) => String(x.event_id) === String(eventId));
  const go = (k) => (k >= 0 && k < list.length ? `openEvent('${list[k].event_id}','${runId}',true)` : null);
  const clip = review ? (REVIEW.summary || {}).clip_name || "" : state.clip_name || "";
  reviewModal(e, {
    title: `${esc(e.risk_class)} <span class="muted">· event #${e.event_id}</span>`,
    sub: `${esc(clip)} · ${esc(e.start_clock)}`,
    pos: review && i >= 0 ? `${i + 1} of ${list.length}` : "",
    prev: review ? go(i - 1) : null, next: review ? go(i + 1) : null,
    decide: review ? (v) => `setVerdict('${e.event_id}','${v}')` : null,
    noteChange: review ? `saveNote('${e.event_id}')` : null,
    video: !!(review && REVIEW.video), runId,
  });
};

window.saveNote = async function (eventId) {
  const e = REVIEW.events.find((x) => String(x.event_id) === String(eventId));
  if (!e || !e.verdict) return;                                     // note is saved together with a verdict
  const note = $("reviewNote").value;
  const r = await post("/api/review", { run_id: REVIEW.runId, event_id: eventId, verdict: e.verdict, note });
  if (r.ok) { e.review_note = note; toast("Note saved"); if ($("decState")) $("decState").innerHTML = decisionState(e); }
};

window.setVerdict = async function (eventId, verdict, opts = {}) {
  const e = REVIEW.events.find((x) => String(x.event_id) === String(eventId));
  if (!e) return;
  const inModal = REVIEW.open === String(eventId) && !$("modal").classList.contains("hidden");
  const newVerdict = opts.exact ? verdict : (e.verdict === verdict && !inModal ? "" : verdict);   // click again in the table = clear
  const noteEl = $("reviewNote");
  const note = opts.note != null ? opts.note : ownNote(noteEl && inModal ? noteEl.value : (e.review_note || ""));
  const before = { verdict: e.verdict || "", note: e.review_note || "" };
  const r = await post("/api/review", { run_id: REVIEW.runId, event_id: eventId, verdict: newVerdict, note });
  if (!r.ok) { toast(r.error || "Could not save"); return; }
  e.verdict = newVerdict; e.review_note = note;
  renderReviewTable();
  if (!opts.undo) {
    toast(`Event #${eventId}: ${newVerdict ? VERDICT_TEXT[newVerdict] : "review cleared"}`,
      { action: { label: "Undo", fn: () => setVerdict(eventId, before.verdict, { exact: true, note: before.note, undo: true }) }, ms: 5000 });
  }
  if (inModal && newVerdict && !opts.undo) {                       // in the event window: open the next unchecked one
    const next = nextUncheckedEvent(eventId);
    if (next) setTimeout(() => openEvent(next.event_id, REVIEW.runId, true), 350);
    else { closeModal(); toast("All events in this view are checked ✓"); }
  }
  // update the "x reviewed" text of this run in the dropdown
  const run = RUNS.find((r) => r.run_id === REVIEW.runId);
  if (run) {
    run.n_reviews = r.n_reviews;
    const opt = [...$("runSelect").options].find((o) => o.value === REVIEW.runId);
    if (opt) opt.textContent = runLabel(run);
  }
  if ($("modalDecision") && REVIEW.open === String(eventId)) {
    $("modalDecision").innerHTML = decisionButtons(e, (v) => `setVerdict('${e.event_id}','${v}')`);
    $("decState").innerHTML = decisionState(e) + (inModal && newVerdict && !opts.undo ? ` <span class="muted">· opening the next one…</span>` : "");
  }
};

// ---------------- model inputs page ----------------
function renderInputs(s) {
  const st = s.settings;
  $("ruleList").innerHTML = `
    <li>Every ${st.ROW_INTERVAL_S} s a row is built from the most road users seen at once inside the road zones during the last ${st.ROW_COUNT_WINDOW_S} s (parked cars, sidewalk pedestrians and riders are not counted).</li>
    <li>If the road is empty, no row is sent (the model was trained only on accidents and would say Run-off-road).</li>
    <li><b>Smooth:</b> average the ML probabilities of the last ${st.SMOOTH_ROWS} rows.</li>
    <li><b>Stable:</b> the same top class ${st.STABLE_ROWS} rows in a row and ≥ ${pct(st.LED_MIN_PROB)} → LED advisory.</li>
    <li><b>Hold:</b> a message stays at least ${st.LED_MIN_HOLD_S} s, and stays on while its class is still the top one and ≥ ${pct(st.LED_KEEP_PROB)}; back to “${esc(st.DEFAULT_LED_MESSAGE)}” when nothing qualifies for 3 s.</li>
    <li><b>Registered event:</b> the CV check for a class is true for ${st.CV_HOLD_S} s <i>and</i> the latest ML row gives that class ≥ ${thresholdText(st, true)}.</li>
    <li><b>Virtual LED:</b> ${st.LED_SHOW_ML_ADVISORY ? "shows registered events first, otherwise the stable ML advisory." : `shows a registered event's message for ${st.EVENT_LED_HOLD_S} s (longer while it is still going on); a newer event takes over; otherwise “${esc(st.DEFAULT_LED_MESSAGE)}”. Steps 3–5 are shown on the dashboard only.`}</li>`;
  const w = s.row_window || {};
  $("windowTable").innerHTML = [["motorcycle (max so far)", w.motorcycle], ["light (max so far)", w.light], ["heavy (max so far)", w.heavy],
    ["pedestrian on road (max)", w.pedestrian], ["road users in turning area", w.turning_area]]
    .map(([k, v]) => `<tr><td>${k}</td><td>${v ?? 0}</td></tr>`).join("")
    + `<tr><td>road_type_group</td><td>${(w.turning_area > 0) ? "Intersection_Junction" : esc(s.scene ? s.scene.road_type : "—")}</td></tr>`;
  const rows = s.rows_tail || [];
  $("rowsTable").querySelector("tbody").innerHTML = rows.map((r) => `<tr>
    <td>${r.video_s}</td><td class="mono">${r.clock}</td><td>${r.sent_to_ml ? "yes" : "<span class='muted'>empty</span>"}</td><td>${r.road_type_group}</td>
    <td>${r.motorcycle_count}</td><td>${r.total_light_vehicles}</td><td>${r.total_heavy_vehicles}</td><td>${r.has_pedestrian}</td>
    <td>${pct(r.p_head_on === "" ? null : r.p_head_on)}</td><td>${pct(r.p_pedestrian === "" ? null : r.p_pedestrian)}</td>
    <td>${pct(r.p_rear_end === "" ? null : r.p_rear_end)}</td><td>${pct(r.p_run_off_road === "" ? null : r.p_run_off_road)}</td>
    <td>${pct(r.p_side_impact === "" ? null : r.p_side_impact)}</td>
    <td>${short(r.raw_top_class)}</td><td>${short(r.smoothed_top_class)}</td><td>${short(r.stable_class)}</td><td class="small">${esc(r.led_message)}</td></tr>`).join("");
}

// ---------------- camera page ----------------
function renderCamera(s) {
  if (!s.scene) { $("camInfo").innerHTML = '<div class="muted">Start a clip to see its details.</div>'; $("zoneInfo").innerHTML = ""; return; }
  $("camTitle").textContent = s.scene.clip_name;
  const items = [["Camera", s.scene.clip_name], ["Video file", s.video], ["Recording start", s.scene.start_time],
    ["Time source", s.scene.time_source], ["Province", s.scene.province], ["Weather", s.scene.weather],
    ["Default road type", s.scene.road_type], ["Frame size", s.frame_size], ["Video FPS", s.fps_video],
    ["Duration", mmss(s.duration_s)], ["Device", s.device], ["Run folder", "runs/" + s.run_id]];
  $("camInfo").innerHTML = items.map(([k, v]) => `<div><div class="mini-label">${k.toUpperCase()}</div><div class="v">${esc(v)}</div></div>`).join("");
  const z = s.zones || { road: [], safe: [] };
  const prev = $("zonePreview");
  if (prev.dataset.clip !== s.clip_key) { prev.src = "/api/zone_preview/" + s.clip_key; prev.dataset.clip = s.clip_key; }
  $("zoneInfo").innerHTML =
    z.road.map((r) => `<div class="zone ${r.turning_area ? "turn" : "road"}"><b>${esc(r.name)}</b><div class="muted small">${r.turning_area ? "Road · turning / junction area (side-impact check, road type = Intersection_Junction)" : "Road lane"}${r.has_direction ? " · traffic direction set (head-on check)" : ""} · counted</div></div>`).join("")
    + z.safe.map((n) => `<div class="zone safe"><b>${esc(n)}</b><div class="muted small">Safe area · pedestrians here are not counted · vehicle entering = run-off-road check</div></div>`).join("")
    + `<div class="zone"><b>Everything else</b><div class="muted small">Outside · stopped vehicles become PARKED · not counted</div></div>`;
}

// ---------------- event review page ----------------
function runLabel(r) {
  const t = r.run_time || "";                                       // YYYYMMDD_HHMMSS
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const when = t.length === 15 ? `${Number(t.slice(6, 8))} ${months[Number(t.slice(4, 6)) - 1]} ${t.slice(9, 11)}:${t.slice(11, 13)}` : t;
  const from = r.start_seconds || 0;
  const stopped = from > 0 ? ` · (debug ${mmss(from)}–${mmss(from + r.processed_seconds)})`
    : (r.whole_clip ? "" : ` · (stopped at ${mmss(r.processed_seconds)})`);
  const model = r.ml_model && r.ml_model !== "smote" ? ` · ${r.ml_model_name || r.ml_model}` : "";
  return `${r.clip_name} · ${when}${model} · ${r.events_total} events · ${r.n_reviews} reviewed${stopped}`;
}
let lastAutoRun = null;     // the Overview run we already jumped to once
let RUNS = [];              // runs shown in the dropdown
async function loadRuns() {
  const runs = await (await fetch("/api/runs")).json();
  RUNS = runs;
  const sel = $("runSelect");
  const keep = sel.value;
  sel.innerHTML = runs.map((r) => `<option value="${r.run_id}">${esc(runLabel(r))}</option>`).join("");
  // 1st choice: the clip that is playing / just finished on the Overview (the sidebar badge counts its events)
  const live = state.run_id && runs.some((r) => r.run_id === state.run_id) ? state.run_id : null;
  if (live && live !== lastAutoRun) { sel.value = live; lastAutoRun = live; }
  else if (keep && runs.some((r) => r.run_id === keep)) sel.value = keep;   // keep what you picked
  else if (runs.length) sel.value = runs[0].run_id;                          // otherwise the newest run
  if (runs.length) loadRun(sel.value);
  else { $("runTitle").textContent = "No runs yet"; $("eventTableRun").querySelector("tbody").innerHTML = ""; }
}
$("runSelect").onchange = () => loadRun($("runSelect").value);
async function loadRun(runId) {
  const data = await (await fetch("/api/run/" + runId)).json();
  REVIEW = { runId, video: data.video || "", events: data.events || [], summary: data.summary || {} };
  const s = REVIEW.summary;
  $("runTitle").textContent = (s.clip_name || runId);
  $("runInfo").textContent = `${runId} · ${s.ml_model_name || "LightGBM + SMOTE"} · ${s.device || ""}`;
  renderReviewTable();
  loadDebugRunoff(runId);
}

// ---------------- DEBUG (temporary): Run-off-road + Head-on CV episodes ----------------
let DEBUG_EPISODES = [];
async function loadDebugRunoff(runId) {
  DEBUG_EPISODES = await (await fetch("/api/debug_episodes/" + runId)).json();
  $("debugRunoffCard").classList.toggle("hidden", DEBUG_EPISODES.length === 0);
  $("debugRunoffTag").textContent = DEBUG_EPISODES.length;
  $("debugRunoffTable").querySelector("tbody").innerHTML = DEBUG_EPISODES.map((e) => `<tr>
    <td>${e.episode}</td><td>${short(e.risk_class)}</td><td>${num(e.start_s, 1)} s</td><td class="mono small">${esc(e.start_clock)}</td><td>${esc(e.vehicle)}</td>
    <td class="small">${esc(e.cv_evidence)}</td><td>${e.ml_max === "" ? "—" : pct(Number(e.ml_max))}</td><td class="small mono">${esc(e.ml_row)}</td>
    <td class="small">${e.became_event === "1" ? '<span class="tag red">EVENT</span>' : esc(e.result)}</td>
    <td><img src="${snapshotUrl(runId, e.snapshot)}" onclick="openDebugEpisode('${e.key}')"></td></tr>`).join("");
}
window.openDebugEpisode = function (key) {
  const e = DEBUG_EPISODES.find((x) => x.key === key);
  if (!e) return;
  const from = Math.max(0, Number(e.start_s) - 3), to = Number(e.end_s || e.start_s) + 3;
  const video = REVIEW.video ? `<div class="mini-label" style="margin-top:14px">VIDEO AT THAT MOMENT (${mmss(from)} – ${mmss(to)})</div>
    <video id="evVideo" controls muted src="${videoSrc(e, from, to)}" style="width:100%;border-radius:8px;background:#000"></video>` : "";
  const rows = ["start_s", "end_s", "start_clock", "vehicle", "track_ids", "cv_evidence", "ml_max", "ml_row", "result"]
    .map((k) => `<tr><td>${k}</td><td>${esc(e[k])}</td></tr>`).join("");
  $("modalBody").innerHTML = `<h2 style="margin:0 0 12px">DEBUG · ${esc(e.risk_class)} CV episode #${e.episode}</h2>
    <img src="${snapshotUrl(REVIEW.runId, e.snapshot)}">${video}<table class="kv" style="margin-top:14px">${rows}</table>`;
  $("modal").classList.remove("hidden");
  const v = $("evVideo");
  if (v) v.addEventListener("loadedmetadata", () => v.play().catch(() => {}), { once: true });
};
function renderReviewTable() {
  const s = REVIEW.summary || {};
  const ev = REVIEW.events;
  const n = (v) => ev.filter((e) => e.verdict === v).length;
  const judged = n("correct") + n("wrong");
  $("runStrip").innerHTML = [["Processed", mmss(s.processed_seconds) + " / " + mmss(s.video_seconds)], ["Events", ev.length],
    ["Reviewed", `${n("correct") + n("wrong") + n("unsure")} / ${ev.length}`], ["Agree", n("correct")], ["Disagree", n("wrong")],
    ["Unsure", n("unsure")], ["Precision", judged ? pct(n("correct") / judged) : "—"]]
    .map(([k, v]) => `<div><b>${v ?? "—"}</b>${k}</div>`).join("");
  // filters: risk class + review state
  const fc = $("fClass"), keep = fc.value;
  const classes = [...new Set(ev.map((e) => e.risk_class))];
  fc.innerHTML = `<option value="">All risk classes</option>` + classes.map((c) =>
    `<option value="${esc(c)}">${esc(c)} (${ev.filter((e) => e.risk_class === c).length})</option>`).join("");
  fc.value = classes.includes(keep) ? keep : "";
  const shown = filteredEvents();
  $("filterInfo").textContent = shown.length === ev.length ? `${ev.length} events` : `showing ${shown.length} of ${ev.length} events`;
  const todo = ev.filter((e) => !e.verdict).length;
  $("btnNextUnchecked").textContent = todo ? `Next unchecked (${todo} left)` : "All checked ✓";
  $("btnNextUnchecked").disabled = todo === 0;
  $("eventTableRun").querySelector("tbody").innerHTML = shown.map((e) => eventRow(e, REVIEW.runId, true)).join("");
  $("eventEmptyRun").textContent = ev.length ? "No events match this filter." : "No events in this run.";
  $("eventEmptyRun").classList.toggle("hidden", shown.length > 0);
}
function filteredEvents() {
  const c = $("fClass").value, v = $("fVerdict").value;
  return REVIEW.events.filter((e) => (!c || e.risk_class === c)
    && (!v || (v === "todo" ? !e.verdict : e.verdict === v)));
}
function nextUncheckedEvent(afterId) {
  const list = filteredEvents().filter((e) => !e.verdict || String(e.event_id) === String(afterId));
  const todo = list.filter((e) => !e.verdict);
  const i = list.findIndex((e) => String(e.event_id) === String(afterId));
  return todo.find((e) => list.indexOf(e) > i) || todo[0] || REVIEW.events.find((e) => !e.verdict);
}
$("fClass").onchange = renderReviewTable;
$("fVerdict").onchange = renderReviewTable;
$("btnNextUnchecked").onclick = () => {
  const next = filteredEvents().find((e) => !e.verdict) || REVIEW.events.find((e) => !e.verdict);
  if (next) openEvent(next.event_id, REVIEW.runId, true); else toast("All events of this run are checked ✓");
};

// ---------------- review sample page ----------------
let SAMPLE = { items: [], open: null };
function sampleButtons(e) { return verdictSeg(e, (v) => `setSampleVerdict(${e.sample_no},'${v}')`); }
async function loadSample() {
  const data = await (await fetch("/api/sample?model=" + MODEL)).json();
  SAMPLE.items = data.items || [];
  $("samplePerClass").textContent = data.per_class;
  $("sampleBanner").classList.toggle("hidden", data.current || SAMPLE.items.length === 0);
  renderSample();
}
function renderSample() {
  const items = SAMPLE.items;
  const done = items.filter((e) => e.verdict).length;
  $("navSampleCount").textContent = items.length ? `${done}/${items.length}` : "—";
  $("sampleTag").textContent = `${done} / ${items.length} checked`;
  $("btnSampleNext").textContent = done === 0 ? "Start checking" : (done < items.length ? "Next unchecked" : "All checked ✓");
  const perClass = CLASSES.map((c) => {
    const ev = items.filter((e) => e.risk_class === c);
    if (!ev.length) return null;
    const ok = ev.filter((e) => e.verdict === "correct").length, bad = ev.filter((e) => e.verdict === "wrong").length;
    return [short(c), `${ev.filter((e) => e.verdict).length}/${ev.length}`, ok + bad ? `precision ${pct(ok / (ok + bad))}` : "precision —"];
  }).filter(Boolean);
  $("sampleStrip").innerHTML = perClass.map(([c, n, p]) => `<div><b>${n}</b>${c} · ${p}</div>`).join("");
  $("sampleTable").querySelector("tbody").innerHTML = items.map((e) => `<tr class="rv-row ${e.verdict ? "v-" + e.verdict : "todo v-todo"}">
    <td>${e.sample_no}</td><td><span class="cls"><span class="cls-dot"></span>${esc(e.risk_class)}</span></td>
    <td>${esc(e.clip_name)}<div class="muted small">event #${e.event_id}</div></td><td>${mmss(e.start_s)}</td>
    <td class="mono small">${esc(e.start_clock)}</td><td>${esc(e.participants)}</td><td>${pct(Number(e.ml_probability))}</td>
    <td class="small">${esc(e.cv_evidence)}</td>
    <td>${e.snapshot ? `<img src="${snapshotUrl(e.run_id, e.snapshot)}" onclick="openSample(${e.sample_no})">` : ""}</td>
    <td>${sampleButtons(e)}</td></tr>`).join("");
  $("sampleEmpty").classList.toggle("hidden", items.length > 0);
}
window.openSample = function (no) {
  const i = SAMPLE.items.findIndex((x) => Number(x.sample_no) === Number(no));
  if (i < 0) return;
  const e = SAMPLE.items[i];
  SAMPLE.open = e.sample_no;
  const done = SAMPLE.items.filter((x) => x.verdict).length;
  const go = (k) => (k >= 0 && k < SAMPLE.items.length ? `openSample(${SAMPLE.items[k].sample_no})` : null);
  reviewModal(e, {
    title: `${esc(e.risk_class)} <span class="muted">· sample ${e.sample_no}</span>`,
    sub: `${esc(e.clip_name)} · event #${e.event_id} · ${esc(e.start_clock)} · ${done} of ${SAMPLE.items.length} checked`,
    pos: `${i + 1} of ${SAMPLE.items.length}`, prev: go(i - 1), next: go(i + 1),
    decide: (v) => `setSampleVerdict(${e.sample_no},'${v}')`, video: true, runId: e.run_id,
  });
};
window.setSampleVerdict = async function (no, verdict, opts = {}) {
  const e = SAMPLE.items.find((x) => Number(x.sample_no) === Number(no));
  if (!e) return;
  const inModal = SAMPLE.open === e.sample_no && !$("modal").classList.contains("hidden");
  const newVerdict = opts.exact ? verdict : (e.verdict === verdict && !inModal ? "" : verdict);   // click again in the table = clear
  const note = opts.note != null ? opts.note : ownNote(inModal ? $("reviewNote").value : (e.review_note || ""));
  const before = { verdict: e.verdict || "", note: e.review_note || "" };
  const r = await post("/api/review", { run_id: e.run_id, event_id: e.event_id, verdict: newVerdict, note });
  if (!r.ok) { toast(r.error || "Could not save"); return; }
  e.verdict = newVerdict; e.review_note = note;
  renderSample();
  if (!opts.undo) {
    toast(`Sample ${no}: ${newVerdict ? VERDICT_TEXT[newVerdict] : "review cleared"}`,
      { action: { label: "Undo", fn: () => setSampleVerdict(no, before.verdict, { exact: true, note: before.note, undo: true }) }, ms: 5000 });
  }
  if (inModal && !opts.undo) {
    $("modalDecision").innerHTML = decisionButtons(e, (v) => `setSampleVerdict(${e.sample_no},'${v}')`);
    $("decState").innerHTML = decisionState(e) + ` <span class="muted">· opening the next one…</span>`;
    const next = nextUnchecked(e.sample_no);
    if (next) setTimeout(() => openSample(next.sample_no), 350);
    else { closeModal(); toast("All sample events checked — see Evaluation / Open report"); }
  }
};
function nextUnchecked(afterNo) {
  const items = SAMPLE.items;
  return items.find((x) => !x.verdict && Number(x.sample_no) > Number(afterNo || 0)) || items.find((x) => !x.verdict);
}
$("btnSampleNext").onclick = () => {
  const next = nextUnchecked(0);
  if (next) openSample(next.sample_no); else toast("All sample events are checked");
};
$("btnSampleNew").onclick = async () => {
  if (!confirm("Draw a new random sample from the newest runs? Verdicts you already made stay saved in the runs.")) return;
  const r = await post("/api/sample/new", { model: MODEL });
  SAMPLE.items = r.items || [];
  $("sampleBanner").classList.toggle("hidden", r.current || SAMPLE.items.length === 0);
  renderSample();
  toast(`New sample: ${SAMPLE.items.length} events`);
};
document.addEventListener("keydown", (ev) => {
  if ($("modal").classList.contains("hidden")) return;
  if (ev.key === "Escape") { closeModal(); return; }
  if (document.activeElement && document.activeElement.id === "reviewNote") return;   // typing a note
  if ((ev.key === "v" || ev.key === "V") && $("evVideo") && $("rvmSnap")) {
    rvmTab($("evVideo").classList.contains("hidden") ? "video" : "snap"); return;
  }
  const v = { "1": "correct", "2": "wrong", "3": "unsure" }[ev.key];
  const step = { ArrowLeft: -1, ArrowRight: 1 }[ev.key];
  if (SAMPLE.open != null) {                                    // Review sample window
    if (v) setSampleVerdict(SAMPLE.open, v);
    if (step) {
      const i = SAMPLE.items.findIndex((x) => Number(x.sample_no) === Number(SAMPLE.open));
      const j = Math.min(SAMPLE.items.length - 1, Math.max(0, i + step));
      if (j !== i) openSample(SAMPLE.items[j].sample_no);
    }
  } else if (REVIEW.open != null) {                             // Event review window
    if (v) setVerdict(REVIEW.open, v);
    if (step) {
      const list = filteredEvents();
      const i = list.findIndex((x) => String(x.event_id) === REVIEW.open);
      const j = Math.min(list.length - 1, Math.max(0, i + step));
      if (i >= 0 && j !== i) openEvent(list[j].event_id, REVIEW.runId, true);
    }
  }
});

// ---------------- evaluation page ----------------
$("btnEval").onclick = loadEvaluation;
async function loadEvaluation() {
  const ev = await (await fetch("/api/evaluation?model=" + MODEL)).json();
  const clips = ev.clips || [];
  const o = ev.overall || {};
  const P = (x) => (x == null ? "—" : pct(x));
  // which runs this page uses
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const days = [...new Set(clips.map((c) => { const t = String(c.run_id).slice(-15); return t.length === 15 ? `${Number(t.slice(6, 8))} ${months[Number(t.slice(4, 6)) - 1]}` : ""; }).filter(Boolean))];
  $("evalMeta").innerHTML = clips.length
    ? `<b>${esc(ev.ml_model_name || MODEL_NAMES[MODEL] || "")}</b> · ${clips.length} runs (newest whole-clip run per clip) · run ${esc(days.join(", "))} · ${o.video_hours ?? "—"} h of video · computed ${esc(ev.generated || "")}`
    : `<b>${esc(MODEL_NAMES[MODEL] || "")}</b> · no whole-clip runs with this model yet`;
  const judged = (o.correct || 0) + (o.wrong || 0);
  const allChecked = o.events > 0 && o.reviewed >= o.events;
  const cards = [
    [allChecked ? "Precision" : "Precision (estimate)", P(o.precision),
      o.precision == null ? "no events checked yet"
        : `the reviewer agreed with ${o.correct} of ${judged} warnings` + (allChecked ? " · every event checked"
          : (o.range_low != null && o.range_low !== o.range_high ? ` · 95 % range ${P(o.range_low)}–${P(o.range_high)}` : "") + ` · ${o.reviewed} of ${o.events} checked`)],
    ["Checked events", `${o.reviewed || 0} / ${o.events || 0}`, `${o.correct || 0} agree · ${o.wrong || 0} disagree · ${o.unsure || 0} unsure`],
    ["Calmer LED", P(o.flicker_reduction), `${o.old_rule_led_changes_per_min ?? "—"} → ${o.led_changes_per_min ?? "—"} message changes per minute (old rule → new)`],
    ["Classes confirmed", (ev.classes_confirmed || []).length + " / 5", `risk classes with at least one agreed event · ${(ev.classes_with_events || []).length} had events`],
  ];
  $("evalCards").innerHTML = cards.map(([k, v, d]) => `<div class="metric"><div class="mini-label">${k.toUpperCase()}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");
  $("evalClipTable").querySelector("tbody").innerHTML = clips.map((c) => `<tr><td><b>${esc(c.clip_name)}</b><div class="muted small">${esc(c.run_id)}</div></td>
    <td>${c.minutes}</td><td>${c.avg_fps ?? "—"}</td><td>${c.old_rule_led_changes_per_min}</td><td>${c.led_changes_per_min}</td><td>${P(c.flicker_reduction)}</td>
    <td>${c.cv_episodes}</td><td>${c.events}</td><td>${c.reviewed} / ${c.events}</td><td>${c.correct}</td><td>${c.wrong}</td><td>${c.unsure}</td>
    <td><b>${P(c.precision)}</b></td></tr>`).join("")
    || `<tr><td colspan="13" class="empty">No whole-clip runs yet.</td></tr>`;
  const R = (r) => r.range_low == null ? "—" : (r.range_low === r.range_high ? "exact" : `${P(r.range_low)}–${P(r.range_high)}`);
  $("evalClassTable").querySelector("tbody").innerHTML = (ev.by_class || []).map((r) => `<tr><td><b>${r.risk_class}</b></td>
    <td>${r.cv_episodes}</td><td>${r.events}</td><td>${r.reviewed}</td><td>${r.correct}</td><td>${r.wrong}</td><td>${r.unsure}</td>
    <td><b>${P(r.precision)}</b></td><td class="muted">${R(r)}</td></tr>`).join("")
    + `<tr><td><b>${allChecked ? "ALL (every event checked)" : "ALL (weighted estimate)"}</b></td><td>${o.cv_episodes ?? ""}</td><td>${o.events || 0}</td><td>${o.reviewed || 0}</td><td>${o.correct || 0}</td><td>${o.wrong || 0}</td><td>${o.unsure || 0}</td><td><b>${P(o.precision)}</b></td><td class="muted">${R(o)}</td></tr>`;
}

// ---------------- start ----------------
loadModels().then(loadClips).then(poll).then(refreshSampleCount);
