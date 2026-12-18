// UVDAR calibrator page: polls /api/state, posts actions, shows /stream.mjpg.
// All calibration logic lives on the server; this only draws its state.
"use strict";

const $ = (id) => document.getElementById(id);
const POLL_MS = 500;
const POLL_HIDDEN_MS = 3000;

let state = null;
let toastTimer = null;
let topicsLoaded = 0;
let quitting = false;
let lastActiveCamera = undefined;
let lastCalibrationId = undefined; // undefined until the first state arrives
let wasSolving = false;

// ---------------------------------------------------------------------------
// Server calls
// ---------------------------------------------------------------------------

async function post(path, body = {}) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  let data = {};
  try { data = await response.json(); } catch (_e) { /* not JSON */ }
  if (!response.ok || data.ok === false) {
    const err = new Error(data.error || `${response.status} ${response.statusText}`);
    err.confirm = Boolean(data.confirm);
    throw err;
  }
  return data;
}

// Run an action, show its message (or error), refresh the state right away.
async function act(path, body = {}, { quiet = false } = {}) {
  try {
    const data = await post(path, body);
    if (!quiet && data.message) toast(data.message);
    return data;
  } catch (err) {
    if (err.confirm && window.confirm(err.message)) {
      return act(path, { ...body, force: true }, { quiet });
    }
    if (!err.confirm) toast(err.message, true);
    return null;
  } finally {
    poll(true);
  }
}

function toast(text, isError = false) {
  const el = $("toast");
  el.textContent = text;
  el.classList.toggle("error", isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, isError ? 7000 : 3500);
}

// ---------------------------------------------------------------------------
// Polling
// ---------------------------------------------------------------------------

let pollTimer = null;
let polling = false;

async function poll(now = false) {
  if (quitting) return;
  if (now) {
    clearTimeout(pollTimer);
  }
  if (polling) {
    if (now) pollTimer = setTimeout(() => poll(), 100);
    return;
  }
  polling = true;
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error(response.statusText);
    state = await response.json();
    render(state);
  } catch (_err) {
    setStatus("Lost connection to the calibrator; retrying...", true);
  } finally {
    polling = false;
    clearTimeout(pollTimer);
    pollTimer = setTimeout(() => poll(), document.hidden ? POLL_HIDDEN_MS : POLL_MS);
  }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function setStatus(text, warn = false) {
  const el = $("status");
  el.textContent = text;
  el.classList.toggle("warn", warn);
}

// Only overwrite an input the user is not editing.
function setValue(el, value) {
  if (document.activeElement !== el && String(el.value) !== String(value)) el.value = value;
}

function render(s) {
  setStatus(s.status, s.capture.stale);
  const rosError = $("ros-error");
  rosError.hidden = !s.ros.error;
  rosError.textContent = s.ros.error || "";

  renderCameras(s);
  renderSettings(s);
  renderView(s);
  renderReadiness(s);
  renderCoverage(s);
  renderCalibration(s);
}

function renderCameras(s) {
  const cams = s.cameras;
  const chip = $("camera-chip");
  const dot = $("camera-dot");
  const topic = s.capture.topic;
  if (cams && cams.active) {
    chip.textContent = `${cams.active.kind}: ${cams.active.label}`;
    dot.className = "dot " + (cams.driver_running ? "on" : "warn");
    if (!cams.driver_running) chip.textContent += " (driver not running)";
  } else if (topic) {
    chip.textContent = topic;
    dot.className = "dot on";
  } else {
    chip.textContent = cams && cams.busy ? "Starting camera..." : "Choose camera";
    dot.className = "dot";
  }
  $("no-camera").hidden = Boolean(topic || (cams && (cams.active || cams.busy)));
  setValue($("topic-input"), topic || "");

  // Open the camera dialog when there is no camera and close it once one
  // runs -- only on a change, so the user can still open or close it by hand.
  const activeKey = cams && cams.active
    ? `${cams.active.kind}:${cams.active.identifier}` : (topic || "");
  // Undecided while the first scan or a camera start is still running.
  const settled = !cams || (cams.scanned && !cams.busy);
  if (activeKey !== lastActiveCamera && (activeKey || settled)) {
    lastActiveCamera = activeKey;
    if (activeKey) closeCameraDialog();
    else openCameraDialog();
  }

  if (!cams) {
    $("camera-message").textContent = "Camera management is off; using an image topic.";
    $("camera-list").innerHTML = "";
    $("manual-camera").hidden = true;
    $("camera-list-head").hidden = true;
    $("other-camera").open = true;
    return;
  }
  $("camera-message").textContent = cams.busy ? "Working..." : cams.message;
  $("camera-message").hidden = !$("camera-message").textContent;
  $("scan-button").disabled = cams.busy;
  setValue($("manual-suffix"), $("manual-suffix").value || cams.suffix);

  const list = $("camera-list");
  const key = JSON.stringify([cams.detections, cams.active, cams.busy, cams.scanned]);
  if (list.dataset.key === key) return;
  list.dataset.key = key;
  list.textContent = "";
  if (!cams.scanned) {
    list.innerHTML = '<p class="muted">Looking for cameras...</p>';
    return;
  }
  const rows = [];
  for (const det of cams.detections) {
    for (const dev of det.devices) rows.push({ kind: det.kind, ...dev });
  }
  const isActive = (row) => cams.active && cams.active.kind === row.kind
    && cams.active.identifier === row.identifier;
  // A camera started by identifier that the scan cannot see still gets a
  // row, so its Restart and Stop are where they always are.
  if (cams.active && !rows.some(isActive)) {
    rows.unshift({ ...cams.active, detail: "started by identifier (not detected)" });
  }
  for (const row of rows) {
    const active = isActive(row);
    const item = document.createElement("div");
    item.className = "camera-item" + (active ? " active" : "");
    const what = document.createElement("div");
    what.className = "what";
    const label = document.createElement("div");
    label.textContent = `${row.kind}: ${row.label}`;
    what.appendChild(label);
    if (row.detail) {
      const detail = document.createElement("div");
      detail.className = "muted small";
      detail.textContent = row.detail;
      what.appendChild(detail);
    }
    item.appendChild(what);
    const button = (text, cls, onClick) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = text;
      if (cls) b.className = cls;
      b.disabled = cams.busy;
      b.addEventListener("click", onClick);
      item.appendChild(b);
      return b;
    };
    if (active) {
      const badge = document.createElement("span");
      badge.className = "in-use";
      badge.textContent = "In use";
      item.appendChild(badge);
      button("Restart", "", () => startCamera(row.kind, row.identifier)).id = "restart-camera-button";
      button("Stop", "danger", () => act("/api/cameras/stop")).id = "stop-camera-button";
    } else {
      button("Use this camera", "primary", () => startCamera(row.kind, row.identifier));
    }
    list.appendChild(item);
  }
  if (!rows.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No camera detected.";
    list.appendChild(p);
  }
  for (const det of cams.detections) {
    if (det.error && !det.devices.length) {
      const p = document.createElement("p");
      p.className = "muted small";
      p.textContent = `${det.kind}: ${det.error}`;
      list.appendChild(p);
    }
  }
}

function renderSettings(s) {
  const st = s.settings;
  setValue($("n-sq-x"), st.n_sq_x);
  setValue($("n-sq-y"), st.n_sq_y);
  setValue($("spacing"), st.spacing_mm);
  for (const radio of document.querySelectorAll('input[name="pattern"]')) {
    radio.checked = radio.value === st.pattern;
  }
  $("mirror").checked = st.mirror;

  const capture = $("capture-button");
  capture.textContent = s.capture.running ? "Pause capture" : "Start capture";
  capture.classList.toggle("primary", !s.capture.running);
  capture.disabled = s.calibration.solving;
}

function renderView(s) {
  const v = s.view;
  const n = s.samples.length;
  $("caption").textContent = v.caption;
  $("live-button").hidden = v.mode === "live";
  $("prev-button").disabled = !n;
  $("next-button").disabled = !n;
  $("delete-button").disabled = !n || v.mode !== "sample" || s.calibration.solving;
  const fv = $("forward-view");
  fv.disabled = !s.calibration.calibrated;
  fv.checked = v.forward_view;
  $("fov").disabled = !v.forward_view;
  setValue($("fov"), v.hfov);
}

// Brand colours (style.css has the names): Sky Blue when an axis is covered,
// Land Orange while it still needs views.
const BRAND = {
  black: "#1B1D1A", grey: "#939297", greyText: "#54535A", greyLine: "#D4D4D4",
  greyBg: "#FDFDFD", sky: "#8EE1EF", skyDark: "#3D727A", orange: "#FF6927", orangeDark: "#BB3E07",
};

function progressColor(p) {
  return p >= 1 ? BRAND.sky : BRAND.orange;
}

function renderReadiness(s) {
  const r = s.readiness;
  const verdict = $("verdict");
  verdict.textContent = r.verdict;
  verdict.classList.toggle("ready", r.goodenough);
  $("action").textContent = r.action;
  $("detail").textContent = r.detail;

  const bars = $("bars");
  const key = JSON.stringify(r.progress);
  if (bars.dataset.key === key) return;
  bars.dataset.key = key;
  bars.textContent = "";
  for (const { name, lo, hi, p } of r.progress) {
    const label = document.createElement("span");
    label.className = "name";
    label.textContent = name;
    const track = document.createElement("span");
    track.className = "track";
    const fill = document.createElement("span");
    fill.className = "fill";
    // X/Y show the span the samples cover; Size/Skew are scored against a
    // target maximum, so they fill by progress instead.
    let from = 0;
    let to = Math.min(p, 1);
    if (!["size", "skew"].includes(name.trim().toLowerCase())) {
      from = Math.max(0, Math.min(1, lo));
      to = Math.max(0, Math.min(1, hi));
    }
    if (to > from) {
      fill.style.left = `${from * 100}%`;
      fill.style.width = `${(to - from) * 100}%`;
      fill.style.background = progressColor(p);
      track.appendChild(fill);
    }
    const pct = document.createElement("span");
    pct.className = "pct";
    pct.textContent = `${Math.round(p * 100)}%`;
    bars.append(label, track, pct);
  }
}

// Along the Sky Blue scale, light (#B0EBF6) to dark (#2C565D): orange is the guide's.
function skewColor(skew) {
  const t = Math.max(0, Math.min(1, skew));
  const mix = (a, b) => Math.round(a + (b - a) * t);
  return `rgb(${mix(0xb0, 0x2c)}, ${mix(0xeb, 0x56)}, ${mix(0xf6, 0x5d)})`;
}

const SVG_NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs, text) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== undefined) el.textContent = text;
  return el;
}

// Where the accepted samples are in the image: dot size ~ apparent board
// size, color ~ skew; the ring is where the guide wants the next one.
function renderCoverage(s) {
  const root = $("coverage");
  const key = JSON.stringify([s.samples, s.guide, s.view.index, s.view.mode]);
  if (root.dataset.key === key) return;
  root.dataset.key = key;
  root.textContent = "";
  const x0 = 24, y0 = 16, x1 = 306, y1 = 162;
  root.appendChild(svg("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0, fill: BRAND.greyBg, stroke: BRAND.greyLine }));
  for (const f of [1 / 3, 2 / 3]) {
    const x = x0 + f * (x1 - x0), y = y0 + f * (y1 - y0);
    root.appendChild(svg("line", { x1: x, y1: y0, x2: x, y2: y1, stroke: BRAND.greyLine, "stroke-dasharray": "3 3" }));
    root.appendChild(svg("line", { x1: x0, y1: y, x2: x1, y2: y, stroke: BRAND.greyLine, "stroke-dasharray": "3 3" }));
  }
  const small = { "font-size": 9, fill: BRAND.greyText, "font-family": "Geist Mono, monospace" };
  root.appendChild(svg("text", { ...small, x: (x0 + x1) / 2, y: 175, "text-anchor": "middle" }, "left \u2192 right (X)"));
  root.appendChild(svg("text", { ...small, x: 12, y: (y0 + y1) / 2, "text-anchor": "middle",
    transform: `rotate(-90 12 ${(y0 + y1) / 2})` }, "top \u2192 bottom (Y)"));
  root.appendChild(svg("circle", { cx: x0 + 5, cy: 7, r: 4, fill: skewColor(0) }));
  root.appendChild(svg("text", { ...small, x: x0 + 12, y: 10 }, "low skew"));
  root.appendChild(svg("circle", { cx: x0 + 70, cy: 7, r: 4, fill: skewColor(1) }));
  root.appendChild(svg("text", { ...small, x: x0 + 77, y: 10 }, "high skew"));
  root.appendChild(svg("text", { ...small, x: x1, y: 10, "text-anchor": "end" }, `${s.samples.length} accepted`));

  if (!s.samples.length) {
    root.appendChild(svg("text", { "font-size": 11, fill: BRAND.greyText, x: (x0 + x1) / 2, y: y1 - 12,
      "text-anchor": "middle" }, "No accepted samples yet"));
  }
  s.samples.forEach((sample, i) => {
    const clamp = (v) => Math.max(0, Math.min(1, v));
    const x = x0 + clamp(sample.x) * (x1 - x0);
    const y = y0 + clamp(sample.y) * (y1 - y0);
    const r = Math.max(3, Math.min(11, 3 + 18 * Math.max(0, sample.size)));
    const selected = s.view.mode === "sample" && s.view.index === i;
    const dot = svg("circle", { cx: x, cy: y, r, fill: skewColor(sample.skew),
      stroke: selected ? BRAND.black : BRAND.skyDark, "stroke-width": selected ? 2.5 : 1 });
    dot.style.cursor = "pointer";
    dot.appendChild(svg("title", {}, `Sample ${i + 1}`));
    dot.addEventListener("click", () => act("/api/view", { index: i }, { quiet: true }));
    root.appendChild(dot);
  });
  if (s.guide) {
    const gx = x0 + s.guide.x * (x1 - x0), gy = y0 + s.guide.y * (y1 - y0);
    root.appendChild(svg("circle", { cx: gx, cy: gy, r: 10, fill: "none", stroke: BRAND.orange, "stroke-width": 3 }));
    root.appendChild(svg("text", { "font-size": 9, "font-family": "Geist Mono, monospace", fill: BRAND.orangeDark, x: gx, y: gy - 14,
      "text-anchor": "middle" }, "next"));
  }
}

function renderCalibration(s) {
  const c = s.calibration;
  const n = s.samples.length;
  const cal = $("calibrate-button");
  cal.disabled = !n || c.solving;
  cal.textContent = c.solving ? "Calibrating..." : "CALIBRATE";
  cal.classList.toggle("ready", s.readiness.goodenough);
  $("plots-button").disabled = !c.calibrated;
  $("clear-button").disabled = !n || c.solving;
  $("export-button").disabled = !c.calibrated || c.solving;
  const name = $("export-name");
  name.disabled = !c.calibrated;
  // Follow the suggestion until the user types a name; another camera brings
  // a new suggestion, replacing whatever was typed for the previous one.
  if (name.dataset.suggested !== c.default_name) {
    name.dataset.suggested = c.default_name;
    name.dataset.auto = "1";
    name.value = c.default_name;
  } else if (!name.value || name.dataset.auto === "1") {
    setValue(name, c.default_name);
    name.dataset.auto = "1";
  }

  const result = $("result");
  if (c.solving) {
    result.hidden = false;
    result.className = "result";
    result.textContent = `Solving over ${n} samples. This can take up to a minute...`;
  } else if (c.error) {
    result.hidden = false;
    result.className = "result error";
    result.textContent = `Calibration failed: ${c.error}`;
  } else if (c.calibrated && c.summary) {
    const sm = c.summary;
    result.hidden = false;
    result.className = "result";
    result.innerHTML = "";
    const lines = [
      ["Mean reprojection error", `${sm.avg_err.toFixed(3)} px`, errorVerdict(sm.avg_err)],
      ["Samples", String(sm.n_samples), ""],
    ];
    for (const [label, value, note] of lines) {
      const div = document.createElement("div");
      div.append(`${label}: `);
      const b = document.createElement("b");
      b.textContent = value;
      div.appendChild(b);
      if (note) div.append(` (${note})`);
      result.appendChild(div);
    }
  } else {
    result.hidden = true;
  }

  // Tell the user the solve finished: a result in the sidebar is easy to miss.
  const id = c.summary ? c.summary.id : null;
  if (lastCalibrationId !== undefined && id !== null && id !== lastCalibrationId && c.calibrated) {
    showDone(s);
  } else if (wasSolving && !c.solving && c.error) {
    showDone(s);
  }
  lastCalibrationId = id;
  wasSolving = c.solving;

  const exported = $("export-result");
  if (c.last_export) {
    exported.textContent = `Saved on the robot: ${c.last_export.path}`;
  } else {
    exported.textContent = c.calibrated ? `Saved into ${c.output_dir} on the robot.` : "";
  }
}

// The only judgement of the error the OCamCalib tutorial makes: "very good
// calibration results ... (reprojection error < 0.5 pixels!)".
function errorVerdict(err) {
  return err < 0.5 ? "below 0.5 px, which the OCamCalib tutorial calls very good" : "";
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

function openCameraDialog() {
  const dialog = $("camera-dialog");
  // Never stack on top of another dialog the user has open.
  if (dialog.open || document.querySelector("dialog[open]")) return;
  dialog.showModal();
}
function closeCameraDialog() {
  if ($("camera-dialog").open) $("camera-dialog").close();
}
$("camera-button").addEventListener("click", () => { $("camera-dialog").showModal(); });
$("no-camera-button").addEventListener("click", () => { $("camera-dialog").showModal(); });

async function startCamera(kind, identifier) {
  toast(`Starting the ${kind} camera ${identifier}...`);
  await act("/api/cameras/start", { kind, identifier, suffix: $("manual-suffix").value });
}

$("scan-button").addEventListener("click", () => act("/api/cameras/scan", {}, { quiet: true }));
$("manual-kind").addEventListener("change", () => {
  $("suffix-label").hidden = $("manual-kind").value !== "libcamera";
});
$("manual-camera").addEventListener("submit", (e) => {
  e.preventDefault();
  startCamera($("manual-kind").value, $("manual-id").value.trim());
});

async function loadTopics() {
  if (Date.now() - topicsLoaded < 3000) return;
  topicsLoaded = Date.now();
  try {
    const data = await (await fetch("/api/topics")).json();
    const list = $("topic-list");
    list.textContent = "";
    for (const topic of data.topics) {
      const opt = document.createElement("option");
      opt.value = topic;
      list.appendChild(opt);
    }
  } catch (_e) { /* the list is only a convenience */ }
}
$("topic-input").addEventListener("focus", loadTopics);
$("topic-form").addEventListener("submit", (e) => {
  e.preventDefault();
  act("/api/capture", { running: true, topic: $("topic-input").value.trim() });
});

$("capture-button").addEventListener("click", () => {
  const running = state && state.capture.running;
  act("/api/capture", { running: !running });
});

// Commit the grid on Enter, leaving a field, or a spinner click -- not on
// every keystroke of a half-typed number.
function commitBoard() {
  if (!state) return;
  const st = state.settings;
  const nx = $("n-sq-x").value, ny = $("n-sq-y").value, sp = $("spacing").value;
  if (Number(nx) === st.n_sq_x && Number(ny) === st.n_sq_y && Number(sp) === st.spacing_mm) return;
  const dropping = Number(nx) !== st.n_sq_x || Number(ny) !== st.n_sq_y;
  if (dropping && state.samples.length
      && !window.confirm(`A new grid size drops the ${state.samples.length} sample(s) collected so far. Continue?`)) {
    $("n-sq-x").value = st.n_sq_x;
    $("n-sq-y").value = st.n_sq_y;
    return;
  }
  act("/api/settings/board", { n_sq_x: nx, n_sq_y: ny, spacing_mm: sp });
}
for (const id of ["n-sq-x", "n-sq-y", "spacing"]) {
  $(id).addEventListener("change", commitBoard);
}
$("board-form").addEventListener("submit", (e) => { e.preventDefault(); commitBoard(); });

function confirmDrop(what) {
  const n = state ? state.samples.length : 0;
  return !n || window.confirm(`${what} drops the ${n} sample(s) collected so far. Continue?`);
}
for (const radio of document.querySelectorAll('input[name="pattern"]')) {
  radio.addEventListener("change", () => {
    if (!confirmDrop("Switching the target")) { render(state); return; }
    act("/api/settings/pattern", { pattern: radio.value });
  });
}
$("mirror").addEventListener("change", () => {
  if (!confirmDrop("Switching the mirroring")) { render(state); return; }
  act("/api/settings/mirror", { mirror: $("mirror").checked });
});

$("live-button").addEventListener("click", () => act("/api/view", { mode: "live" }, { quiet: true }));
$("prev-button").addEventListener("click", () => act("/api/view", { step: -1 }, { quiet: true }));
$("next-button").addEventListener("click", () => act("/api/view", { step: 1 }, { quiet: true }));
$("delete-button").addEventListener("click", () => {
  if (window.confirm(`Delete sample ${state.view.index + 1}?`)) act("/api/samples/delete", { index: state.view.index });
});
$("forward-view").addEventListener("change", () => act("/api/view", { forward_view: $("forward-view").checked }, { quiet: true }));
$("fov").addEventListener("change", () => act("/api/view", { hfov: Number($("fov").value) }, { quiet: true }));
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, select, textarea, dialog")) return;
  if (e.key === "ArrowLeft") $("prev-button").click();
  if (e.key === "ArrowRight") $("next-button").click();
});

$("calibrate-button").addEventListener("click", () => act("/api/calibrate"));
$("clear-button").addEventListener("click", () => {
  if (window.confirm("Drop all accepted samples?")) act("/api/samples/clear");
});
$("export-name").addEventListener("input", () => { $("export-name").dataset.auto = "0"; });
function showDone(s) {
  const c = s.calibration;
  const ok = c.calibrated && c.summary && !c.error;
  $("done-title").textContent = ok ? "Calibration done" : "Calibration failed";
  $("done-form").hidden = !ok;
  $("done-plots").hidden = !ok;
  const summary = $("done-summary");
  summary.textContent = "";
  summary.classList.toggle("error", !ok);
  if (ok) {
    const sm = c.summary;
    const line = document.createElement("div");
    line.append("Mean reprojection error: ");
    const b = document.createElement("b");
    b.textContent = `${sm.avg_err.toFixed(3)} px`;
    const verdict = errorVerdict(sm.avg_err);
    line.append(b, verdict ? ` (${verdict}),` : "", ` over ${sm.n_samples} samples.`);
    summary.appendChild(line);
    $("done-name").value = $("export-name").value || c.default_name;
    $("done-note").textContent = `The file is saved into ${c.output_dir} on the robot and downloaded by this browser.`;
  } else {
    summary.textContent = `The solve failed: ${c.error}`;
    $("done-note").textContent = "";
  }
  for (const d of document.querySelectorAll("dialog[open]")) d.close();
  $("done-dialog").showModal();
}

async function exportAndDownload(filename) {
  const data = await act("/api/export", { filename });
  if (data && data.name) {
    const link = document.createElement("a");
    link.href = `/files/${encodeURIComponent(data.name)}`;
    link.download = data.name;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }
  return data;
}

$("export-form").addEventListener("submit", (e) => {
  e.preventDefault();
  exportAndDownload($("export-name").value.trim());
});
$("done-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = $("done-name").value.trim();
  setValue($("export-name"), name);
  $("export-name").dataset.auto = "0";
  if (await exportAndDownload(name)) $("done-dialog").close();
});
$("done-plots").addEventListener("click", () => {
  $("done-dialog").close();
  $("plots-button").click();
});

// Diagnostic plots: rendered on the robot, one PNG per tab. Under the
// Reprojection tab, a strip of sample buttons opens one sample large.
const plotView = { plots: [], samples: [], tab: 0, sample: null };

function showPlotImage(url, alt, loadingText) {
  const image = $("plot-image");
  const loading = $("plots-loading");
  loading.textContent = loadingText;
  loading.hidden = false;
  image.onload = () => { loading.hidden = true; };
  image.onerror = () => { loading.textContent = "Could not render this plot."; };
  image.src = url;
  image.alt = alt;
  $("plot-open").href = url;
}

function showPlotTab(i) {
  plotView.tab = i;
  plotView.sample = null;
  const plot = plotView.plots[i];
  $("plot-tabs").querySelectorAll("button").forEach((b, j) => b.classList.toggle("selected", i === j));
  const desc = $("plot-description");
  desc.textContent = plot.description || "";
  desc.hidden = !plot.description;
  renderSampleStrip();
  showPlotImage(plot.url, plot.title, "Rendering the plot on the robot...");
}

function showPlotSample(k) {
  const n = plotView.samples.length;
  if (!n) return;
  if (k === null) { showPlotTab(plotView.tab); return; }
  k = ((k % n) + n) % n;
  plotView.sample = k;
  renderSampleStrip();
  const sample = plotView.samples[k];
  showPlotImage(sample.url, `Sample ${sample.label}`, `Rendering sample ${sample.label} on the robot...`);
}

function renderSampleStrip() {
  const strip = $("sample-strip");
  const plot = plotView.plots[plotView.tab];
  const show = plot && plot.title === "Reprojection" && plotView.samples.length > 0;
  strip.hidden = !show;
  if (!show) return;
  strip.textContent = "";
  const add = (text, title, selected, onClick) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = text;
    if (title) b.title = title;
    b.classList.toggle("selected", selected);
    b.addEventListener("click", onClick);
    strip.appendChild(b);
    return b;
  };
  add("All", "Every sample in one figure", plotView.sample === null, () => showPlotSample(null));
  add("\u2039", "Previous sample (Left arrow)", false,
    () => showPlotSample(plotView.sample === null ? plotView.samples.length - 1 : plotView.sample - 1));
  plotView.samples.forEach((sample, k) => {
    add(sample.label, `Sample ${sample.label}: mean reprojection error ${sample.error.toFixed(3)} px`,
      plotView.sample === k, () => showPlotSample(k));
  });
  add("\u203a", "Next sample (Right arrow)", false,
    () => showPlotSample(plotView.sample === null ? 0 : plotView.sample + 1));
}

$("plots-dialog").addEventListener("keydown", (e) => {
  if ($("sample-strip").hidden) return;
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault();
    const step = e.key === "ArrowLeft" ? -1 : 1;
    const n = plotView.samples.length;
    showPlotSample(plotView.sample === null ? (step > 0 ? 0 : n - 1) : plotView.sample + step);
  }
});

$("plots-button").addEventListener("click", async () => {
  const dialog = $("plots-dialog");
  const tabs = $("plot-tabs");
  tabs.textContent = "";
  $("plot-image").removeAttribute("src");
  $("plot-description").hidden = true;
  $("sample-strip").hidden = true;
  $("plots-loading").hidden = false;
  $("plots-loading").textContent = "Rendering plots on the robot...";
  dialog.showModal();
  try {
    const response = await fetch("/api/plots");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || response.statusText);
    plotView.plots = data.plots;
    plotView.samples = data.samples || [];
  } catch (err) {
    $("plots-loading").textContent = `Could not render the plots: ${err.message}`;
    return;
  }
  plotView.plots.forEach((plot, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = plot.title;
    button.addEventListener("click", () => showPlotTab(i));
    tabs.appendChild(button);
  });
  if (plotView.plots.length) showPlotTab(0);
});

async function loadLogs() {
  try {
    const box = $("logs-text");
    box.textContent = await (await fetch("/api/logs")).text();
    box.scrollTop = box.scrollHeight; // newest output first in view
  } catch (err) {
    $("logs-text").textContent = `Could not load the logs: ${err.message}`;
  }
}
$("logs-button").addEventListener("click", () => { $("logs-dialog").showModal(); loadLogs(); });
$("logs-refresh").addEventListener("click", loadLogs);
for (const button of document.querySelectorAll("dialog [data-close]")) {
  button.addEventListener("click", () => button.closest("dialog").close());
}

$("quit-button").addEventListener("click", async () => {
  if (!window.confirm("Stop the camera driver and quit the calibrator? Unexported results are lost.")) return;
  await act("/api/quit", {}, { quiet: true });
  quitting = true;
  clearTimeout(pollTimer);
  document.body.innerHTML = '<p style="padding:24px">The calibrator has shut down. Run the container again to calibrate another camera.</p>';
});

// The MJPEG stream ends whenever the connection drops; reconnect. Started
// after the page has loaded, since the stream itself never finishes loading.
const stream = $("stream");
stream.addEventListener("error", () => {
  setTimeout(() => { stream.src = `/stream.mjpg?t=${Date.now()}`; }, 2000);
});
window.addEventListener("load", () => { stream.src = "/stream.mjpg"; });

document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(true); });
poll(true);
