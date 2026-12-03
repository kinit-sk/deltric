"use strict";

// ---- Constants --------------------------------------------------------------

const SVG_NS = "http://www.w3.org/2000/svg";
const PALETTE = [
  "#13896f", "#7b55d4", "#e06a1a", "#2f6fd6", "#d6457c",
  "#8a9a1d", "#9a5b2c", "#1aa0c4", "#c93a3a", "#556b8a",
];
const OTHER = "#9aa6b1";
const DRAG_SPACING = 2.2; // grid units between points added while dragging
const REMOVE_RADIUS = 4;

// ---- State ------------------------------------------------------------------

const state = {
  points: [],      // [[x, y], ...] on a 0–100 grid, y pointing down
  history: [],     // undo stack: {type: "add", count} | {type: "remove", index, point} | {type: "replace", points}
  ready: false,
  requestId: 0,
};

const $ = (selector) => document.querySelector(selector);
const canvas = $("#canvas");
const statusEl = $("#status");
const runButton = $("#run");
const cards = Object.fromEntries(
  [...document.querySelectorAll(".algo")].map((card) => [card.dataset.algo, card]),
);

// ---- Seeded example data ----------------------------------------------------

function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(random) {
  const u = 1 - random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
}

const clamp = (v) => Math.min(100, Math.max(0, v));
const round = (v) => Math.round(v * 100) / 100;
const pt = (x, y) => [round(clamp(x)), round(clamp(y))];

const EXAMPLES = {
  "Blobs": () => {
    const r = rng(1), out = [];
    for (const [cx, cy, s, n] of [[25, 28, 5, 60], [72, 30, 6, 60], [48, 74, 7, 70]])
      for (let i = 0; i < n; i++) out.push(pt(cx + s * gaussian(r), cy + s * gaussian(r)));
    return out;
  },
  "Two moons": () => {
    const r = rng(2), out = [];
    for (let i = 0; i < 110; i++) {
      const t = Math.PI * r();
      out.push(pt(30 + 22 * Math.cos(t) + 2 * gaussian(r), 48 - 22 * Math.sin(t) + 2 * gaussian(r)));
      const u = Math.PI * r();
      out.push(pt(52 - 22 * Math.cos(u) + 2 * gaussian(r), 56 + 22 * Math.sin(u) + 2 * gaussian(r)));
    }
    return out;
  },
  "Rings": () => {
    const r = rng(3), out = [];
    for (const [radius, n] of [[38, 150], [18, 80]])
      for (let i = 0; i < n; i++) {
        const t = 2 * Math.PI * r(), d = radius + 1.6 * gaussian(r);
        out.push(pt(50 + d * Math.cos(t), 50 + d * Math.sin(t)));
      }
    for (let i = 0; i < 25; i++) out.push(pt(50 + 3 * gaussian(r), 50 + 3 * gaussian(r)));
    return out;
  },
  "Varied density": () => {
    const r = rng(4), out = [];
    for (let i = 0; i < 90; i++) out.push(pt(26 + 2.5 * gaussian(r), 30 + 2.5 * gaussian(r)));
    for (let i = 0; i < 70; i++) out.push(pt(68 + 9 * gaussian(r), 36 + 9 * gaussian(r)));
    for (let i = 0; i < 60; i++) out.push(pt(36 + 5 * gaussian(r), 76 + 5 * gaussian(r)));
    for (let i = 0; i < 25; i++) out.push(pt(100 * r(), 100 * r()));
    return out;
  },
};

// ---- Drawing helpers --------------------------------------------------------

function el(name, attrs = {}) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

function drawGrid(svg) {
  svg.replaceChildren();
  const grid = el("g");
  for (let v = 0; v <= 100; v += 10) {
    grid.append(el("line", { class: "gridline", x1: v, y1: 0, x2: v, y2: 100 }));
    grid.append(el("line", { class: "gridline", x1: 0, y1: v, x2: 100, y2: v }));
  }
  grid.append(el("rect", { class: "frame", x: 0, y: 0, width: 100, height: 100 }));
  svg.append(grid);
  const marks = el("g");
  svg.append(marks);
  return marks;
}

function drawCross(group, [x, y], color) {
  const s = 1.1;
  group.append(el("path", {
    d: `M${x - s} ${y - s}L${x + s} ${y + s}M${x - s} ${y + s}L${x + s} ${y - s}`,
    stroke: color, "stroke-width": 0.45, "stroke-linecap": "round",
  }));
}

function renderDataset() {
  const marks = drawGrid(canvas);
  for (const [x, y] of state.points)
    marks.append(el("circle", { cx: x, cy: y, r: 1.15, fill: "#33475a" }));
  const n = state.points.length;
  $("#count").textContent = `${n} point${n === 1 ? "" : "s"}`;
  $("#undo").disabled = state.history.length === 0;
  $("#clear").disabled = n === 0;
}

// Rank clusters by size (largest first); returns {rank: Map(label -> rank), sizes, noise}.
function rankClusters(labels) {
  const counts = new Map();
  let noise = 0;
  for (const label of labels) {
    if (label < 0) noise++;
    else counts.set(label, (counts.get(label) || 0) + 1);
  }
  const ordered = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  return {
    rank: new Map(ordered.map(([label], i) => [label, i])),
    sizes: ordered.map(([, size]) => size),
    noise,
  };
}

function renderResult(name, result) {
  const card = cards[name];
  const svg = card.querySelector(".plot");
  const summary = card.querySelector(".summary");
  const legend = card.querySelector(".legend");
  const marks = drawGrid(svg);
  legend.replaceChildren();
  summary.classList.toggle("error", Boolean(result?.error));

  if (!result) { summary.textContent = ""; return; }
  if (result.error) { summary.textContent = result.error; return; }

  const { labels, points } = result;
  const { rank, sizes, noise } = rankClusters(labels);
  labels.forEach((label, i) => {
    if (label < 0) return;
    const r = rank.get(label);
    const [x, y] = points[i];
    marks.append(r < PALETTE.length
      ? el("circle", { cx: x, cy: y, r: 1.15, fill: PALETTE[r] })
      : el("circle", { cx: x, cy: y, r: 0.95, fill: "none", stroke: OTHER, "stroke-width": 0.4 }));
  });
  labels.forEach((label, i) => { if (label < 0) drawCross(marks, points[i], "#1d2730"); });

  const k = sizes.length;
  summary.innerHTML = "";
  summary.append(`${k} cluster${k === 1 ? "" : "s"} · ${noise} noise `);
  const time = document.createElement("span");
  time.className = "time";
  time.textContent = `· ${result.ms < 1000 ? Math.round(result.ms) + " ms" : (result.ms / 1000).toFixed(1) + " s"}`;
  summary.append(time);

  sizes.slice(0, PALETTE.length).forEach((size, r) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="dot" style="background:${PALETTE[r]}"></span>#${r + 1} · ${size}`;
    legend.append(li);
  });
  if (k > PALETTE.length) {
    const rest = sizes.slice(PALETTE.length).reduce((a, b) => a + b, 0);
    const li = document.createElement("li");
    li.innerHTML = `<span class="dot other"></span>${k - PALETTE.length} more · ${rest}`;
    legend.append(li);
  }
  if (noise) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="x">✕</span>Noise · ${noise}`;
    legend.append(li);
  }
}

// ---- Point editing ----------------------------------------------------------

function toGrid(event) {
  const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(canvas.getScreenCTM().inverse());
  return [round(p.x), round(p.y)];
}
const inside = ([x, y]) => x >= 0 && x <= 100 && y >= 0 && y <= 100;

let stroke = null; // {count, last}

function changed() {
  renderDataset();
  for (const card of Object.values(cards)) card.classList.add("stale");
  setStatus(state.ready ? "Points changed. Run clustering to update the results." : statusEl.textContent);
}

canvas.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  const p = toGrid(event);
  if (!inside(p)) return;
  canvas.setPointerCapture(event.pointerId);
  state.points.push(p);
  stroke = { count: 1, last: p };
  changed();
});

canvas.addEventListener("pointermove", (event) => {
  if (!stroke) return;
  const p = toGrid(event);
  if (!inside(p) || Math.hypot(p[0] - stroke.last[0], p[1] - stroke.last[1]) < DRAG_SPACING) return;
  state.points.push(p);
  stroke.count++;
  stroke.last = p;
  renderDataset();
});

function endStroke() {
  if (!stroke) return;
  state.history.push({ type: "add", count: stroke.count });
  stroke = null;
  renderDataset();
}
canvas.addEventListener("pointerup", endStroke);
canvas.addEventListener("pointercancel", endStroke);

canvas.addEventListener("contextmenu", (event) => {
  event.preventDefault();
  const [x, y] = toGrid(event);
  let best = -1, bestD = REMOVE_RADIUS;
  state.points.forEach(([px, py], i) => {
    const d = Math.hypot(px - x, py - y);
    if (d < bestD) { best = i; bestD = d; }
  });
  if (best < 0) return;
  const [point] = state.points.splice(best, 1);
  state.history.push({ type: "remove", index: best, point });
  changed();
});

function replacePoints(points) {
  state.history.push({ type: "replace", points: state.points });
  state.points = points;
  changed();
}

$("#undo").addEventListener("click", () => {
  const last = state.history.pop();
  if (!last) return;
  if (last.type === "add") state.points.splice(state.points.length - last.count, last.count);
  else if (last.type === "remove") state.points.splice(last.index, 0, last.point);
  else state.points = last.points;
  changed();
});

$("#clear").addEventListener("click", () => replacePoints([]));

for (const name of Object.keys(EXAMPLES)) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = name;
  button.addEventListener("click", () => {
    replacePoints(EXAMPLES[name]());
    if (state.ready) run();
  });
  $("#examples").append(button);
}

// ---- Running ----------------------------------------------------------------

function setStatus(text, error = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", error);
}

function readParams(card) {
  const params = {};
  for (const input of card.querySelectorAll("input")) params[input.name] = Number(input.value);
  return params;
}

const worker = new Worker("worker.js", { type: "module" });
worker.addEventListener("error", (event) => {
  event.preventDefault();
  setStatus(`Could not start Python: ${event.message || "the worker failed to load. Check your connection."}`, true);
});

function run() {
  if (!state.ready) return;
  const invalid = [...document.querySelectorAll(".params input")].find((input) => !input.checkValidity());
  if (invalid) {
    setStatus(`Check “${invalid.closest("label").firstChild.textContent.trim()}”: ${invalid.validationMessage}`, true);
    invalid.focus();
    return;
  }
  const id = ++state.requestId;
  const points = state.points.map((p) => [...p]);
  state.points_for = points;
  for (const card of Object.values(cards)) { card.classList.remove("stale"); card.classList.add("busy"); }
  setStatus(`Clustering ${points.length} points…`);
  worker.postMessage({
    id, points,
    algorithms: Object.entries(cards).map(([name, card]) => ({ name, params: readParams(card) })),
  });
}

worker.addEventListener("message", ({ data }) => {
  if (data.type === "status") setStatus(data.text);
  else if (data.type === "fatal") setStatus(`Could not start Python: ${data.text}`, true);
  else if (data.type === "ready") {
    state.ready = true;
    runButton.disabled = false;
    setStatus("Ready.");
    if (state.points.length) run();
  } else if (data.id !== state.requestId) {
    // A newer run was started; ignore results from the old one.
  } else if (data.type === "result") {
    cards[data.name].classList.remove("busy");
    renderResult(data.name, { ...data, points: state.points_for });
  } else if (data.type === "done") {
    const n = state.points_for.length;
    setStatus(`Compared ${n} point${n === 1 ? "" : "s"}.`);
  }
});

runButton.addEventListener("click", run);
for (const input of document.querySelectorAll(".params input")) {
  input.addEventListener("input", () => input.closest(".algo").classList.add("stale"));
  input.addEventListener("keydown", (event) => { if (event.key === "Enter") run(); });
}

// ---- Start ------------------------------------------------------------------

state.points = EXAMPLES["Two moons"]();
renderDataset();
for (const name of Object.keys(cards)) renderResult(name, null);
