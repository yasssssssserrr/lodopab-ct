import { ANGLES, DETS, N, PHOTONS, detectorOf, divergingTable, paintDifference, paintWindow, rayOf, ticks, toHU } from "./math.js";

const $ = (id) => document.getElementById(id);
const PRESETS = { Lung: [-600, 1500], "Soft tissue": [40, 400], Bone: [400, 1800], Everything: [1000, 4000] };
const MODES = { wipe: "Divider", side: "Side by side", difference: "Difference" };
const SINO_MODES = { line: "Attenuation", counts: "Photon counts", residual: "Left over" };
const SPLITS = { validation: "Validation", challenge: "Challenge" };
const METRICS = { psnr: ["PSNR", 2, " dB"], ssim: ["SSIM", 4, ""], psnr_1: ["PSNR, range 1", 2, " dB"], ssim_1: ["SSIM, range 1", 4, ""] };
// Public leaderboard of the challenge, read on 31 December 2026.
// The baseline on the challenge set: table 1 of arXiv 2403.03551.
const LEADERBOARD = [["Stage 1, first place", 36.65, 0.87, 40.92, 0.93], ["huangbz, second place", 36.6, 0.87, 40.87, 0.93], ["Smoothed backprojection", 30.19, 0.7274, 34.46, 0.8356]];
const MAX_ZOOM = 8;

const state = {
  manifest: null, item: null, data: {}, split: "validation", method: null, reference: "truth", mode: "wipe", sinoMode: "line",
  level: -600, width: 1500, range: 150, wipe: 0.5, zoom: 1, centre: [N / 2, N / 2],
  pixel: [N / 2, N / 2], // marked image pixel, [column, row]
  ray: null, // marked [angle, detector] while the pointer is in the sinogram
};
let loading = 0; // number of the newest request; older ones must not draw
const cache = new Map();

/* Small helpers */
function el(tag, attributes = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attributes)) k.startsWith("on") ? e.addEventListener(k.slice(2), v) : e.setAttribute(k, v);
  e.append(...children);
  return e;
}
function svg(tag, attributes, text) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
/** Replace the children of a button group without losing the keyboard focus. */
function refill(id, children) {
  const at = [...$(id).children].indexOf(document.activeElement);
  $(id).replaceChildren(...children);
  if (at >= 0) $(id).children[at]?.focus();
}
function segmented(id, options, current, pick) {
  refill(id, Object.entries(options).map(([key, label]) =>
    el("button", { type: "button", class: key === current ? "selected" : "", "aria-pressed": key === current, onclick: () => pick(key) }, label)));
}
function fill(input) {
  input.style.setProperty("--fill", `${(100 * (input.value - input.min)) / (input.max - input.min)}%`);
}
const clamp = (v, low, high) => Math.max(low, Math.min(high, v));
const signed = (v, digits) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(digits);
const number = (v) => (v < 0 ? "−" : "") + Math.abs(v);
const dark = () => document.documentElement.dataset.theme === "dark";
const methodInfo = (id) => (id === "truth" ? { id, label: "Ground truth" } : state.manifest.methods.find((m) => m.id === id));
const references = () => [...(state.item.split === "validation" ? [methodInfo("truth")] : []), ...state.manifest.methods.filter((m) => m.id !== state.method)];

function showProblem(text) {
  $("problem").textContent = text;
  $("problem").hidden = !text;
}

/* Data */
function load(folder, name, Type) {
  const url = `assets/${folder}/${name}.bin`;
  if (!cache.has(url)) {
    const request = fetch(url).then(async (r) => {
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      return new Type(await r.arrayBuffer());
    });
    request.catch(() => cache.delete(url));
    cache.set(url, request);
    if (cache.size > 60) cache.delete(cache.keys().next().value);
  }
  return cache.get(url);
}

async function refresh() {
  const mine = ++loading, { item, method, reference } = state;
  state.data = {}; // the old picture must not be drawn again under the new name
  try {
    const [image, other, counts, residual] = await Promise.all([
      load(item.id, method, Uint16Array), load(item.id, reference, Uint16Array),
      load(item.id, "counts", Uint16Array), load(item.id, `${method}_z`, Int8Array),
    ]);
    if (mine !== loading) return;
    state.data = { image, other, counts, residual };
    showProblem("");
  } catch (error) {
    if (mine === loading) showProblem(`This image could not be loaded (${error.message}). Check your connection and reload the page.`);
    return;
  }
  paintImages();
  paintSino();
  drawMarks();
  drawMetrics();
  drawStrip();
}

/* Image */
const layer = () => Object.assign(document.createElement("canvas"), { width: N, height: N });
const layers = { image: layer(), other: layer(), difference: layer() };

function paintImages() {
  const { image, other } = state.data, mu = state.manifest.mu_max;
  if (!image) return;
  const low = state.level - state.width / 2, high = state.level + state.width / 2;
  const put = (canvas, paint) => {
    const context = canvas.getContext("2d"), pixels = context.createImageData(N, N);
    paint(pixels.data);
    context.putImageData(pixels, 0, 0);
  };
  put(layers.image, (d) => paintWindow(image, d, low, high, mu));
  put(layers.other, (d) => paintWindow(other, d, low, high, mu));
  put(layers.difference, (d) => paintDifference(image, other, d, state.range, mu, divergingTable(dark() ? 56 : 239)));
}

/** Panels on the stage in CSS pixels. Both show the same part of the image. */
function panels() {
  const width = $("stage").clientWidth;
  if (state.mode !== "side") return [{ x: 0, size: width }];
  const size = (width - 4) / 2;
  return [{ x: 0, size }, { x: size + 4, size }];
}
const scaleOf = (panel) => (panel.size / N) * state.zoom;
const toStage = (panel, col, row) => [panel.x + panel.size / 2 + (col + 0.5 - state.centre[0]) * scaleOf(panel), panel.size / 2 + (row + 0.5 - state.centre[1]) * scaleOf(panel)];

function strokeLine(c, from, to, color, width) {
  c.strokeStyle = color;
  c.lineWidth = width;
  c.beginPath();
  c.moveTo(...from);
  c.lineTo(...to);
  c.stroke();
}
function drawPicture(c, source, panel, from, to) {
  c.save();
  c.beginPath();
  c.rect(from, 0, to - from, panel.size);
  c.clip();
  const side = N * scaleOf(panel);
  c.drawImage(source, ...toStage(panel, -0.5, -0.5), side, side);
  c.restore();
}
function drawMark(c, panel) {
  const color = state.mode === "difference" && !dark() ? "#121317" : "#ffd54a";
  c.save();
  c.beginPath();
  c.rect(panel.x, 0, panel.size, panel.size);
  c.clip();
  if (state.ray) {
    const [a, b, d, e] = rayOf(...state.ray);
    strokeLine(c, toStage(panel, a, b), toStage(panel, d, e), color, 2);
  } else {
    const [x, y] = toStage(panel, ...state.pixel);
    strokeLine(c, [panel.x, y], [x - 7, y], color, 0.75);
    strokeLine(c, [x + 7, y], [panel.x + panel.size, y], color, 0.75);
    c.lineWidth = 1.5;
    c.strokeRect(x - 5, y - 5, 10, 10);
  }
  c.restore();
}

function drawStage() {
  if (!state.data.image) return;
  $("stage-box").classList.toggle("side", state.mode === "side"); // before measuring: it changes the width
  const canvas = $("stage"), parts = panels(), ratio = window.devicePixelRatio || 1, width = canvas.clientWidth, height = parts[0].size;
  canvas.style.height = `${height}px`;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const c = canvas.getContext("2d");
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  c.clearRect(0, 0, width, height);
  c.imageSmoothingEnabled = state.zoom < 4;
  if (state.mode === "side") {
    drawPicture(c, layers.image, parts[0], 0, parts[0].size);
    drawPicture(c, layers.other, parts[1], parts[1].x, width);
  } else if (state.mode === "difference") {
    drawPicture(c, layers.difference, parts[0], 0, width);
  } else {
    const at = width * state.wipe;
    drawPicture(c, layers.image, parts[0], 0, at);
    drawPicture(c, layers.other, parts[0], at, width);
    c.fillStyle = "#fff";
    c.fillRect(at - 1, 0, 2, height);
    c.beginPath();
    c.arc(at, height / 2, 9, 0, 2 * Math.PI);
    c.fill();
  }
  for (const panel of parts) drawMark(c, panel);
  $("stage-box").classList.toggle("zoomed", state.zoom > 1);
  $("zoom-value").textContent = `${state.zoom}×`;
  $("zoom-in").disabled = state.zoom >= MAX_ZOOM;
  $("zoom-out").disabled = state.zoom <= 1;
  const [a, b] = [methodInfo(state.method).label, methodInfo(state.reference).label];
  $("label-left").textContent = state.mode === "difference" ? `${a} minus ${b.toLowerCase()}` : a;
  $("label-right").textContent = state.mode === "difference" ? "" : b;
}

function setZoom(zoom, around = state.centre) {
  const z = clamp(zoom, 1, MAX_ZOOM), k = state.zoom / z;
  state.centre = state.centre.map((v, i) => around[i] + (v - around[i]) * k);
  state.zoom = z;
  moveCentre(0, 0);
}
function moveCentre(dx, dy) {
  const half = N / 2 / state.zoom;
  state.centre = [clamp(state.centre[0] + dx, half, N - half), clamp(state.centre[1] + dy, half, N - half)];
  drawStage();
}

/* Measurement */
const sinoLayer = Object.assign(document.createElement("canvas"), { width: ANGLES, height: DETS });

function paintSino() {
  const { counts, residual } = state.data;
  if (!counts) return;
  const context = sinoLayer.getContext("2d"), pixels = context.createImageData(ANGLES, DETS), d = pixels.data;
  const table = divergingTable(dark() ? 56 : 239), log = new Float32Array(65536);
  for (let i = 0; i < log.length; i++) log[i] = -Math.log(Math.max(i, 0.1) / PHOTONS) * (255 / 7);
  for (let k = 0; k < ANGLES; k++) {
    for (let s = 0; s < DETS; s++) {
      const from = k * DETS + s, to = (s * ANGLES + k) * 4;
      d[to + 3] = 255;
      if (state.sinoMode === "residual") {
        const g = clamp(Math.round((residual[from] / state.manifest.z_steps / 4) * 127.5 + 127.5), 0, 255) * 3; // colours end at 4 deviations
        d[to] = table[g]; d[to + 1] = table[g + 1]; d[to + 2] = table[g + 2];
      } else {
        d[to] = d[to + 1] = d[to + 2] = state.sinoMode === "line" ? log[counts[from]] : (counts[from] / PHOTONS) * 235;
      }
    }
  }
  context.putImageData(pixels, 0, 0);
  $("sino-note").textContent = {
    line: "Brighter means more tissue in the way. The grain is photon noise.",
    counts: `Brighter means more photons arrived. Without a patient, ${PHOTONS} would arrive on average.`,
    residual: `Measured minus expected photons for ${methodInfo(state.method).label.toLowerCase()}. Red: more photons arrived than the image explains. Blue: fewer. Even grain is only noise, visible structure is something the image gets wrong.`,
  }[state.sinoMode];
}

function drawSino() {
  const c = $("sino").getContext("2d");
  c.drawImage(sinoLayer, 0, 0);
  c.strokeStyle = state.sinoMode === "residual" && !dark() ? "#121317" : "#ffd54a";
  c.lineWidth = 2;
  c.beginPath();
  if (state.ray) c.arc(state.ray[0] + 0.5, state.ray[1] + 0.5, 6, 0, 2 * Math.PI);
  else for (let k = 0; k < ANGLES; k += 4) c.lineTo(k + 0.5, detectorOf(...state.pixel, k) + 0.5);
  c.stroke();
  if (!state.ray) {
    $("sino-readout").textContent = "The curve is where the marked pixel was measured.";
    return;
  }
  const [k, s] = state.ray, at = k * DETS + s;
  $("sino-readout").textContent = `Direction ${(((k + 0.5) * 180) / ANGLES).toFixed(1)}°, detector ${s + 1}: ${state.data.counts[at]} photons, ${signed(state.data.residual[at] / state.manifest.z_steps, 1)} deviations from expected`;
}

/* Numbers and charts */
function drawReadout() {
  const [col, row] = state.pixel, at = row * N + col, mu = state.manifest.mu_max;
  const a = toHU(state.data.image[at] / 65535, mu), b = toHU(state.data.other[at] / 65535, mu);
  $("readout").textContent = `Column ${col + 1}, row ${row + 1}: ${number(Math.round(a))} HU, ${methodInfo(state.reference).label.toLowerCase()} ${number(Math.round(b))} HU, difference ${signed(a - b, 0)}`;
}

function drawMetrics() {
  const own = state.item.methods[state.method], other = state.item.methods[state.reference];
  const cells = state.item.split === "challenge" ? [["Scores", "Not public", "The challenge keeps this ground truth"]]
    : Object.entries(METRICS).map(([k, [name, digits, unit]]) => [name, own[k].toFixed(digits) + unit, other ? `${signed(own[k] - other[k], digits)} against ${methodInfo(state.reference).label.toLowerCase()}` : ""]);
  cells.push(["Fit to the measurement", own.agreement.toFixed(2), "1.00 is pure photon noise"]);
  $("metrics").replaceChildren(...cells.map(([k, v, s]) => el("div", {}, el("dt", {}, k), el("dd", {}, v, el("small", {}, s)))));
}

/** Clear the chart, draw axes with round steps and return the scales. Without yFormat only x has a grid. */
function frame(chart, height, xRange, yRange, xName, yFormat, left = 52) {
  const width = chart.clientWidth || 600, right = 12, top = 10, bottom = 40;
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  chart.style.height = `${height}px`;
  chart.replaceChildren();
  const x = (v) => left + ((v - xRange[0]) / (xRange[1] - xRange[0] || 1)) * (width - left - right);
  const y = (v) => height - bottom - ((v - yRange[0]) / (yRange[1] - yRange[0] || 1)) * (height - top - bottom);
  for (const v of yFormat ? ticks(...yRange) : []) {
    chart.append(svg("line", { class: "grid", x1: left, x2: width - right, y1: y(v), y2: y(v) }), svg("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, yFormat(v)));
  }
  for (const v of ticks(...xRange, width < 500 ? 4 : 8)) {
    if (!yFormat) chart.append(svg("line", { class: "grid", x1: x(v), x2: x(v), y1: top, y2: height - bottom }));
    chart.append(svg("text", { x: x(v), y: height - bottom + 16, "text-anchor": "middle" }, number(v)));
  }
  chart.append(svg("text", { x: width - right, y: height - 6, "text-anchor": "end" }, xName));
  return { x, y, left, top, bottom };
}
const pathOf = (points) => points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");

function tooltip(event, text) {
  const t = $("tooltip");
  t.hidden = !text;
  if (!text) return;
  t.textContent = text;
  t.style.left = `${clamp(event.clientX + 14, 8, window.innerWidth - t.offsetWidth - 8)}px`;
  t.style.top = `${clamp(event.clientY - t.offsetHeight - 12, 8, window.innerHeight - t.offsetHeight - 8)}px`;
}

function drawProfile() {
  const [col, row] = state.pixel, mu = state.manifest.mu_max, chart = $("profile"), height = 220;
  const line = (a) => Array.from(a.subarray(row * N, row * N + N), (v) => toHU(v / 65535, mu));
  const image = line(state.data.image), other = line(state.data.other), all = [...image, ...other];
  const { x, y, top, bottom } = frame(chart, height, [1, N], [Math.min(...all), Math.max(...all)], "Column", number);
  const path = (values) => pathOf(values.map((v, i) => [x(i + 1), y(v)]));
  chart.append(
    svg("line", { class: "cross", x1: x(col + 1), x2: x(col + 1), y1: top, y2: height - bottom }),
    svg("path", { class: "line s2", d: path(other) }), svg("path", { class: "line s1", d: path(image) }));
  $("profile-title").textContent = `HU along row ${row + 1}`;
  $("profile-legend").replaceChildren(el("span", { style: "--key: var(--series-1)" }, methodInfo(state.method).label), el("span", { style: "--key: var(--series-2)" }, methodInfo(state.reference).label));
}

function drawScores() {
  const { scores, methods, scored, validation_size: size } = state.manifest;
  $("scores-intro").textContent = `Mean over ${scored} validation images${scored < size ? ` of ${size}` : ""}. The challenge images are other patients and harder, so every method scores lower there. Compare the two groups only through the methods that are in both.`;
  const group = (name) => el("tr", { class: "group" }, el("th", { colspan: 5, scope: "colgroup" }, name));
  const row = (label, note, values) => el("tr", {}, el("th", { scope: "row" }, label, ...(note ? [el("small", {}, note)] : [])), ...values.map((v) => el("td", {}, v)));
  $("score-table").replaceChildren(
    el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Method"), ...Object.values(METRICS).map(([name, , unit]) => el("th", { scope: "col" }, name + (unit ? " (dB)" : ""))))),
    el("tbody", {},
      ...methods.map((m) => row(m.label, m.note, Object.entries(METRICS).map(([k, [, digits]]) => scores[m.id].mean[k].toFixed(digits)))),
      group("Challenge leaderboard, 31 December 2026"),
      ...LEADERBOARD.map(([name, ...values]) => row(name, "", values.map((v) => v.toFixed(2))))));
}

function drawStrip() {
  const { scores, methods, cases } = state.manifest, chart = $("strip"), rowHeight = 62;
  const all = methods.flatMap((m) => scores[m.id].images.map((r) => r.psnr));
  const { x, left } = frame(chart, methods.length * rowHeight + 50, [Math.floor(Math.min(...all)), Math.ceil(Math.max(...all))], [0, 1], "PSNR in dB", null, 4);
  const shown = new Map(cases.filter((c) => c.split === "validation").map((c) => [c.image, c]));
  const here = (r) => state.item.split === "validation" && r.image === state.item.image;
  methods.forEach((m, i) => {
    const y = 10 + i * rowHeight + 42, { images, mean } = scores[m.id];
    chart.append(svg("text", { class: "name", x: left, y: y - 26 }, `${m.label}, mean ${mean.psnr.toFixed(2)}`));
    for (const r of [...images].sort((a, b) => here(a) - here(b))) {
      const spread = ((r.image * 7919) % 11) - 5; // keeps equal scores apart
      const dot = svg("circle", { class: `dot${here(r) ? " here" : ""}`, cx: x(r.psnr), cy: y + spread, r: here(r) ? 6 : 4 });
      dot.addEventListener("pointermove", (e) => tooltip(e, `Image ${r.image}: ${r.psnr.toFixed(2)} dB, SSIM ${r.ssim.toFixed(3)}${shown.has(r.image) ? ". Click to open" : ""}`));
      dot.addEventListener("pointerleave", (e) => tooltip(e, ""));
      if (shown.has(r.image)) {
        dot.style.cursor = "pointer";
        dot.addEventListener("click", (e) => {
          tooltip(e, "");
          choose({ split: "validation", item: shown.get(r.image), method: m.id });
          $("workspace").scrollIntoView();
        });
      }
      chart.append(dot);
    }
    chart.append(svg("line", { class: "mean", x1: x(mean.psnr), x2: x(mean.psnr), y1: y - 12, y2: y + 12 }));
  });
}

function drawTraining() {
  const curves = Object.entries(state.manifest.training);
  if (!curves.length) {
    $("training-text").textContent = "No network has been trained yet. Start stage 1 with the command below. When it has written its first validation scores, build the viewer files again to see the curve here.";
    $("training-charts").replaceChildren(el("code", { class: "command" }, "python src/train.py stage1 --passes 1"));
    return;
  }
  $("training-text").textContent = "PSNR on the validation images during training, in dB.";
  $("training-charts").replaceChildren();
  for (const [name, rows] of curves) {
    const chart = svg("svg", { role: "img", "aria-label": `Validation PSNR of ${name}` }), values = rows.map((r) => r.psnr);
    $("training-charts").append(el("figure", { class: "chart" }, el("figcaption", {}, el("h3", {}, name), el("span", { class: "readout" }, `Best ${Math.max(...values).toFixed(2)} dB, ${rows.at(-1).hours.toFixed(1)} hours`)), chart));
    const { x, y } = frame(chart, 220, [rows[0].step, rows.at(-1).step], [Math.min(...values), Math.max(...values)], "Step", (v) => v.toFixed(2));
    chart.append(svg("path", { class: "line s1", d: pathOf(rows.map((r) => [x(r.step), y(r.psnr)])) }));
    chart.addEventListener("pointermove", (e) => {
      const at = e.clientX - chart.getBoundingClientRect().left;
      const r = rows.reduce((a, b) => (Math.abs(x(b.step) - at) < Math.abs(x(a.step) - at) ? b : a));
      tooltip(e, `Step ${r.step}: PSNR ${r.psnr.toFixed(3)} dB, SSIM ${r.ssim.toFixed(4)}`);
    });
    chart.addEventListener("pointerleave", (e) => tooltip(e, ""));
  }
}

function drawMarks() {
  if (!state.data.image) return;
  drawStage();
  drawSino();
  drawReadout();
  drawProfile();
}

/* Controls */
function drawControls() {
  const { manifest, item } = state, validation = item.split === "validation";
  const splits = Object.fromEntries(Object.entries(SPLITS).filter(([k]) => manifest.cases.some((c) => c.split === k)));
  segmented("split", splits, state.split, (split) => choose({ split, item: manifest.cases.find((c) => c.split === split) }));
  segmented("mode", MODES, state.mode, (mode) => { state.mode = mode; drawControls(); drawMarks(); });
  segmented("sino-mode", SINO_MODES, state.sinoMode, (sinoMode) => { state.sinoMode = sinoMode; drawControls(); paintSino(); drawMarks(); });
  refill("cases", manifest.cases.filter((c) => c.split === state.split).map((c) =>
    el("button", { type: "button", class: "case", "aria-pressed": c === item, "aria-label": `Image ${c.image}`, title: `Image ${c.image}`, onclick: () => choose({ item: c }) },
      el("img", { src: `assets/${c.id}/thumb.png`, alt: "" }))));
  refill("methods", manifest.methods.map((m) =>
    el("button", { type: "button", class: `method-btn${m.id === state.method ? " selected" : ""}`, "aria-pressed": m.id === state.method, onclick: () => choose({ method: m.id }) },
      el("span", {}, m.label, el("small", {}, m.note)), el("span", { class: "sub" }, validation ? `${item.methods[m.id].psnr.toFixed(2)} dB` : ""))));
  $("reference").replaceChildren(...references().map((m) => el("option", { value: m.id }, m.label)));
  $("reference").value = state.reference;
  refill("presets", Object.entries(PRESETS).map(([name, [level, width]]) => {
    const on = level === state.level && width === state.width;
    return el("button", { type: "button", class: `chip-btn${on ? " selected" : ""}`, "aria-pressed": on, onclick: () => setWindow(level, width) }, name);
  }));
  for (const k of ["level", "width", "range"]) {
    $(k).value = state[k];
    $(`${k}-out`).textContent = `${k === "range" ? "±" : ""}${number(state[k])} HU`;
    fill($(k));
  }
  $("wipe").value = state.wipe * 100;
  fill($("wipe"));
  $("wipe-row").hidden = state.mode !== "wipe";
  $("range-row").hidden = state.mode !== "difference";
}

function choose(change) {
  Object.assign(state, change);
  const possible = references().map((m) => m.id);
  if (!possible.includes(state.reference)) state.reference = possible[0];
  drawControls();
  refresh();
}
function setWindow(level, width) {
  Object.assign(state, { level, width });
  drawControls();
  paintImages();
  drawMarks();
}
function mark(col, row) {
  state.ray = null;
  state.pixel = [clamp(Math.round(col), 0, N - 1), clamp(Math.round(row), 0, N - 1)];
  drawMarks();
}

const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

function connectStage() {
  const stage = $("stage");
  let drag = null;
  const position = (event) => {
    const box = stage.getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
    const panel = panels().findLast((p) => x >= p.x) ?? panels()[0], scale = scaleOf(panel);
    return { x, y, scale, col: (x - panel.x - panel.size / 2) / scale + state.centre[0] - 0.5, row: (y - panel.size / 2) / scale + state.centre[1] - 0.5 };
  };
  stage.addEventListener("pointerdown", (e) => {
    const p = position(e);
    if (state.mode === "wipe" && Math.abs(p.x - stage.clientWidth * state.wipe) < 14) drag = { kind: "wipe" };
    else if (state.zoom > 1) drag = { kind: "pan", x: p.x, y: p.y };
    if (drag) stage.setPointerCapture(e.pointerId);
    else mark(p.col, p.row);
  });
  stage.addEventListener("pointermove", (e) => {
    const p = position(e);
    if (drag?.kind === "wipe") {
      state.wipe = clamp(p.x / stage.clientWidth, 0, 1);
      $("wipe").value = state.wipe * 100;
      fill($("wipe"));
      drawStage();
    } else if (drag) {
      moveCentre((drag.x - p.x) / p.scale, (drag.y - p.y) / p.scale);
      Object.assign(drag, { x: p.x, y: p.y });
    } else mark(p.col, p.row);
  });
  for (const type of ["pointerup", "pointercancel"]) stage.addEventListener(type, () => (drag = null));
  stage.addEventListener("wheel", (e) => {
    if (!e.ctrlKey && !e.metaKey) return; // plain scrolling belongs to the page
    e.preventDefault();
    const p = position(e);
    setZoom(e.deltaY < 0 ? state.zoom * 2 : state.zoom / 2, [p.col + 0.5, p.row + 0.5]);
  }, { passive: false });
  stage.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 10 : 1;
    if (ARROWS[e.key]) mark(state.pixel[0] + ARROWS[e.key][0] * step, state.pixel[1] + ARROWS[e.key][1] * step);
    else if (e.key === "+" || e.key === "=") setZoom(state.zoom * 2, state.pixel);
    else if (e.key === "-") setZoom(state.zoom / 2, state.pixel);
    else return;
    e.preventDefault();
  });
  $("zoom-in").addEventListener("click", () => setZoom(state.zoom * 2));
  $("zoom-out").addEventListener("click", () => setZoom(state.zoom / 2));
}

function connectSino() {
  const sino = $("sino");
  const markRay = (k, s) => {
    state.ray = [clamp(Math.floor(k), 0, ANGLES - 1), clamp(Math.floor(s), 0, DETS - 1)];
    drawMarks();
  };
  const follow = (e) => {
    const box = sino.getBoundingClientRect();
    markRay(((e.clientX - box.left) / box.width) * ANGLES, ((e.clientY - box.top) / box.height) * DETS);
  };
  sino.addEventListener("pointermove", follow);
  sino.addEventListener("pointerdown", follow);
  sino.addEventListener("keydown", (e) => {
    if (!ARROWS[e.key]) return;
    const [k, s] = state.ray ?? [ANGLES / 2, DETS >> 1], step = e.shiftKey ? 20 : 2;
    markRay(k + ARROWS[e.key][0] * step, s + ARROWS[e.key][1] * step);
    e.preventDefault();
  });
}

function connect() {
  connectStage();
  connectSino();
  $("wipe").addEventListener("input", (e) => { state.wipe = e.target.value / 100; fill(e.target); drawStage(); });
  $("range").addEventListener("input", (e) => { state.range = +e.target.value; drawControls(); paintImages(); drawMarks(); });
  $("level").addEventListener("input", (e) => setWindow(+e.target.value, state.width));
  $("width").addEventListener("input", (e) => setWindow(state.level, +e.target.value));
  $("reference").addEventListener("change", (e) => choose({ reference: e.target.value }));
  $("theme").addEventListener("click", () => {
    setTheme(dark() ? "light" : "dark");
    paintImages();
    paintSino();
    drawMarks();
  });
  $("help-open").addEventListener("click", () => $("help").showModal());
  $("help-close").addEventListener("click", () => $("help").close());
  $("help").addEventListener("click", (e) => { if (e.target === $("help")) $("help").close(); });
  let width = $("stage-box").clientWidth;
  new ResizeObserver(() => {
    if (width === $("stage-box").clientWidth) return;
    width = $("stage-box").clientWidth;
    drawMarks();
    drawStrip();
    drawTraining();
  }).observe($("stage-box"));
}
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem("theme", theme); } catch { /* private window: the choice lasts until the page closes */ }
}

async function start() {
  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch { /* as above */ }
  document.documentElement.dataset.theme = saved ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  $("help-open").disabled = false;
  try {
    const r = await fetch("assets/manifest.json");
    if (!r.ok) throw new Error(r.status);
    state.manifest = await r.json();
  } catch {
    showProblem("The images could not be loaded. Check your connection and reload the page. In your own copy, build them first (see the README).");
    for (const id of ["workspace", "measurement", "scores", "training"]) $(id).hidden = true;
    return;
  }
  state.method = state.manifest.methods.at(-1).id;
  connect();
  drawScores();
  drawTraining();
  choose({ item: state.manifest.cases[0], split: state.manifest.cases[0].split });
}
start();
