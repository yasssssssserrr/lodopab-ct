/** Pure functions of the viewer; tested by ../test_viewer.mjs. Geometry as in src/physics.py, for upright images. */
export const N = 362, ANGLES = 1000, DETS = 513, PHOTONS = 4096;
const SIZE = 0.26; // metres
const DET = (SIZE * Math.SQRT2) / DETS;

export const toHU = (value, muMax) => ((value * muMax - 20) / (20 - 0.02)) * 1000;
const metres = (pixel) => ((pixel + 0.5) / N - 0.5) * SIZE;
const pixels = (m) => (m / SIZE + 0.5) * N - 0.5;
export const angleOf = (k) => ((k + 0.5) * Math.PI) / ANGLES;

/** Detector position (in detector pixels) that sees image pixel (col, row) at angle index k. */
export function detectorOf(col, row, k) {
  const t = angleOf(k);
  return (metres(col) * Math.cos(t) + metres(row) * Math.sin(t)) / DET + DETS / 2 - 0.5;
}

/** Ends [col0, row0, col1, row1] of the ray to detector pixel d at angle k, long enough to cross the image. */
export function rayOf(k, d) {
  const t = angleOf(k), s = (d + 0.5 - DETS / 2) * DET, c = Math.cos(t), n = Math.sin(t);
  const end = (l) => [pixels(s * c - l * n), pixels(s * n + l * c)];
  return [...end(-SIZE), ...end(SIZE)];
}

/** 256 x 3 table from grey level to colour for signed values: blue below, grey at zero, red above. */
export function divergingTable(mid) {
  const low = [42, 120, 214], high = [208, 54, 52], table = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const v = (i - 127.5) / 127.5, a = Math.abs(v), end = v < 0 ? low : high;
    for (let c = 0; c < 3; c++) table[i * 3 + c] = Math.round(mid + (end[c] - mid) * a);
  }
  return table;
}

export function paintWindow(values, rgba, lowHU, highHU, muMax) {
  const slope = 255 / (highHU - lowHU), a = (muMax / 65535 / 19.98) * 1000 * slope, b = (toHU(0, muMax) - lowHU) * slope;
  for (let i = 0; i < values.length; i++) {
    const g = values[i] * a + b; // Uint8ClampedArray rounds and clamps
    rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = g;
    rgba[i * 4 + 3] = 255;
  }
}

export function paintDifference(values, reference, rgba, rangeHU, muMax, table) {
  const a = ((muMax / 65535 / 19.98) * 1000 * 127.5) / rangeHU;
  for (let i = 0; i < values.length; i++) {
    const g = Math.max(0, Math.min(255, Math.round((values[i] - reference[i]) * a + 127.5))) * 3;
    rgba[i * 4] = table[g]; rgba[i * 4 + 1] = table[g + 1]; rgba[i * 4 + 2] = table[g + 2]; rgba[i * 4 + 3] = 255;
  }
}

/** Round axis steps covering [low, high]. */
export function ticks(low, high, count = 4) {
  const raw = (high - low) / count || 1, base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * base).find((s) => s >= raw * 0.999);
  const out = [];
  for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}
