// node --test viewer/test_viewer.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { ANGLES, DETS, N, detectorOf, divergingTable, paintDifference, paintWindow, rayOf, ticks, toHU } from "./dist/math.js";

const MU_MAX = (3071 * (20 - 0.02)) / 1000 + 20;

test("the ray of a detector pixel runs through every pixel that this detector pixel sees", () => {
  for (const [col, row, k] of [[30, 200, 0], [181, 181, 250], [300, 40, 730], [12, 350, 999]]) {
    const [a, b, c, d] = rayOf(k, detectorOf(col, row, k));
    const distance = Math.abs((c - a) * (b - row) - (a - col) * (d - b)) / Math.hypot(c - a, d - b);
    assert.ok(distance < 1e-6);
  }
});
test("the centre of the image falls on the centre of the detector", () => {
  for (const k of [0, 333, ANGLES - 1]) assert.ok(Math.abs(detectorOf((N - 1) / 2, (N - 1) / 2, k) - (DETS - 1) / 2) < 1e-9);
});
test("Hounsfield units: water 0, air -1000, the largest value 3071", () => {
  assert.ok(Math.abs(toHU(20 / MU_MAX, MU_MAX)) < 1e-9);
  assert.ok(Math.abs(toHU(0.02 / MU_MAX, MU_MAX) + 1000) < 1e-9);
  assert.ok(Math.abs(toHU(1, MU_MAX) - 3071) < 1e-9);
});
test("the window ends are black and white", () => {
  const value = (hu) => Math.round((((hu / 1000) * 19.98 + 20) / MU_MAX) * 65535);
  const rgba = new Uint8ClampedArray(12);
  paintWindow(Uint16Array.of(value(-900), value(-150), value(600)), rgba, -900, 600, MU_MAX);
  assert.deepEqual([rgba[0], rgba[8]], [0, 255]);
  assert.ok(Math.abs(rgba[4] - 127.5) <= 1);
});
test("differences: grey for none, red above, blue below", () => {
  const rgba = new Uint8ClampedArray(12);
  paintDifference(Uint16Array.of(5000, 9000, 1000), Uint16Array.of(5000, 5000, 5000), rgba, 100, MU_MAX, divergingTable(239));
  assert.ok(Math.abs(rgba[0] - rgba[2]) < 5);
  assert.ok(rgba[4] > rgba[6] && rgba[8] < rgba[10]);
});
test("axis steps are round and inside the range", () => {
  assert.deepEqual(ticks(0, 100), [0, 50, 100]);
  assert.ok(ticks(-1024, 1830).every((v) => v >= -1024 && v <= 1830 && v % 500 === 0));
});
