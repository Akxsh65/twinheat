// Health replay helpers (src/health_model.js): band excess per sensor, labels and regions of
// candidate faults, which field to show, and positions on the layer planes.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  cellToLocal, checkReplay, faultLabel, faultRegion, fieldKey, frameText, regionOutline, sensorExcess, sensorStates,
} from "../src/health_model.js";

const rec = {
  id: "b0",
  chips: [{ x0: 40, y0: 40, w: 10, h: 8, P: 1.2, side: "top" }],
  via_arrays: [{ x0: 40, y0: 40, w: 10, h: 8, density_per_mm2: 0.5 }],
  convection: { h_top: 10, h_bot: 8, forced_zone: null },
  dirichlet_edges: ["W"],
};
const meta = {
  schema: "twinheat-health-replay/0", record_id: "b0", records: { b0: rec }, N: 16, sigma: 0.1, alpha: 0.05,
  onset: 1, n_cal: 100, score_threshold: 3,
  sensors: [[0, 1, 1], [3, 8, 8]],
  sensor_ref: { x: [10, 5], w: [0.05, 0.05] },
  candidates: {
    healthy: "healthy",
    "chip_power_drift(factor=1.5,index=0)": { type: "chip_power_drift", index: 0, factor: 1.5 },
    "heat_sink_lost(edge=W)": { type: "heat_sink_lost", edge: "W" },
  },
  true_fault: "chip_power_drift(factor=1.5,index=0)",
  messages: { healthy: { type: "verified" }, "chip_power_drift(factor=1.5,index=0)": { type: "verified" } },
  frames: [
    { t: 0, y: [10.01, 5.0], score: 0, p: 0.8, alarm: false, monotone_excluded: false, ranking: [] },
    { t: 1, y: [10.55, 4.5], score: 5, p: 0.01, alarm: true, monotone_excluded: true,
      ranking: [{ key: "chip_power_drift(factor=1.5,index=0)", d: 0.2 }, { key: "heat_sink_lost(edge=W)", d: 9 }] },
  ],
};

test("a replay is checked before it is played", () => {
  assert.equal(checkReplay(meta), meta);
  assert.throws(() => checkReplay({ ...meta, schema: "x" }), /not a health replay/);
  assert.throws(() => checkReplay({ ...meta, frames: [{ t: 0, y: [1] }] }), /1 readings for 2 sensors/);
});

test("sensor excess is zero inside the certified band and signed outside it", () => {
  const e0 = sensorExcess(meta, meta.frames[0]);
  assert.deepEqual(e0, [0, 0]);
  const e1 = sensorExcess(meta, meta.frames[1]);
  assert.ok(Math.abs(e1[0] - 5) < 1e-9); // (0.55 − 0.05) / 0.1
  assert.ok(Math.abs(e1[1] + 4.5) < 1e-9);
  assert.deepEqual(sensorStates(meta, meta.frames[1]), ["alarm", "low"]);
  assert.deepEqual(sensorStates(meta, { ...meta.frames[1], alarm: false }), ["high", "low"]);
});

test("labels and regions follow the candidate and the record", () => {
  assert.equal(faultLabel(meta, "healthy"), "healthy");
  assert.match(faultLabel(meta, meta.true_fault), /chip 1 power drift \(× 1\.5\)/);
  assert.deepEqual(faultRegion(meta, meta.true_fault), { kind: "rect", x0: 40, y0: 40, w: 10, h: 8 });
  assert.deepEqual(faultRegion(meta, "heat_sink_lost(edge=W)"), { kind: "edge", edge: "W" });
  assert.equal(faultRegion(meta, "healthy"), null);
});

test("the field shown is the healthy reference until an alarm names a candidate with a field", () => {
  assert.equal(fieldKey(meta, meta.frames[0]), "healthy");
  assert.equal(fieldKey(meta, meta.frames[1]), meta.true_fault);
  const noField = { ...meta.frames[1], ranking: [{ key: "heat_sink_lost(edge=W)", d: 1 }] };
  assert.equal(fieldKey(meta, noField), "healthy");
});

test("frame text names the phase, the alarm, the top candidate and the Lemma M exclusion", () => {
  assert.match(frameText(meta, meta.frames[0]), /\(before the fault\) · .* no alarm/);
  const t = frameText(meta, meta.frames[1]);
  assert.match(t, /fault present/);
  assert.match(t, /ALARM · most likely: chip 1 power drift/);
  assert.match(t, /Lemma M/);
});

test("cells and regions map onto the plane: north is −z, east is +x", () => {
  const sw = cellToLocal([0, 0, 0], 16, 1.0);
  const ne = cellToLocal([0, 15, 15], 16, 1.0);
  assert.ok(sw.x < 0 && sw.z > 0 && ne.x > 0 && ne.z < 0);
  assert.deepEqual(regionOutline({ kind: "edge", edge: "W" }, 1.0), [{ x: -0.5, z: 0.5 }, { x: -0.5, z: -0.5 }]);
  assert.equal(regionOutline({ kind: "board" }, 1.0).length, 4);
  assert.deepEqual(regionOutline(null, 1.0), []);
});
