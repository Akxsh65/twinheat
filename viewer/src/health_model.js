// Health replay helpers, pure (no DOM, no three): read the file written by health/export.py
// (schema "twinheat-health-replay/0", docs/health_monitoring_plan.md §0a) and describe a frame.
// Every number shown comes from the file; nothing is recomputed here except the per-sensor excess
// over the certified band, which is the same formula as health/detect.certified_residual / σ
// (display only, so no outward rounding).

export const SCHEMA = "twinheat-health-replay/0";

/** Throws unless meta looks like a health replay this viewer can play. */
export function checkReplay(meta) {
  if (!meta || meta.schema !== SCHEMA) throw new Error(`not a health replay (schema ${meta?.schema})`);
  for (const k of ["frames", "sensors", "sensor_ref", "messages", "candidates", "records", "record_id"]) {
    if (!(k in meta)) throw new Error(`health replay has no ${k}`);
  }
  if (!meta.messages.healthy) throw new Error("health replay has no healthy reference field");
  for (const f of meta.frames) {
    if (f.y.length !== meta.sensors.length) throw new Error(`frame ${f.t}: ${f.y.length} readings for ${meta.sensors.length} sensors`);
  }
  return meta;
}

/** Per sensor: signed excess over the certified band in σ (> 0 above, < 0 below, 0 inside). */
export function sensorExcess(meta, f) {
  const { x, w } = meta.sensor_ref;
  return f.y.map((y, j) => {
    const d = y - x[j];
    const e = Math.max(0, Math.abs(d) - w[j]) / meta.sigma;
    return d >= 0 ? e : -e;
  });
}

/** Display state of each sensor: "ok" inside the band, "high" / "low" outside it, "alarm" for a
 *  high sensor on an alarmed frame. */
export function sensorStates(meta, f) {
  return sensorExcess(meta, f).map((e) => (e === 0 ? "ok" : e < 0 ? "low" : f.alarm ? "alarm" : "high"));
}

/** Human label of a candidate key ("healthy", or a fault of health/faults.py). */
export function faultLabel(meta, key) {
  if (key === "healthy") return "healthy";
  const c = meta.candidates[key];
  if (!c) return key;
  switch (c.type) {
    case "via_array_degraded":
      return `via array ${c.index + 1} degraded (${Math.round(100 * c.remaining)} % of vias left)`;
    case "fan_off":
      return "fan off (forced-air zone lost)";
    case "convection_fouled":
      return `convection fouled (h × ${c.factor})`;
    case "heat_sink_lost":
      return `heat sink lost on the ${c.edge} edge`;
    case "chip_power_drift":
      return `chip ${c.index + 1} power drift (× ${c.factor})`;
    default:
      return key;
  }
}

/** Board region of a candidate, in mm (record units): {kind: "rect", x0, y0, w, h} |
 *  {kind: "edge", edge} | {kind: "board"} | null for healthy. */
export function faultRegion(meta, key) {
  if (key === "healthy") return null;
  const c = meta.candidates[key];
  const rec = meta.records[meta.record_id];
  if (!c || !rec) return null;
  const rect = (r) => ({ kind: "rect", x0: r.x0, y0: r.y0, w: r.w, h: r.h });
  switch (c.type) {
    case "via_array_degraded":
      return rect(rec.via_arrays[c.index]);
    case "chip_power_drift":
      return rect(rec.chips[c.index]);
    case "fan_off":
      return rec.convection.forced_zone ? rect(rec.convection.forced_zone) : { kind: "board" };
    case "heat_sink_lost":
      return { kind: "edge", edge: c.edge };
    default:
      return { kind: "board" };
  }
}

/** Which field to show for frame f: the top-ranked candidate's field after an alarm, if the file
 *  has it, else the certified healthy reference. */
export function fieldKey(meta, f) {
  const top = f.alarm && f.ranking.length ? f.ranking[0].key : null;
  return top && meta.messages[top] ? top : "healthy";
}

/** One line describing frame f. */
export function frameText(meta, f) {
  const phase = f.t < meta.onset ? "before the fault" : "fault present";
  const head = `frame ${f.t + 1}/${meta.frames.length} (${phase}) · score ${f.score.toFixed(2)} · p = ${f.p.toPrecision(2)}`;
  if (!f.alarm) return `${head} · no alarm (α = ${meta.alpha})`;
  const top = f.ranking.length ? faultLabel(meta, f.ranking[0].key) : "?";
  const ex = f.monotone_excluded ? " · a sensor reads below the band: monotone faults ruled out (Lemma M)" : "";
  return `${head} · ALARM · most likely: ${top}${ex}`;
}

/** Local position on a layer plane of cell [layer, y, x] at grid n, for a board `width` m wide
 *  (scene layout: board north = local −z, east = +x; src/layout.js). */
export function cellToLocal(cell, n, width) {
  const [, iy, ix] = cell;
  return { x: ((ix + 0.5) / n - 0.5) * width, z: -((iy + 0.5) / n - 0.5) * width };
}

/** Corners (local x, z) of a region in mm on a board L_mm wide and `width` m wide. */
export function regionOutline(region, width, L_mm = 100) {
  const p = (xm, ym) => ({ x: (xm / L_mm - 0.5) * width, z: -(ym / L_mm - 0.5) * width });
  if (!region) return [];
  if (region.kind === "rect") {
    const { x0, y0, w, h } = region;
    return [p(x0, y0), p(x0 + w, y0), p(x0 + w, y0 + h), p(x0, y0 + h)];
  }
  if (region.kind === "edge") {
    const e = { W: [p(0, 0), p(0, L_mm)], E: [p(L_mm, 0), p(L_mm, L_mm)], S: [p(0, 0), p(L_mm, 0)], N: [p(0, L_mm), p(L_mm, L_mm)] };
    return e[region.edge] ?? [];
  }
  return [p(0, 0), p(L_mm, 0), p(L_mm, L_mm), p(0, L_mm)];
}
