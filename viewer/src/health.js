// Health monitoring panel (docs/health_monitoring_plan.md §0a, item 10): plays a replay written
// by experiments/health_e1.py --replay-out (health/export.py), with no server. ?health=<url>.
//
// On the board: one marker per sensor on its layer (green inside the certified band, amber above
// it, red above it on an alarmed frame, blue below it), and after an alarm an outline of the most
// likely fault's region on L1. The field is the certified healthy reference until an alarm, then
// the top-ranked candidate's field. Fields arrive as contract `verified` messages and go through
// the viewer's validated handler (B6), so the trust badge reflects them as usual.
// The chart: detector score per frame, the score above which p ≤ α, the fault onset, alarms.

import * as THREE from "three";

import {
  cellToLocal, checkReplay, faultLabel, faultRegion, fieldKey, frameText, regionOutline, sensorStates,
} from "./health_model.js";
import { BOARD_WIDTH_M } from "./layout.js";

// Display choices (presentation only).
const MARKER_RADIUS_M = 0.012;
const MARKER_LIFT_M = 0.006; // above the layer plane, so markers are not hidden by the field
const STATE_COLOUR = { ok: 0x43a047, high: 0xffb300, alarm: 0xe53935, low: 0x1e88e5 };
const REGION_COLOUR = 0xff40ff;

function drawChart(canvas, meta, cursor) {
  const g = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  g.clearRect(0, 0, W, H);
  g.fillStyle = "rgba(0,0,0,0.35)";
  g.fillRect(0, 0, W, H);
  const n = meta.frames.length;
  const top = Math.max(1e-9, ...meta.frames.map((f) => f.score), meta.score_threshold ?? 0) * 1.1;
  const X = (t) => 6 + ((W - 12) * t) / Math.max(1, n - 1);
  const Y = (s) => H - 6 - ((H - 12) * s) / top;
  g.strokeStyle = "#888";
  g.setLineDash([3, 3]);
  g.beginPath();
  g.moveTo(X(meta.onset), 0);
  g.lineTo(X(meta.onset), H);
  g.stroke();
  if (meta.score_threshold !== null) {
    g.strokeStyle = "#e53935";
    g.beginPath();
    g.moveTo(0, Y(meta.score_threshold));
    g.lineTo(W, Y(meta.score_threshold));
    g.stroke();
  }
  g.setLineDash([]);
  g.strokeStyle = "#ddd";
  g.beginPath();
  meta.frames.forEach((f, t) => (t ? g.lineTo(X(t), Y(f.score)) : g.moveTo(X(t), Y(f.score))));
  g.stroke();
  for (const f of meta.frames) {
    g.fillStyle = f.alarm ? "#e53935" : "#43a047";
    g.fillRect(X(f.t) - 1.5, Y(f.score) - 1.5, 3, 3);
  }
  g.strokeStyle = "#fff";
  g.beginPath();
  g.moveTo(X(cursor), 0);
  g.lineTo(X(cursor), H);
  g.stroke();
  g.fillStyle = "#ccc";
  g.font = "10px sans-serif";
  g.fillText("score (red line: p = α) · dashed: fault onset", 8, 12);
}

/**
 * el: a container; handle: net.createHandler's handle; remember(id, record) lets the viewer draw
 * chips and vias; planes: the scene's 4 layer meshes (markers are their children, so they follow
 * the layer peel); url: the replay JSON.
 */
export function createHealthPanel(el, { handle, remember, planes, url }) {
  el.innerHTML = `
    <div><b>health monitor</b> (simulated in-service board)
      <button id="hm-load">load</button> <button id="hm-play" disabled>play</button>
      fps <input id="hm-fps" type="number" value="4" min="0.5" max="20" step="0.5" style="width:3.5em"></div>
    <div><input id="hm-pos" type="range" min="0" max="0" value="0" style="width:300px" disabled></div>
    <canvas id="hm-chart" width="300" height="90"></canvas>
    <div id="hm-msg" style="max-width:44ch;font-size:12px"></div>
    <ol id="hm-rank" style="margin:0;padding-left:1.4em;font-size:11px;max-width:44ch"></ol>
    <div id="hm-info" style="max-width:44ch;font-size:10px;color:#aaa"></div>
    <div style="font-size:10px;color:#ccc">sensors: <span style="color:#43a047">●</span> in band
      <span style="color:#ffb300">●</span> above <span style="color:#e53935">●</span> above, alarm
      <span style="color:#1e88e5">●</span> below</div>`;
  const $ = (id) => el.querySelector(`#${id}`);
  let meta = null;
  let pos = 0;
  let timer = null;
  let shownField = null;
  let markers = [];
  let outline = null;
  const say = (t) => ($("hm-msg").textContent = t);

  function clearScene() {
    for (const m of markers) m.parent?.remove(m);
    markers = [];
    if (outline) outline.parent?.remove(outline);
    outline = null;
  }
  function buildMarkers() {
    clearScene();
    const geom = new THREE.SphereGeometry(MARKER_RADIUS_M, 12, 8);
    markers = meta.sensors.map((cell) => {
      const m = new THREE.Mesh(geom, new THREE.MeshBasicMaterial({ color: STATE_COLOUR.ok }));
      const p = cellToLocal(cell, meta.N, BOARD_WIDTH_M);
      m.position.set(p.x, MARKER_LIFT_M, p.z);
      m.name = `sensor-${cell.join("-")}`;
      planes[cell[0]].add(m);
      return m;
    });
  }
  function showRegion(key) {
    if (outline) outline.parent?.remove(outline);
    outline = null;
    const pts = regionOutline(faultRegion(meta, key), BOARD_WIDTH_M);
    if (!pts.length) return;
    const g = new THREE.BufferGeometry().setFromPoints(pts.map((p) => new THREE.Vector3(p.x, MARKER_LIFT_M, p.z)));
    const mat = new THREE.LineBasicMaterial({ color: REGION_COLOUR });
    outline = pts.length > 2 ? new THREE.LineLoop(g, mat) : new THREE.Line(g, mat);
    planes[0].add(outline);
  }
  function show(i) {
    pos = i;
    $("hm-pos").value = String(i);
    const f = meta.frames[i];
    const key = fieldKey(meta, f);
    if (key !== shownField) {
      const r = handle(JSON.stringify(meta.messages[key]));
      if (!r.ok) return say(`field ${key} rejected: ${r.error}`);
      shownField = key;
    }
    sensorStates(meta, f).forEach((s, j) => markers[j].material.color.setHex(STATE_COLOUR[s]));
    showRegion(f.alarm && f.ranking.length ? f.ranking[0].key : "healthy");
    drawChart($("hm-chart"), meta, i);
    say(frameText(meta, f));
    $("hm-rank").innerHTML = "";
    for (const c of f.ranking) {
      const li = document.createElement("li");
      li.textContent = `${faultLabel(meta, c.key)} (mismatch ${c.d.toPrecision(3)})${c.key === meta.true_fault ? " ✓ injected" : ""}`;
      $("hm-rank").append(li);
    }
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    $("hm-play").textContent = "play";
  }
  $("hm-play").addEventListener("click", () => {
    if (timer) return stop();
    if (pos >= meta.frames.length - 1) pos = -1;
    $("hm-play").textContent = "pause";
    timer = setInterval(() => {
      if (pos >= meta.frames.length - 1) return stop();
      show(pos + 1);
    }, 1000 / Math.max(0.5, Number($("hm-fps").value) || 4));
  });
  $("hm-pos").addEventListener("input", () => {
    stop();
    show(Number($("hm-pos").value));
  });
  $("hm-load").addEventListener("click", async () => {
    stop();
    say(`loading ${url} …`);
    try {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`${url}: ${r.status} ${r.statusText}`);
      meta = checkReplay(await r.json());
      for (const [id, rec] of Object.entries(meta.records)) remember(id, rec);
      shownField = null;
      buildMarkers();
      const pv = meta.provenance ?? {};
      $("hm-info").textContent = `Injected: ${faultLabel(meta, meta.true_fault)} from frame ${meta.onset + 1}. ` +
        `${meta.sensors.length} sensors, σ = ${meta.sigma} K, α = ${meta.alpha}, ${meta.n_cal} calibration frames. ` +
        `Commit ${pv.commit ?? "?"}${pv.reportable === false ? " · development run, not reportable" : ""}.`;
      $("hm-pos").max = String(meta.frames.length - 1);
      $("hm-pos").disabled = false;
      $("hm-play").disabled = false;
      show(0);
    } catch (e) {
      say(`could not load the health replay: ${e.message} (python -m experiments.health_e1 --replay-out …)`);
    }
  });
  say("press load");
  return { stop, clear: clearScene };
}
