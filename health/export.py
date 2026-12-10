"""Health replay file for the viewer (docs/health_monitoring_plan.md §0a, item 9).

One board, one injected fault, a stream of noisy sensor frames: healthy before `onset`, faulty
from `onset` on. For every frame the file records the readings, the detector's score, p-value
and alarm, the Lemma M exclusion, and (after an alarm) the top candidates of the isolation.
The viewer (viewer/src/health.js) plays it with no server.

Fields travel as contract-valid `verified` messages (contracts/schemas/verified.json, B6), so the
viewer shows them through its validated handler:
  "healthy": the certified reference x, cert = max w + the float16 rounding of x, rounded up;
  one message per candidate that is ever ranked first: that hypothesis's exactly solved field,
  cert null ("solved to tolerance", as the schema allows).
Schema of the file itself: "twinheat-health-replay/0" (not a contract; an offline demo file).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from contracts.f16 import encode
from contracts.validate import validate
from health.detect import CertifiedReference, conformal_p_value, frame_score
from health.faults import inject
from health.isolate import HEALTHY, Candidate, isolate, monotone_excluded
from health.sensors import read

__all__ = ["SCHEMA", "candidate_key", "replay", "write_replay"]

SCHEMA = "twinheat-health-replay/0"
TOP_K = 3  # candidates listed per alarmed frame (display only)


def candidate_key(c: Candidate) -> str:
    """Stable text key of a candidate: "healthy" or "type(k=v,...)"."""
    if c == HEALTHY:
        return HEALTHY
    rest = ",".join(f"{k}={c[k]}" for k in sorted(c) if k != "type")
    return f"{c['type']}({rest})"


def _f16_up(x: np.ndarray) -> float:
    d = np.abs(x - x.astype("<f2").astype(np.float64))
    return float(np.nextafter(d.max(), math.inf))


def _verified(msg_id: str, theta: np.ndarray, cert: float | None, stop_reason: str
              ) -> dict[str, Any]:
    msg = {"schema_version": "1.0", "type": "verified", "id": msg_id,
           "theta": encode(theta.astype(np.float64)), "cert": cert, "iters": 0, "ms": 0.0,
           "stop_reason": stop_reason, "shape": list(theta.shape)}
    validate(msg, "verified")
    return msg


def replay(record: dict[str, Any], ref: CertifiedReference,
           cells: Sequence[tuple[int, int, int]], *, sigma: float, alpha: float,
           cal_scores: np.ndarray, names: Sequence[Candidate], Y: np.ndarray, fault_index: int,
           n_frames: int, onset: int, rng: np.random.Generator, threshold: float,
           solve: Callable[[dict[str, Any]], np.ndarray], provenance: dict[str, Any]
           ) -> dict[str, Any]:
    """The replay dict (module docstring). names, Y: health.isolate.candidate_readings output;
    fault_index: the injected candidate (≥ 1, 0 is healthy); threshold: the Lemma M lower-side
    threshold (health.isolate.lower_side_threshold); solve(record) -> θ [4, N, N] for the fields
    of candidates ranked first."""
    if not 1 <= fault_index < len(names):
        raise ValueError(f"fault_index must name a fault candidate in 1..{len(names) - 1}, "
                         f"got {fault_index}")
    if not 0 < onset < n_frames:
        raise ValueError(f"onset must lie in 1..{n_frames - 1} (some healthy frames, then the "
                         f"fault), got {onset} of {n_frames}")
    cal = np.asarray(cal_scores, dtype=np.float64)
    frames, firsts = [], set()
    for t in range(n_frames):
        truth = Y[0] if t < onset else Y[fault_index]
        y = truth + sigma * rng.standard_normal(truth.size)
        s = frame_score(y, ref, cells, sigma)
        p = conformal_p_value(s, cal)
        f: dict[str, Any] = {"t": t, "y": y.tolist(), "score": s, "p": p, "alarm": p <= alpha,
                             "monotone_excluded": False, "ranking": []}
        if f["alarm"]:
            ex = monotone_excluded(y, ref, cells, sigma=sigma, threshold=threshold)
            ranked = isolate(y, names, Y, sigma, exclude_monotone=ex)[:TOP_K]
            f["monotone_excluded"] = ex
            f["ranking"] = [{"key": candidate_key(c), "d": d} for c, d in ranked]
            firsts.add(candidate_key(ranked[0][0]))
        frames.append(f)

    by_key = {candidate_key(c): c for c in names}
    messages = {HEALTHY: _verified(record["id"], ref.x,
                                   float(np.nextafter(ref.w.max() + _f16_up(ref.x), math.inf)),
                                   "health: certified healthy reference")}
    records = {record["id"]: record}
    for key in sorted(firsts - {HEALTHY}):
        rec = inject(record, by_key[key])
        records[rec["id"]] = rec
        messages[key] = _verified(rec["id"], np.asarray(solve(rec), dtype=np.float64), None,
                                  "health: field of the fault hypothesis (exact solve)")
    s_sorted = np.sort(cal)
    k = math.ceil((cal.size + 1) * (1 - alpha))
    return {
        "schema": SCHEMA, "provenance": provenance, "record_id": record["id"],
        "records": records, "candidates": {candidate_key(c): c for c in names},
        "true_fault": candidate_key(names[fault_index]), "onset": onset,
        "sensors": [list(map(int, c)) for c in cells], "N": int(ref.x.shape[-1]),
        "sigma": sigma, "alpha": alpha, "n_cal": int(cal.size),
        # the score above which p <= alpha (∞ when the calibration set is too small)
        "score_threshold": float(s_sorted[k - 1]) if k <= cal.size else None,
        "sensor_ref": {"x": read(ref.x, cells).tolist(), "w": read(ref.w, cells).tolist()},
        "messages": messages, "frames": frames,
    }


def write_replay(path: str | Path, data: dict[str, Any]) -> Path:
    """Write the replay as JSON (no NaN or ∞ allowed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    return path
