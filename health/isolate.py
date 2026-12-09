"""Candidate-fault isolation (docs/health_monitoring_plan.md §0a, item 7).

After an alarm, the fault is one of a short list of candidates for this board: every fault type of
health/faults.py at every place it can occur, each at the experiment's severity
(config/health.yaml `severities`), plus "healthy". Each candidate's field is solved once per board,
so ranking a sensor frame costs no solve.

Ranking. With independent Gaussian sensor noise of known σ, the candidate with the smallest
Σ_j (y_j − θ_c,j)² / σ² is the maximum-likelihood one among the candidates. isolate returns every
candidate with that distance, smallest first. The severities are fixed, so a fault of another
severity is matched only approximately (a limitation to report).

Lemma M elimination. For a monotone fault (health.faults.MONOTONE_UP) θ' ≥ θ₀ in every cell
(tests/test_health_faults.py, draft proof, UNSURE until N signs it off). With a certified
reference |θ₀ − x| ≤ w and readings y_j = θ'_j + n_j:
    (x_j − w_j) − y_j ≤ θ₀_j − θ'_j − n_j ≤ −n_j.
So the lower-side score L = max_j ((x_j − w_j) − y_j) / σ is at most max_j (−n_j / σ), whose law is
known for i.i.d. N(0, σ²) noise: P(max_j −n_j/σ > t) = 1 − Φ(t)^m. With t = Φ⁻¹((1 − α)^(1/m)),
excluding every monotone candidate when L > t wrongly excludes a true monotone fault with
probability ≤ α. This holds only under the Gaussian, independent, known-σ noise model (an open
decision, config/health.yaml).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import norm

from health.detect import CertifiedReference
from health.faults import MONOTONE_UP, inject
from health.sensors import read

__all__ = ["HEALTHY", "candidate_faults", "candidate_readings", "isolate",
           "lower_side_threshold", "monotone_excluded"]

HEALTHY = "healthy"
_SEVERITY_KEY = {"via_array_degraded": "remaining", "convection_fouled": "factor",
                 "chip_power_drift": "factor"}

Candidate = str | dict[str, Any]


def candidate_faults(record: dict[str, Any], severities: Mapping[str, float]
                     ) -> list[dict[str, Any]]:
    """Every fault this board can have, each at the given severity (health/faults.py types)."""
    missing = [k for k in _SEVERITY_KEY if severities.get(k) is None]
    if missing:
        raise ValueError(f"severities missing for {missing} (config/health.yaml)")
    out: list[dict[str, Any]] = []
    for i in range(len(record["via_arrays"])):
        out.append({"type": "via_array_degraded", "index": i,
                    "remaining": severities["via_array_degraded"]})
    fz = record["convection"]["forced_zone"]
    if fz is not None and fz["h_top"] > record["convection"]["h_top"]:
        out.append({"type": "fan_off"})
    out.append({"type": "convection_fouled", "factor": severities["convection_fouled"]})
    for e in record["dirichlet_edges"]:
        out.append({"type": "heat_sink_lost", "edge": e})
    for i in range(len(record["chips"])):
        out.append({"type": "chip_power_drift", "index": i,
                    "factor": severities["chip_power_drift"]})
    for f in out:
        inject(record, f)  # validates each candidate now, not at ranking time
    return out


def candidate_readings(record: dict[str, Any], severities: Mapping[str, float],
                       cells: Sequence[tuple[int, int, int]],
                       solve: Callable[[dict[str, Any]], np.ndarray],
                       ) -> tuple[list[Candidate], np.ndarray]:
    """(names, Y): names[0] = HEALTHY then candidate_faults; Y [n_candidates, n_sensors] (K),
    each row the noise-free readings of that candidate's field. solve(record) -> θ [4, N, N]."""
    names: list[Candidate] = [HEALTHY, *candidate_faults(record, severities)]
    rows = [read(solve(record if f == HEALTHY else inject(record, f)), cells) for f in names]
    return names, np.stack(rows)


def isolate(y: np.ndarray, names: Sequence[Candidate], Y: np.ndarray, sigma: float, *,
            exclude_monotone: bool = False) -> list[tuple[Candidate, float]]:
    """Candidates ranked by Σ_j ((y_j − Y_c,j) / σ)², smallest first.

    exclude_monotone drops every MONOTONE_UP candidate (use it when monotone_excluded is True).
    """
    if not (isinstance(sigma, int | float) and math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be a positive number of kelvin, got {sigma!r}")
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.shape != (len(names), y.size):
        raise ValueError(f"Y must be [{len(names)}, {y.size}], got {Y.shape}")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(Y))):
        raise ValueError("y and Y must be finite")
    d = (((y[None, :] - Y) / sigma) ** 2).sum(axis=1)
    keep = [k for k, n in enumerate(names)
            if not (exclude_monotone and n != HEALTHY and n["type"] in MONOTONE_UP)]
    order = sorted(keep, key=lambda k: d[k])
    return [(names[k], float(d[k])) for k in order]


def lower_side_threshold(n_sensors: int, alpha: float) -> float:
    """t with P(max of n i.i.d. N(0, 1) > t) = alpha: Φ⁻¹((1 − alpha)^(1/n))."""
    if isinstance(n_sensors, bool) or not isinstance(n_sensors, int) or n_sensors < 1:
        raise ValueError(f"n_sensors must be a positive int, got {n_sensors!r}")
    if not (math.isfinite(alpha) and 0 < alpha < 1):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    return float(norm.ppf((1 - alpha) ** (1 / n_sensors)))


def monotone_excluded(y: np.ndarray, ref: CertifiedReference,
                      cells: Sequence[tuple[int, int, int]], *, sigma: float,
                      threshold: float) -> bool:
    """True when some sensor reads certifiably below the healthy band: L > threshold, with
    L = max_j ((x_j − w_j) − y_j) / σ (module docstring)."""
    if not (isinstance(sigma, int | float) and math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be a positive number of kelvin, got {sigma!r}")
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if y.size != len(cells):
        raise ValueError(f"readings y has {y.size} values for {len(cells)} sensor cells")
    lo = read(ref.x, cells) - read(ref.w, cells)
    return bool(((lo - y) / sigma).max() > threshold)
