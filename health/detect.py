"""Detection: certified residual and conformal p-value (docs/health_monitoring_plan.md §3.2).

certified_residual(y, μ, w) = max(0, |y − μ| − w) per sensor, rounded down. If w bounds the
surrogate error (|θ₀ − μ| ≤ w, Lemma 2(c), certify/pointwise.py), then for noise-free healthy
readings y = θ₀ the true excess is 0, and the rounded-down value is 0 too. So the surrogate alone
can never raise an alarm (proposed invariant B9). What ρ still contains is sensor noise,
manufacturing variation, or a real change of the board.

conformal_p_value(s, cal) = (1 + #{i : cal_i ≥ s}) / (n + 1). Under exchangeability of the test
score with n healthy calibration scores, P(p ≤ α) ≤ α. This is the dual of the split-conformal
quantile in gate/aci_audit.conformal_quantile (D8): with no ties, p ≤ α exactly when
s > conformal_quantile(cal, α). The p-value form is the one in Bates et al., *Ann. Statist.* 2023
(found by web search, not yet in CLAUDE.md §16 or docs/refs/; do not cite until it is added).

The score that maps ρ to a scalar, the sensor model and α are open decisions (plan §3.2,
config/health.yaml); they are not chosen here.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["certified_residual", "conformal_p_value"]


def _vector(name: str, v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a non-empty finite 1-D array, got shape {a.shape}")
    return a


def certified_residual(y: np.ndarray, mu: np.ndarray, w: np.ndarray) -> np.ndarray:
    """ρ = max(0, |y − μ| − w) per sensor (K), each step rounded down, so ρ ≤ the exact value.

    y: readings (K rise above ambient); mu: surrogate prediction at the same cells (K);
    w: certified bound on |θ₀ − μ| at those cells (K, ≥ 0), all 1-D of the same shape.
    """
    y, mu, w = _vector("y", y), _vector("mu", mu), _vector("w", w)
    if not (y.shape == mu.shape == w.shape):
        raise ValueError(f"y, mu, w must have the same shape, got {y.shape}, {mu.shape}, "
                         f"{w.shape}")
    if w.min() < 0:
        raise ValueError(f"w must be >= 0 (a bound on |error|), min is {w.min()}")
    # One rounding each: fl(a − b) is within half an ulp of the exact value, so stepping one ulp
    # towards −∞ gives a lower bound. abs() is exact.
    d = np.nextafter(np.abs(y - mu), -np.inf)
    rho = np.nextafter(d - w, -np.inf)
    return np.maximum(rho, 0.0)


def conformal_p_value(score: float, cal_scores: np.ndarray) -> float:
    """(1 + #{cal ≥ score}) / (n + 1); ties count against the test point (conservative)."""
    if isinstance(score, bool) or not isinstance(score, int | float | np.floating) \
            or not math.isfinite(score):
        raise ValueError(f"score must be a finite number, got {score!r}")
    cal = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
    if cal.size == 0:
        raise ValueError("cal_scores is empty")
    if not np.all(np.isfinite(cal)):
        raise ValueError("cal_scores must be finite")
    return (1 + int(np.count_nonzero(cal >= score))) / (cal.size + 1)
