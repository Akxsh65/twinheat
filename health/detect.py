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

Certified reference. Lemma 2(c) applied to μ itself is loose on the 4-layer board (E13; decision
"pointwise w by AMG-CG"), far wider than a fault's signature. So the healthy reference is
certified once per board, on a field refined from μ (for example PCG warm-started from μ until the
certificate reaches τ_v, CLAUDE.md §8.4), and every sensor frame is then scored against it with no
solve. certify_reference takes any such field and returns it with its pointwise bound w.

frame_score uses the score "max_whitened" = max_j ρ_j / σ, a proposal (config/health.yaml
`score`): the conformal guarantee holds for any score, and the score only affects detection power.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from certify.kappa import multigrid, positive_z
from certify.pointwise import pointwise_bound
from health.sensors import read

__all__ = ["CertifiedReference", "certified_residual", "certify_reference", "conformal_p_value",
           "conformal_p_values", "frame_score"]


@dataclass(frozen=True)
class CertifiedReference:
    """Healthy field x [4, N, N] (K) and w [4, N, N] (K) with |θ₀ − x| ≤ w in every cell."""

    x: np.ndarray
    w: np.ndarray


def certify_reference(A: sp.spmatrix, b: np.ndarray, x: np.ndarray, *,
                      z_accel: str | None = None, z_iters: int = 3,
                      w_accel: str | None = None, w_iters: int = 4) -> CertifiedReference:
    """x with its Lemma 2(c) bound (certify.pointwise.pointwise_bound, validity asserted there).

    A, b: the healthy board's system (W/K, W); x: an approximation of θ₀ of length 4N² (K), as
    accurate as the band needs (the bound is only as tight as x is good).
    z_accel/z_iters: how z ≈ A⁻¹1 is built (certify.kappa.positive_z); w_accel/w_iters: how w₀ is
    built (pointwise_bound). Defaults are §8.4's (3 and 4 V-cycles); on the 4-layer board E13
    uses "cg" for both (docs/decisions.md, "kappa-hat z by AMG-CG", "pointwise w by AMG-CG").
    Validity never depends on these: z > 0, Az > 0 and A w ≥ |r| are all checked.
    Raises ValueError when no positive z is found (no certificate for this board).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n2 = x.size // 4
    n = math.isqrt(n2)
    if 4 * n * n != x.size:
        raise ValueError(f"x must have 4·N² entries, got {x.size}")
    ml = multigrid(A)
    pz = positive_z(A, z_iters, ml, z_accel)
    if pz is None:
        raise ValueError(f"no z > 0 with Az > 0 after {z_iters} iterations (accel {z_accel}): "
                         "no certified reference for this board; try z_accel='cg'")
    w = pointwise_bound(A, b, x, n_vcycles=w_iters, ml=ml, z_and_Az=pz, accel=w_accel)
    return CertifiedReference(x=x.reshape(4, n, n), w=w.reshape(4, n, n))


def frame_score(y: np.ndarray, ref: CertifiedReference, cells: Sequence[tuple[int, int, int]],
                sigma: float) -> float:
    """max_j ρ_j / σ for one sensor frame y (K) against the certified reference (score
    "max_whitened"). 0 when every reading lies inside the certified band."""
    if not (isinstance(sigma, int | float) and math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be a positive number of kelvin, got {sigma!r}")
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if y.size != len(cells):
        raise ValueError(f"readings y has {y.size} values for {len(cells)} sensor cells")
    rho = certified_residual(y, read(ref.x, cells), read(ref.w, cells))
    return float(rho.max() / sigma)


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


def conformal_p_values(scores: np.ndarray, cal_scores: np.ndarray) -> np.ndarray:
    """conformal_p_value for many test scores at once (same formula, vectorised)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    cal = np.sort(np.asarray(cal_scores, dtype=np.float64).reshape(-1))
    if cal.size == 0:
        raise ValueError("cal_scores is empty")
    if not (np.all(np.isfinite(cal)) and np.all(np.isfinite(s))):
        raise ValueError("scores and cal_scores must be finite")
    n_ge = cal.size - np.searchsorted(cal, s, side="left")
    return (1 + n_ge) / (cal.size + 1)
