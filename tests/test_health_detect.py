"""Certified residual and conformal p-value (docs/health_monitoring_plan.md §3.2)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from certify.pointwise import pointwise_bound
from data.raster import rasterise
from data.sampler import sample_board
from gate.aci_audit import conformal_quantile
from health.detect import certified_residual, conformal_p_value
from solvers.fvm import assemble_board, solve_direct
from twinheat import spec as specmod

ROOT = Path(__file__).resolve().parents[1]
SPEC = specmod.load(ROOT / "config" / "spec_v2.yaml")
N = 24


# ------------------------------------------------------------------------ certified residual

def test_certified_residual_is_the_excess_over_the_band():
    y = np.array([10.0, 10.0, 10.0, 10.0])
    mu = np.array([10.0, 9.0, 12.0, 10.5])
    w = np.array([0.5, 0.5, 0.5, 1.0])
    rho = certified_residual(y, mu, w)
    assert rho.shape == y.shape
    assert rho[0] == 0.0 and rho[3] == 0.0
    assert 0.0 <= rho[1] <= 0.5 and rho[1] > 0.5 - 1e-12
    assert 0.0 <= rho[2] <= 1.5 and rho[2] > 1.5 - 1e-12


def test_certified_residual_rounds_down():
    """ρ is a lower bound on the true excess, so rounding may only make it smaller."""
    rng = np.random.Generator(np.random.PCG64(0))
    y, mu, w = rng.random(10_000) * 100, rng.random(10_000) * 100, rng.random(10_000)
    rho = certified_residual(y, mu, w)
    from fractions import Fraction
    for i in range(0, 10_000, 97):
        exact = max(Fraction(0), abs(Fraction(y[i]) - Fraction(mu[i])) - Fraction(w[i]))
        assert Fraction(rho[i]) <= exact


@pytest.mark.parametrize("bad, match", [
    (dict(w=np.array([-1.0, 0.0])), "w must be"),
    (dict(y=np.array([np.nan, 1.0])), "y must be"),
    (dict(mu=np.array([1.0, 2.0, 3.0])), "shape"),
])
def test_certified_residual_rejects_bad_input(bad, match):
    args = dict(y=np.array([1.0, 2.0]), mu=np.array([1.0, 2.0]), w=np.array([0.1, 0.1]))
    args.update(bad)
    with pytest.raises(ValueError, match=match):
        certified_residual(**args)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_alarm_from_surrogate_error_on_a_healthy_board(seed):
    """Proposed B9: noise-free healthy readings give ρ = 0 at every cell, whatever the
    surrogate error, when w comes from the Lemma 2(c) certificate."""
    rec = sample_board(seed, "id")
    A, b = assemble_board(SPEC, rasterise(rec, SPEC, N), rec["dirichlet_edges"])
    theta = solve_direct(A, b)
    rng = np.random.Generator(np.random.PCG64(seed))
    mu = theta * (1 + 0.05 * rng.standard_normal(theta.size))  # emulated surrogate error
    w = pointwise_bound(A, b, mu)
    assert np.all(np.abs(theta - mu) <= w)  # the certificate itself (B7)
    rho = certified_residual(theta, mu, w)
    assert np.all(rho == 0.0)
    raw = np.abs(theta - mu)
    assert raw.max() > 0  # an uncertified residual would have fired


# --------------------------------------------------------------------- conformal p-value

def test_p_value_formula():
    cal = np.array([1.0, 2.0, 3.0, 4.0])
    assert conformal_p_value(5.0, cal) == 1 / 5
    assert conformal_p_value(0.0, cal) == 1.0
    assert conformal_p_value(2.5, cal) == 3 / 5
    assert conformal_p_value(3.0, cal) == 3 / 5  # ties count against the test point


def test_p_values_are_exactly_uniform_under_exchangeability():
    """Leave-one-out over n+1 distinct scores gives each of 1/(n+1), …, 1 exactly once."""
    rng = np.random.Generator(np.random.PCG64(1))
    s = rng.random(50)  # n + 1 = 50: each test point against n = 49 calibration scores
    ps = sorted(conformal_p_value(s[i], np.delete(s, i)) for i in range(s.size))
    np.testing.assert_array_equal(ps, np.arange(1, 51) / 50)


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1, 0.3])
def test_p_value_alarm_matches_the_split_conformal_quantile(alpha):
    """p ≤ α ⟺ score > the D8 quantile (gate/aci_audit.conformal_quantile), no ties."""
    rng = np.random.Generator(np.random.PCG64(2))
    cal = rng.random(200)
    q = conformal_quantile(cal, alpha)
    for x in rng.random(500) * 1.2:
        assert (conformal_p_value(x, cal) <= alpha) == (x > q)


@pytest.mark.parametrize("score, cal, match", [
    (math.nan, [1.0], "score"),
    (1.0, [], "empty"),
    (1.0, [1.0, math.inf], "finite"),
])
def test_p_value_rejects_bad_input(score, cal, match):
    with pytest.raises(ValueError, match=match):
        conformal_p_value(score, np.asarray(cal))
