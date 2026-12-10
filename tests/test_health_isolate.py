"""Candidate-fault isolation and the Lemma M elimination (docs/health_monitoring_plan.md §0a)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from data.raster import rasterise
from data.sampler import sample_board
from health.detect import certify_reference
from health.faults import MONOTONE_UP, inject
from health.isolate import (
    HEALTHY,
    candidate_faults,
    candidate_readings,
    isolate,
    lower_side_threshold,
    monotone_excluded,
)
from health.sensors import measure, read
from solvers.fvm import assemble_board, solve_direct
from twinheat import spec as specmod

ROOT = Path(__file__).resolve().parents[1]
SPEC = specmod.load(ROOT / "config" / "spec_v2.yaml")
N = 24
SEV = {"via_array_degraded": 0.1, "convection_fouled": 0.5, "chip_power_drift": 1.5}
CELLS = [(0, y, x) for y in (3, 9, 15, 21) for x in (3, 9, 15, 21)] + \
        [(3, y, x) for y in (6, 18) for x in (6, 18)]


def _solve(rec: dict) -> np.ndarray:
    A, b = assemble_board(SPEC, rasterise(rec, SPEC, N), rec["dirichlet_edges"])
    return solve_direct(A, b).reshape(4, N, N)


def _board(seed: int = 0) -> dict:
    for s in range(seed, seed + 500):
        rec = sample_board(s, "id")
        if rec["via_arrays"] and rec["dirichlet_edges"] and rec["convection"]["forced_zone"]:
            return rec
    raise AssertionError("no board with vias, an edge and a fan")


# ------------------------------------------------------------------------------ candidates

def test_candidates_cover_every_applicable_fault_once():
    rec = _board()
    cands = candidate_faults(rec, SEV)
    types = [c["type"] for c in cands]
    assert types.count("via_array_degraded") == len(rec["via_arrays"])
    assert types.count("chip_power_drift") == len(rec["chips"])
    assert types.count("heat_sink_lost") == len(rec["dirichlet_edges"])
    assert types.count("fan_off") == 1 and types.count("convection_fouled") == 1
    assert len({str(sorted(c.items())) for c in cands}) == len(cands)
    for c in cands:
        inject(rec, c)  # every candidate is a valid fault for this board


def test_candidates_need_every_severity():
    with pytest.raises(ValueError, match="chip_power_drift"):
        candidate_faults(_board(), {"via_array_degraded": 0.1, "convection_fouled": 0.5})


def test_candidate_readings_include_healthy_first():
    rec = _board()
    names, Y = candidate_readings(rec, SEV, CELLS, _solve)
    assert names[0] == HEALTHY and Y.shape == (len(names), len(CELLS))
    np.testing.assert_allclose(Y[0], read(_solve(rec), CELLS))


# ------------------------------------------------------------------------------ isolation

def test_noise_free_isolation_finds_the_injected_fault():
    rec = _board()
    names, Y = candidate_readings(rec, SEV, CELLS, _solve)
    for fault in names:
        if fault == HEALTHY:
            continue
        y = read(_solve(inject(rec, fault)), CELLS)
        ranking = isolate(y, names, Y, sigma=0.05)
        assert ranking[0][0] == fault, f"{fault} ranked {ranking[:3]}"
        assert ranking[0][1] == pytest.approx(0.0, abs=1e-12)


def test_ranking_is_sorted_and_complete():
    rec = _board()
    names, Y = candidate_readings(rec, SEV, CELLS, _solve)
    y = Y[3] + 0.01
    r = isolate(y, names, Y, sigma=0.05)
    assert [n for n, _ in sorted(r, key=lambda t: t[1])] == [n for n, _ in r]
    assert len(r) == len(names)


# --------------------------------------------------------------------- Lemma M elimination

def test_lower_side_threshold_is_the_exact_gaussian_max_quantile():
    m, alpha = 20, 0.05
    t = lower_side_threshold(m, alpha)
    assert norm.cdf(t) ** m == pytest.approx(1 - alpha, rel=1e-12)


def test_monotone_faults_are_excluded_only_when_a_sensor_reads_certifiably_low():
    rec = _board()
    A, b = assemble_board(SPEC, rasterise(rec, SPEC, N), rec["dirichlet_edges"])
    ref = certify_reference(A, b, solve_direct(A, b))
    healthy = read(ref.x, CELLS)
    t = lower_side_threshold(len(CELLS), 0.05)
    assert not monotone_excluded(healthy, ref, CELLS, sigma=0.05, threshold=t)
    low = healthy.copy()
    low[0] -= 1.0  # 20 σ below the certified band
    assert monotone_excluded(low, ref, CELLS, sigma=0.05, threshold=t)


def test_monotone_exclusion_rarely_rejects_a_true_monotone_fault():
    """P(wrongly excluding a monotone fault) ≤ α under Gaussian noise (Lemma M + exact quantile)."""
    rec = _board()
    A, b = assemble_board(SPEC, rasterise(rec, SPEC, N), rec["dirichlet_edges"])
    ref = certify_reference(A, b, solve_direct(A, b))
    sigma, alpha = 0.05, 0.05
    t = lower_side_threshold(len(CELLS), alpha)
    rng = np.random.Generator(np.random.PCG64(9))
    faulty = _solve(inject(rec, {"type": "convection_fouled", "factor": 0.9}))
    assert "convection_fouled" in MONOTONE_UP
    k = 2000
    wrong = sum(monotone_excluded(measure(faulty, CELLS, sigma, rng), ref, CELLS, sigma=sigma,
                                  threshold=t) for _ in range(k))
    assert wrong / k <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / k)


def test_isolate_drops_monotone_candidates_when_told_to():
    rec = _board()
    names, Y = candidate_readings(rec, SEV, CELLS, _solve)
    r = isolate(Y[0], names, Y, sigma=0.05, exclude_monotone=True)
    assert all(n == HEALTHY or n["type"] not in MONOTONE_UP for n, _ in r)


@pytest.mark.parametrize("m, alpha, match", [(0, 0.05, "sensors"), (5, 0.0, "alpha"),
                                             (5, 1.0, "alpha")])
def test_threshold_rejects_bad_input(m, alpha, match):
    with pytest.raises(ValueError, match=match):
        lower_side_threshold(m, alpha)
