"""Fault injection (docs/health_monitoring_plan.md §3.1) and the monotone-fault lemma.

Lemma M (draft, UNSURE until the checker signs it off, CLAUDE.md §0 rule 9): let A, A' be
nonsingular M-matrices with A − A' = D diagonal, D ≥ 0, and b' ≥ b ≥ 0. Then θ' = A'⁻¹b' ≥ θ = A⁻¹b.
Proof: θ' − θ = A'⁻¹(b' − b) + A'⁻¹(A − A')A⁻¹b = A'⁻¹(b' − b) + A'⁻¹Dθ, and A'⁻¹ ≥ 0, θ ≥ 0.
The tests check the hypotheses exactly on the assembled matrices (no tolerance) and the
conclusion numerically on direct solves.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from data.raster import rasterise
from data.sampler import sample_board
from health.faults import FAULT_TYPES, MONOTONE_UP, inject
from solvers.fvm import assemble_board, solve_direct
from solvers.mmatrix_test import assert_m_matrix
from twinheat import spec as specmod

ROOT = Path(__file__).resolve().parents[1]
SPEC = specmod.load(ROOT / "config" / "spec_v2.yaml")
N = 32
SEEDS = range(8)


def _board_with(seed: int, *, forced: bool | None = None, edges: bool | None = None,
                vias: bool | None = None) -> dict:
    """The first ID board at or after `seed` with the requested features (deterministic)."""
    for s in range(seed, seed + 500):
        rec = sample_board(s, "id")
        if forced is not None and (rec["convection"]["forced_zone"] is not None) != forced:
            continue
        if edges is not None and bool(rec["dirichlet_edges"]) != edges:
            continue
        if vias is not None and bool(rec["via_arrays"]) != vias:
            continue
        return rec
    raise AssertionError(f"no board with forced={forced} edges={edges} vias={vias} near {seed}")


def _faults_for(rec: dict) -> list[dict]:
    out = [{"type": "convection_fouled", "factor": 0.5},
           {"type": "chip_power_drift", "index": 0, "factor": 1.5}]
    if rec["convection"]["forced_zone"] is not None:
        out.append({"type": "fan_off"})
    if rec["dirichlet_edges"]:
        out.append({"type": "heat_sink_lost", "edge": rec["dirichlet_edges"][0]})
    if rec["via_arrays"]:
        out.append({"type": "via_array_degraded", "index": 0, "remaining": 0.25})
    return out


def _system(rec: dict) -> tuple[sp.csr_matrix, np.ndarray]:
    A, b = assemble_board(SPEC, rasterise(rec, SPEC, N), rec["dirichlet_edges"])
    return sp.csr_matrix(A), np.asarray(b)


# ------------------------------------------------------------------------------- the injector

def test_fault_types_are_listed_and_monotone_ones_are_a_subset():
    assert set(MONOTONE_UP) < set(FAULT_TYPES)
    assert "via_array_degraded" not in MONOTONE_UP


@pytest.mark.parametrize("seed", SEEDS)
def test_inject_returns_a_valid_new_record_and_leaves_the_input_alone(seed):
    rec = _board_with(seed)
    before = copy.deepcopy(rec)
    for f in _faults_for(rec):
        out = inject(rec, f)
        assert rec == before, f"inject modified its input for {f}"
        assert out["id"] != rec["id"]
        rasterise(out, SPEC, N)  # validates against contracts/schemas/board_record.json


def test_each_fault_changes_only_its_parameter():
    rec = _board_with(0, forced=True, edges=True, vias=True)
    out = inject(rec, {"type": "via_array_degraded", "index": 0, "remaining": 0.25})
    assert out["via_arrays"][0]["density_per_mm2"] == 0.25 * rec["via_arrays"][0]["density_per_mm2"]
    assert out["chips"] == rec["chips"] and out["convection"] == rec["convection"]

    out = inject(rec, {"type": "fan_off"})
    assert out["convection"]["forced_zone"] is None
    assert out["convection"]["h_top"] == rec["convection"]["h_top"]

    out = inject(rec, {"type": "convection_fouled", "factor": 0.5})
    assert out["convection"]["h_top"] == 0.5 * rec["convection"]["h_top"]
    assert out["convection"]["h_bot"] == 0.5 * rec["convection"]["h_bot"]
    fz, fz0 = out["convection"]["forced_zone"], rec["convection"]["forced_zone"]
    assert fz["h_top"] == 0.5 * fz0["h_top"]

    e = rec["dirichlet_edges"][0]
    out = inject(rec, {"type": "heat_sink_lost", "edge": e})
    assert out["dirichlet_edges"] == [x for x in rec["dirichlet_edges"] if x != e]

    out = inject(rec, {"type": "chip_power_drift", "index": 0, "factor": 1.5})
    assert out["chips"][0]["P"] == 1.5 * rec["chips"][0]["P"]
    assert out["chips"][1:] == rec["chips"][1:]


@pytest.mark.parametrize("fault, match", [
    ({"type": "no_such_fault"}, "unknown fault type"),
    ({"type": "via_array_degraded", "index": 0, "remaining": 1.0}, "remaining"),
    ({"type": "via_array_degraded", "index": 0, "remaining": -0.1}, "remaining"),
    ({"type": "via_array_degraded", "index": 99, "remaining": 0.5}, "index"),
    ({"type": "convection_fouled", "factor": 1.0}, "factor"),
    ({"type": "convection_fouled", "factor": 0.0}, "factor"),
    ({"type": "chip_power_drift", "index": 0, "factor": 1.0}, "factor"),
    ({"type": "chip_power_drift", "index": 0, "factor": float("nan")}, "factor"),
    ({"type": "chip_power_drift", "index": True, "factor": 1.5}, "index"),
    ({"type": "heat_sink_lost", "edge": "Q"}, "edge"),
    ({"type": "fan_off", "extra": 1}, "unexpected"),
    ({"type": "convection_fouled"}, "missing"),
])
def test_bad_faults_raise_and_name_the_input(fault, match):
    rec = _board_with(0, forced=True, edges=True, vias=True)
    with pytest.raises(ValueError, match=match):
        inject(rec, fault)


def test_fan_off_needs_a_forced_zone_and_heat_sink_lost_needs_that_edge():
    no_fan = _board_with(0, forced=False)
    with pytest.raises(ValueError, match="forced_zone"):
        inject(no_fan, {"type": "fan_off"})
    no_edge = _board_with(0, edges=False)
    with pytest.raises(ValueError, match="not heat-sunk"):
        inject(no_edge, {"type": "heat_sink_lost", "edge": "W"})


def test_fan_off_refuses_a_forced_zone_that_does_not_cool_more_than_the_base():
    rec = copy.deepcopy(_board_with(0, forced=True))
    rec["convection"]["forced_zone"]["h_top"] = rec["convection"]["h_top"]
    with pytest.raises(ValueError, match="not a cooling loss"):
        inject(rec, {"type": "fan_off"})


# ------------------------------------------------------------------- Lemma M, hypotheses exact

@pytest.mark.parametrize("seed", SEEDS)
def test_monotone_faults_meet_lemma_m_hypotheses_exactly(seed):
    rec = _board_with(seed)
    A, b = _system(rec)
    for f in _faults_for(rec):
        if f["type"] not in MONOTONE_UP:
            continue
        A2, b2 = _system(inject(rec, f))
        assert_m_matrix(A2, context=f"{rec['id']} + {f}")
        D = (A - A2).tocoo()
        D.eliminate_zeros()
        assert np.all(D.row == D.col), f"{f}: A − A' has off-diagonal entries"
        assert np.all(D.data >= 0), f"{f}: A − A' has a negative diagonal entry"
        assert np.all(b2 >= b) and np.all(b >= 0), f"{f}: b' ≥ b ≥ 0 fails"


def test_via_degradation_is_not_a_diagonal_change():
    """F1 changes off-diagonal couplings, so Lemma M does not apply (plan §3.1)."""
    rec = _board_with(0, vias=True)
    A, _ = _system(rec)
    A2, _ = _system(inject(rec, {"type": "via_array_degraded", "index": 0, "remaining": 0.25}))
    D = (A - A2).tocoo()
    D.eliminate_zeros()
    assert np.any(D.row != D.col)


@pytest.mark.parametrize("seed", SEEDS)
def test_monotone_faults_raise_the_field_everywhere(seed):
    """Lemma M's conclusion on direct solves (rel. residual 1e-10, so a tiny slack)."""
    rec = _board_with(seed)
    A, b = _system(rec)
    theta = solve_direct(A, b)
    for f in _faults_for(rec):
        if f["type"] not in MONOTONE_UP:
            continue
        A2, b2 = _system(inject(rec, f))
        theta2 = solve_direct(A2, b2)
        assert (theta2 - theta).min() >= -1e-8 * theta.max(), f"{rec['id']} + {f}"
        assert (theta2 - theta).max() > 0, f"{rec['id']} + {f}: the fault changed nothing"
