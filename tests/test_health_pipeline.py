"""Health config, sensor model and detector pipeline (docs/health_monitoring_plan.md §0a)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from data.raster import rasterise
from data.sampler import sample_board
from health import config as hconfig
from health.detect import certify_reference, conformal_p_value, frame_score
from health.faults import inject
from health.sensors import measure, read
from solvers.fvm import assemble_board, solve_direct
from twinheat import spec as specmod

ROOT = Path(__file__).resolve().parents[1]
SPEC = specmod.load(ROOT / "config" / "spec_v2.yaml")
N = 24

# Test-only values: they exercise the code and are never reported (CLAUDE.md §0 rule 11).
COMPLETE = {
    "health_config_version": "0", "provisional": True,
    "grid_N": N,
    "sensors": [[0, 12, 12], [0, 4, 20], [3, 12, 12], [3, 20, 4]],
    "sensor_noise_K": 0.05,
    "alpha": 0.1,
    "score": "max_whitened",
    "via_array_sensors": "none",
    "tau_v_K": 0.1,
    "severities": {"via_array_degraded": 0.25, "convection_fouled": 0.5,
                   "chip_power_drift": 1.5},
}


def _write(tmp_path: Path, d: dict) -> Path:
    p = tmp_path / "health.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return p


# --------------------------------------------------------------------------------- config

def test_null_values_are_listed_as_open_decisions(tmp_path):
    d = dict(COMPLETE, alpha=None, sensors=None,
             severities={**COMPLETE["severities"], "via_array_degraded": None})
    cfg = hconfig.load(_write(tmp_path, d), require_complete=False)
    assert hconfig.open_decisions(cfg) == ["sensors", "alpha", "severities.via_array_degraded"]
    with pytest.raises(hconfig.HealthConfigError, match="open decisions"):
        hconfig.load(_write(tmp_path, d))


def test_a_complete_config_loads(tmp_path):
    cfg = hconfig.load(_write(tmp_path, COMPLETE))
    assert cfg.sensors == [(0, 12, 12), (0, 4, 20), (3, 12, 12), (3, 20, 4)]
    assert hconfig.open_decisions(cfg) == []


@pytest.mark.parametrize("key, value, match", [
    ("sensors", [[4, 0, 0]], "layer"),
    ("sensors", [[0, 0, 24]], "outside"),
    ("sensors", [[0, 1, 1], [0, 1, 1]], "duplicate"),
    ("sensor_noise_K", 0.0, "sensor_noise_K"),
    ("alpha", 1.0, "alpha"),
    ("score", "mean", "score"),
    ("via_array_sensors", "L1", "via_array_sensors"),
    ("tau_v_K", -1.0, "tau_v_K"),
    ("severities", {"via_array_degraded": 1.0, "convection_fouled": 0.5,
                    "chip_power_drift": 1.5}, "via_array_degraded"),
    ("severities", {"via_array_degraded": 0.5, "convection_fouled": 0.5,
                    "chip_power_drift": 0.9}, "chip_power_drift"),
    ("extra_key", 1, "extra"),
])
def test_bad_config_values_raise(tmp_path, key, value, match):
    d = dict(COMPLETE, **{key: value})
    with pytest.raises(hconfig.HealthConfigError, match=match):
        hconfig.load(_write(tmp_path, d))


# --------------------------------------------------------------------------------- sensors

def test_read_takes_the_listed_cells_in_order():
    theta = np.arange(4 * N * N, dtype=float).reshape(4, N, N)
    cells = [(0, 1, 2), (3, 0, 0), (1, 23, 23)]
    np.testing.assert_array_equal(read(theta, cells), [theta[0, 1, 2], theta[3, 0, 0],
                                                       theta[1, 23, 23]])


def test_measure_adds_seeded_gaussian_noise():
    theta = np.zeros((4, N, N))
    cells = [(0, y, x) for y in range(N) for x in range(N)]
    a = measure(theta, cells, 0.2, np.random.Generator(np.random.PCG64(5)))
    b = measure(theta, cells, 0.2, np.random.Generator(np.random.PCG64(5)))
    np.testing.assert_array_equal(a, b)
    assert abs(a.mean()) < 0.03 and abs(a.std() - 0.2) < 0.02  # 576 draws


@pytest.mark.parametrize("cells, match", [([(0, 0, N)], "outside"), ([(4, 0, 0)], "layer"),
                                          ([(0, 1, 1), (0, 1, 1)], "duplicate"), ([], "empty")])
def test_bad_cells_raise(cells, match):
    with pytest.raises(ValueError, match=match):
        read(np.zeros((4, N, N)), cells)


def test_measure_rejects_bad_sigma():
    with pytest.raises(ValueError, match="sigma"):
        measure(np.zeros((4, N, N)), [(0, 0, 0)], 0.0, np.random.Generator(np.random.PCG64(0)))


# ------------------------------------------------------------------------------- detector

def _healthy(seed: int):
    rec = sample_board(seed, "id")
    A, b = assemble_board(SPEC, rasterise(rec, SPEC, N), rec["dirichlet_edges"])
    return rec, A, b, solve_direct(A, b)


def test_certified_reference_covers_the_true_field():
    _, A, b, theta = _healthy(0)
    rng = np.random.Generator(np.random.PCG64(0))
    x = theta * (1 + 1e-4 * rng.standard_normal(theta.size))  # a near-converged field
    ref = certify_reference(A, b, x)
    assert ref.x.shape == ref.w.shape == (4, N, N)
    assert np.all(np.abs(theta.reshape(4, N, N) - ref.x) <= ref.w)


def test_noise_free_healthy_frame_scores_zero_and_a_drift_fault_scores_positive():
    rec, A, b, theta = _healthy(1)
    ref = certify_reference(A, b, theta)
    c = rec["chips"][0]
    dx_mm = 100.0 / N
    cell = (0, int((c["y0"] + c["h"] / 2) / dx_mm), int((c["x0"] + c["w"] / 2) / dx_mm))
    cells = [cell, (3, 0, 0)]
    healthy = read(theta.reshape(4, N, N), cells)
    assert frame_score(healthy, ref, cells, sigma=0.05) == 0.0
    bad = inject(rec, {"type": "chip_power_drift", "index": 0, "factor": 1.5})
    A2, b2 = assemble_board(SPEC, rasterise(bad, SPEC, N), bad["dirichlet_edges"])
    faulty = read(solve_direct(A2, b2).reshape(4, N, N), cells)
    assert frame_score(faulty, ref, cells, sigma=0.05) > 0.0


def test_false_alarm_rate_is_at_most_alpha_on_healthy_boards():
    """Calibrate on healthy frames of some boards, test healthy frames of others (HM1 shape)."""
    sigma, alpha = 0.05, 0.1
    cells = [(0, 12, 12), (0, 4, 20), (3, 12, 12), (3, 20, 4)]
    rng = np.random.Generator(np.random.PCG64(42))
    boards = [_healthy(s) for s in range(6)]
    refs = [certify_reference(A, b, th) for _, A, b, th in boards]

    def frames(i: int, k: int) -> list[float]:
        th = boards[i][3].reshape(4, N, N)
        return [frame_score(measure(th, cells, sigma, rng), refs[i], cells, sigma)
                for _ in range(k)]

    cal = np.concatenate([frames(i, 200) for i in range(3)])
    test = np.concatenate([frames(i, 400) for i in range(3, 6)])
    alarms = np.mean([conformal_p_value(float(s), cal) <= alpha for s in test])
    # 1,200 test frames: 3 binomial standard deviations above α
    assert alarms <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / test.size)


def test_frame_score_rejects_mismatched_cells():
    rec, A, b, theta = _healthy(0)
    ref = certify_reference(A, b, theta)
    with pytest.raises(ValueError, match="readings"):
        frame_score(np.zeros(3), ref, [(0, 0, 0), (0, 1, 1)], sigma=0.05)


def test_the_repo_config_is_complete_and_marked_provisional():
    cfg = hconfig.load(ROOT / "config" / "health.yaml")
    assert cfg.provisional is True  # placeholders until an owner confirms (docs/decisions.md)
    assert cfg.grid_N == 256
    assert {lay for lay, _, _ in cfg.sensors} <= {0, 3}  # surface-mounted: outer layers only


def test_provisional_flag_is_required(tmp_path):
    d = {k: v for k, v in COMPLETE.items() if k != "provisional"}
    with pytest.raises(hconfig.HealthConfigError, match="provisional"):
        hconfig.load(_write(tmp_path, d))


# ---------------------------------------------------------------- sensors at via arrays

def test_cell_of_point_maps_mm_to_cells():
    from data.raster import cell_of_point
    assert cell_of_point(0.0, 0.0, SPEC, 256) == (0, 0)
    assert cell_of_point(100.0, 100.0, SPEC, 256) == (255, 255)  # the NE corner is in the grid
    assert cell_of_point(50.0, 25.0, SPEC, 256) == (64, 128)     # (iy, ix); boundary -> NE cell
    assert cell_of_point(0.2, 0.5, SPEC, 256) == (1, 0)
    with pytest.raises(ValueError, match="outside"):
        cell_of_point(100.5, 3.0, SPEC, 256)


def test_board_cells_add_one_l4_sensor_under_each_via_array():
    from health.sensors import board_cells
    rec = {"via_arrays": [{"x0": 40, "y0": 40, "w": 10, "h": 8, "density_per_mm2": 0.5},
                          {"x0": 10, "y0": 60, "w": 6, "h": 6, "density_per_mm2": 0.3}]}
    base = [(0, 128, 128), (3, 85, 85)]
    cells = board_cells(rec, base, "L4_centre", SPEC, 256)
    assert cells[:2] == base
    from data.raster import cell_of_point
    assert cells[2:] == [(3, *cell_of_point(45, 44, SPEC, 256)),
                         (3, *cell_of_point(13, 63, SPEC, 256))]
    assert board_cells(rec, base, "none", SPEC, 256) == base


def test_board_cells_skip_duplicates():
    from data.raster import cell_of_point
    from health.sensors import board_cells
    rec = {"via_arrays": [{"x0": 40, "y0": 40, "w": 10, "h": 8, "density_per_mm2": 0.5}] * 2}
    c = (3, *cell_of_point(45, 44, SPEC, 256))
    assert board_cells(rec, [c], "L4_centre", SPEC, 256) == [c]


def test_board_cells_rejects_an_unknown_mode():
    from health.sensors import board_cells
    with pytest.raises(ValueError, match="via_array_sensors"):
        board_cells({"via_arrays": []}, [(0, 0, 0)], "L1", SPEC, 256)


def test_repo_config_puts_sensors_under_via_arrays():
    cfg = hconfig.load(ROOT / "config" / "health.yaml")
    assert cfg.via_array_sensors == "L4_centre"
