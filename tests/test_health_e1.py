"""Health E1 script (smoke) and the replay exporter (docs/health_monitoring_plan.md §0a, 8–9)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from contracts.f16 import decode
from contracts.validate import validate
from experiments import health_e1
from health.detect import conformal_p_value, conformal_p_values

N = 16
# Test-only values: they exercise the code and are never reported (CLAUDE.md §0 rule 11).
CFG = {
    "health_config_version": "0", "provisional": True, "grid_N": N,
    "sensors": [[0, y, x] for y in (2, 8, 13) for x in (2, 8, 13)] + [[3, 4, 4], [3, 11, 11]],
    "sensor_noise_K": 0.05, "alpha": 0.1, "score": "max_whitened",
    "via_array_sensors": "L4_centre", "tau_v_K": 0.1,
    "severities": {"via_array_degraded": 0.1, "convection_fouled": 0.6, "chip_power_drift": 1.5},
}


def test_vectorised_p_values_match_the_scalar_formula():
    rng = np.random.Generator(np.random.PCG64(3))
    cal = np.round(rng.random(40), 2)  # with ties
    s = np.round(rng.random(200) * 1.2, 2)
    np.testing.assert_array_equal(conformal_p_values(s, cal),
                                  [conformal_p_value(float(v), cal) for v in s])


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("health_e1")
    cfg = d / "health.yaml"
    cfg.write_text(yaml.safe_dump(CFG), encoding="utf-8")
    health_e1.main(["--config", str(cfg), "--source", "sampler", "--boards", "0:8",
                    "--emulate-rel-error", "0.02", "--n-cal", "4", "--frames", "12",
                    "--seed", "0", "--out", str(d / "out"), "--replay-out",
                    str(d / "replay.json"), "--replay-fault", "chip_power_drift",
                    "--replay-frames", "20"])
    return d


def test_e1_writes_every_output_and_marks_the_run_not_reportable(run_dir):
    out = run_dir / "out"
    for f in ("health_boards.csv", "health_summary.json", "health_tables.md", "health_e1.png",
              "run_info.json"):
        assert (out / f).exists(), f
    s = json.loads((out / "health_summary.json").read_text(encoding="utf-8"))
    assert s["run"]["reportable"] is False
    assert s["n_cal_boards"] == 4 and s["n_test_boards"] == 4
    assert set(s["HM1"]) == {"cert", "raw"}
    assert "chip_power_drift" in s["HM3_and_isolation"]
    assert s["max_certified_band_K"] <= CFG["tau_v_K"]
    assert "NOT REPORTABLE" in (out / "health_tables.md").read_text(encoding="utf-8")


def test_e1_refuses_an_incomplete_config(tmp_path):
    cfg = tmp_path / "health.yaml"
    cfg.write_text(yaml.safe_dump({**CFG, "alpha": None}), encoding="utf-8")
    from health.config import HealthConfigError
    with pytest.raises(HealthConfigError, match="alpha"):
        health_e1.main(["--config", str(cfg), "--source", "sampler", "--boards", "0:4",
                        "--emulate-rel-error", "0.02", "--n-cal", "2", "--frames", "2",
                        "--seed", "0", "--out", str(tmp_path / "o")])


def test_e1_sampler_mode_needs_an_explicit_emulated_error(tmp_path):
    cfg = tmp_path / "health.yaml"
    cfg.write_text(yaml.safe_dump(CFG), encoding="utf-8")
    with pytest.raises(health_e1.HealthE1Error, match="emulate"):
        health_e1.main(["--config", str(cfg), "--source", "sampler", "--boards", "0:4",
                        "--n-cal", "2", "--frames", "2", "--seed", "0",
                        "--out", str(tmp_path / "o")])


def test_replay_file_is_consistent_and_its_messages_are_contract_valid(run_dir):
    r = json.loads((run_dir / "replay.json").read_text(encoding="utf-8"))
    assert r["schema"] == "twinheat-health-replay/0"
    assert len(r["frames"]) == 20 and r["onset"] == 10
    assert r["true_fault"].startswith("chip_power_drift(")
    assert r["true_fault"] in r["candidates"]
    assert "healthy" in r["messages"]
    for key, msg in r["messages"].items():
        validate(msg, "verified")
        theta = decode(msg["theta"], msg["shape"])
        assert theta.shape == (4, N, N) and np.isfinite(theta).all()
        assert msg["id"] in r["records"], key
    for f in r["frames"]:
        assert len(f["y"]) == len(r["sensors"])
        assert f["alarm"] == (f["p"] <= r["alpha"])
        assert bool(f["ranking"]) == f["alarm"]
        for c in f["ranking"]:
            assert c["key"] in r["candidates"]
        if f["ranking"]:
            assert f["ranking"][0]["key"] in r["messages"]
    if r["score_threshold"] is not None:
        for f in r["frames"]:
            assert f["alarm"] == (f["score"] > r["score_threshold"])


def test_board_bootstrap_upper_bound():
    one_bad = [np.zeros(10, bool)] * 9 + [np.ones(10, bool)]
    u = health_e1.board_bootstrap_upper(one_bad, seed=0)
    assert 0.1 < u <= 0.4  # one board in ten alarms always: the pooled rate is 0.1, clustered
    assert health_e1.board_bootstrap_upper([np.zeros(10, bool)] * 5, seed=0) == 0.0


def test_reported_mode_refuses_a_provisional_config(tmp_path, monkeypatch):
    cfg = tmp_path / "health.yaml"
    cfg.write_text(yaml.safe_dump(CFG), encoding="utf-8")
    monkeypatch.setattr(health_e1, "_boards", lambda args, c: ([], "dataset", True))
    with pytest.raises(health_e1.HealthE1Error, match="provisional"):
        health_e1.main(["--config", str(cfg), "--source", "dataset", "--data", "d",
                        "--mu-dir", "m", "--n-cal", "1", "--frames", "1", "--seed", "0",
                        "--out", str(tmp_path / "o")])
