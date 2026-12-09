"""Health E1: detection and isolation on simulated in-service boards (plan §0a, HM1–HM3).

    # development (not reportable): sampler boards, emulated surrogate error on μ
    python -m experiments.health_e1 --config config/health.yaml --source sampler --boards 0:60 \
        --n-cal 30 --frames 50 --seed 0 --emulate-rel-error E --workers 8 --out DIR \
        [--replay-out viewer/public/demo/health_replay.json --replay-fault TYPE]
    # reported: test-split boards, the FNO-ensemble μ written by `e13_certificate predict`
    python -m experiments.health_e1 --config config/health.yaml --source dataset --data DATA \
        --mu-dir MU_DIR --n-cal 300 --frames 50 --seed 0 --workers 32 --out DIR

Every value in config/health.yaml must be decided first (the loader refuses nulls). Per board,
rebuilt from its record at the config's grid_N:
  θ₀      healthy field, PyAMG-GMRES to a true relative residual 1e-10 (CLAUDE.md §6.4)
  ref     Lemma 2(c) certificate on θ₀ (health.detect.certify_reference); max w must be ≤ τ_v
  sensors the config's fixed layout plus, with via_array_sensors: L4_centre, one L4 sensor
          under each via array (health.sensors.board_cells), so the count varies by board
  frames  readings = noise-free sensor values + N(0, σ²) (health.sensors), seeded per board
The first --n-cal boards are calibration boards (healthy frames only); the rest are test boards.
Boards are i.i.d. draws, so the two sets are exchangeable (the conformal assumption).
On each test board: healthy frames, and frames of every candidate fault of that board
(health.isolate.candidate_faults at the config's severities).

Two detectors, each calibrated on the calibration boards' healthy frames at level α:
  certified  score max_j ρ_j / σ against the certified reference (health.detect.frame_score)
  raw        score max_j |y_j − μ_j| / σ against the surrogate prediction μ, no certificate
Reported:
  HM1  false-alarm rate on healthy test frames, both detectors. Frames of one board share that
       board (and its μ), so they are not independent: the 95 % upper bound is a board-level
       bootstrap (resample test boards, 2,000 draws, seeded), not a binomial interval
  HM2  per-board false-alarm rate (median, 90th percentile, max): the conformal guarantee is
       marginal, and an uncertified detector can concentrate its false alarms on the boards where
       the surrogate is worst
  HM3  detection rate per fault type, both detectors
  isolation  top-1 accuracy per fault type among alarmed frames (certified detector), with the
       Lemma M exclusion; and the rate at which Lemma M wrongly excludes a true monotone fault
       (should be ≤ α under the Gaussian noise model)
No pass/fail verdicts: the plan's thresholds are open decisions (§7).
Outputs in --out: health_boards.csv, health_summary.json, health_tables.md, health_e1.png
(footer: commit, data source, config hash, hardware, date), run_info.json.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
ORACLE_TOL = 1e-10  # the data-generation tolerance, CLAUDE.md §6.4
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


class HealthE1Error(RuntimeError):
    """A run cannot be done as asked. The message names the input."""


# ------------------------------------------------------------------------------- per board

def _solver(spec, n: int):
    from data.raster import rasterise
    from solvers.amg_baseline import amg_solve
    from solvers.fvm import assemble_board

    def solve(rec: dict[str, Any]) -> np.ndarray:
        A, b = assemble_board(spec, rasterise(rec, spec, n), rec["dirichlet_edges"])
        return amg_solve(A, b, ORACLE_TOL, strength_theta=0.1).theta.reshape(4, n, n)
    return solve


def board_job(args: tuple) -> dict[str, Any]:
    """One board: scores of its frames (see the module docstring). Runs in a worker process."""
    (i, role, rec, mu, cfg_d, frames, seed, emulate, cert_opts) = args
    from data.raster import rasterise
    from health.config import HealthConfig
    from health.detect import certify_reference, frame_score
    from health.export import candidate_key
    from health.faults import MONOTONE_UP
    from health.isolate import (
        HEALTHY,
        candidate_readings,
        isolate,
        lower_side_threshold,
        monotone_excluded,
    )
    from health.sensors import board_cells, read
    from solvers.fvm import assemble_board
    from twinheat import spec as specmod

    cfg = HealthConfig.model_validate(cfg_d)
    spec = specmod.load(ROOT / "config" / "spec_v2.yaml")
    n, sigma = cfg.grid_N, cfg.sensor_noise_K
    cells = board_cells(rec, cfg.sensors, cfg.via_array_sensors, spec, n)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, i])))
    solve = _solver(spec, n)
    A, b = assemble_board(spec, rasterise(rec, spec, n), rec["dirichlet_edges"])
    theta0 = solve(rec)
    ref = certify_reference(A, b, theta0, **cert_opts)
    if ref.w.max() > cfg.tau_v_K:
        raise HealthE1Error(f"board {i} ({rec['id']}): certified band {ref.w.max():.3g} K > "
                            f"tau_v {cfg.tau_v_K} K")
    if mu is None:  # development only: emulated surrogate error (never reported)
        mu = theta0 * (1 + emulate * rng.standard_normal(theta0.shape))
    mu_s = read(np.asarray(mu, dtype=np.float64), cells)

    def scores(truth: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Yn = truth[None, :] + sigma * rng.standard_normal((k, truth.size))
        cert = np.array([frame_score(y, ref, cells, sigma) for y in Yn])
        raw = np.abs(Yn - mu_s[None, :]).max(axis=1) / sigma
        return Yn, cert, raw

    out: dict[str, Any] = {"i": i, "role": role, "id": rec["id"], "w_max": float(ref.w.max()),
                           "n_sensors": len(cells),
                           "mu_err_sensors": float(np.abs(mu_s - read(theta0, cells)).max())}
    if role == "cal":
        _, out["cert"], out["raw"] = scores(read(theta0, cells), frames)
        return out
    names, Y = candidate_readings(rec, cfg.severities.model_dump(), cells, solve)
    t = lower_side_threshold(len(cells), cfg.alpha)
    _, out["cert"], out["raw"] = scores(Y[0], frames)
    out["faults"] = []
    for k in range(1, len(names)):
        Yn, cert, raw = scores(Y[k], frames)
        excl, top1 = [], []
        for y in Yn:
            ex = monotone_excluded(y, ref, cells, sigma=sigma, threshold=t)
            excl.append(ex)
            top1.append(candidate_key(isolate(y, names, Y, sigma, exclude_monotone=ex)[0][0]))
        key = candidate_key(names[k])
        out["faults"].append({
            "key": key, "type": names[k]["type"], "monotone": names[k]["type"] in MONOTONE_UP,
            "cert": cert, "raw": raw, "excluded": np.array(excl),
            "top1_correct": np.array([k1 == key for k1 in top1]),
            "top1_healthy": np.array([k1 == HEALTHY for k1 in top1])})
    return out


# ------------------------------------------------------------------------------- provenance

def _git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def commit_id(reportable: bool) -> str:
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    if reportable and dirty:
        raise HealthE1Error("the tree has uncommitted changes: commit before a reported run "
                            "(CLAUDE.md §0 rule 11)")
    return _git("rev-parse", "--short=7", "HEAD") + ("+dirty" if dirty else "")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hardware() -> str:
    return f"{platform.node()} {platform.processor() or 'cpu'}"


# --------------------------------------------------------------------------------- summary

def _rate(alarms: np.ndarray) -> dict[str, Any]:
    n, k = int(alarms.size), int(alarms.sum())
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return {"n": n, "alarms": k, "rate": k / n if n else math.nan, "upper95": hi}


BOOT_DRAWS = 2000  # board-level bootstrap draws for HM1 (precision of the interval only)


def board_bootstrap_upper(per_board_alarms: list[np.ndarray], seed: int) -> float:
    """95th percentile of the pooled alarm rate over boards resampled with replacement."""
    k = np.array([a.sum() for a in per_board_alarms], dtype=float)
    n = np.array([a.size for a in per_board_alarms], dtype=float)
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, k.size, size=(BOOT_DRAWS, k.size))
    return float(np.quantile(k[idx].sum(1) / n[idx].sum(1), 0.95))


def summarise(results: list[dict[str, Any]], alpha: float, seed: int = 0
              ) -> tuple[dict, list[dict]]:
    from health.detect import conformal_p_values

    cal = [r for r in results if r["role"] == "cal"]
    test = [r for r in results if r["role"] == "test"]
    if not cal or not test:
        raise HealthE1Error(f"need calibration and test boards, got {len(cal)} and {len(test)}")
    cal_c = np.concatenate([r["cert"] for r in cal])
    cal_r = np.concatenate([r["raw"] for r in cal])

    def alarm(s: np.ndarray, which: str) -> np.ndarray:
        return conformal_p_values(s, cal_c if which == "cert" else cal_r) <= alpha

    rows: list[dict[str, Any]] = []
    per_board = {"cert": [], "raw": []}
    by_type: dict[str, dict[str, list]] = {}
    for r in test:
        for d in ("cert", "raw"):
            per_board[d].append(float(alarm(r[d], d).mean()))
        rows.append({"board": r["i"], "id": r["id"], "fault": "healthy", "frames": r["cert"].size,
                     "alarm_cert": int(alarm(r["cert"], "cert").sum()),
                     "alarm_raw": int(alarm(r["raw"], "raw").sum()), "top1_correct": "",
                     "excluded": "", "w_max": r["w_max"], "mu_err_sensors": r["mu_err_sensors"]})
        for f in r["faults"]:
            ac, ar = alarm(f["cert"], "cert"), alarm(f["raw"], "raw")
            bt = by_type.setdefault(f["type"], {"ac": [], "ar": [], "top1": [], "excl": [],
                                                "mono": []})
            bt["ac"].append(ac)
            bt["ar"].append(ar)
            bt["top1"].append(f["top1_correct"][ac])
            bt["excl"].append(f["excluded"])
            bt["mono"].append(f["monotone"])
            rows.append({"board": r["i"], "id": r["id"], "fault": f["key"],
                         "frames": f["cert"].size, "alarm_cert": int(ac.sum()),
                         "alarm_raw": int(ar.sum()),
                         "top1_correct": int(f["top1_correct"][ac].sum()),
                         "excluded": int(f["excluded"].sum()), "w_max": r["w_max"],
                         "mu_err_sensors": r["mu_err_sensors"]})

    def q(v: list[float]) -> dict[str, float]:
        a = np.asarray(v)
        return {"median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)),
                "max": float(a.max())}

    per_board_alarms = {d: [alarm(r[d], d) for r in test] for d in ("cert", "raw")}
    healthy = {d: np.concatenate(per_board_alarms[d]) for d in ("cert", "raw")}
    faults = {}
    for t, bt in sorted(by_type.items()):
        top1 = np.concatenate(bt["top1"])
        mono_excl = [e for e, m in zip(bt["excl"], bt["mono"], strict=True) if m]
        faults[t] = {
            "detect_cert": _rate(np.concatenate(bt["ac"])),
            "detect_raw": _rate(np.concatenate(bt["ar"])),
            "top1_among_alarms": (float(top1.mean()) if top1.size else None),
            "n_alarmed": int(top1.size),
            "lemma_m_false_exclusion": (_rate(np.concatenate(mono_excl)) if mono_excl else None),
        }
    summary = {
        "alpha": alpha, "n_cal_boards": len(cal), "n_test_boards": len(test),
        "n_cal_frames": int(cal_c.size),
        "HM1": {d: {**_rate(healthy[d]),
                    "upper95_board_bootstrap": board_bootstrap_upper(per_board_alarms[d], seed)}
                for d in ("cert", "raw")},
        "HM2_per_board_false_alarm": {d: q(per_board[d]) for d in ("cert", "raw")},
        "HM3_and_isolation": faults,
        "max_certified_band_K": max(r["w_max"] for r in results),
    }
    return summary, rows


def write_outputs(out: Path, summary: dict, rows: list[dict], info: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "health_boards.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "health_summary.json").write_text(json.dumps({**summary, "run": info}, indent=2) + "\n",
                                             encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    footer = (f"commit {info['commit']} · {info['source']} · config {info['config_sha256'][:12]} · "
              f"seed {info['seed']} · z {info['certificate']['z_accel'] or 'none'} "
              f"x{info['certificate']['z_iters']} · w0 {info['certificate']['w_accel'] or 'none'} "
              f"x{info['certificate']['w_iters']} · {info['hardware']} · {info['date'][:10]}"
              + ("" if info["reportable"] else " · DEVELOPMENT RUN, NOT REPORTABLE")
              + (" · PROVISIONAL CONFIG" if info["config_provisional"] else ""))
    h1 = summary["HM1"]
    L = ["# Health E1: detection and isolation", "",
         "Generated by experiments/health_e1.py; do not edit. " + footer, "",
         f"α = {summary['alpha']}; {summary['n_cal_boards']} calibration boards "
         f"({summary['n_cal_frames']} frames), {summary['n_test_boards']} test boards.", "",
         "| detector | healthy-frame false-alarm rate (HM1) | 95 % upper (board bootstrap) | "
         "per-board median / "
         "p90 / max (HM2) |", "|---|---|---|---|"]
    for d in ("cert", "raw"):
        pb = summary["HM2_per_board_false_alarm"][d]
        L.append(f"| {d} | {h1[d]['rate']:.3g} ({h1[d]['alarms']}/{h1[d]['n']}) | "
                 f"{h1[d]['upper95_board_bootstrap']:.3g} | {pb['median']:.3g} / {pb['p90']:.3g} / "
                 f"{pb['max']:.3g} |")
    L += ["", "| fault type | detection, certified | detection, raw | top-1 among alarms | "
          "Lemma M false exclusion |", "|---|---|---|---|---|"]
    for t, f in summary["HM3_and_isolation"].items():
        lm = f["lemma_m_false_exclusion"]
        top = "-" if f["top1_among_alarms"] is None else f"{f['top1_among_alarms']:.3g}"
        lm_s = "-" if lm is None else f"{lm['rate']:.3g}"
        L.append(f"| {t} | {f['detect_cert']['rate']:.3g} | {f['detect_raw']['rate']:.3g} | "
                 f"{top} (n = {f['n_alarmed']}) | {lm_s} |")
    (out / "health_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    types = list(summary["HM3_and_isolation"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    x = np.arange(len(types))
    for off, d in ((-0.2, "cert"), (0.2, "raw")):
        a1.bar(x + off, [summary["HM3_and_isolation"][t][f"detect_{d}"]["rate"] for t in types],
               0.4, label={"cert": "certified", "raw": "raw (uncertified)"}[d])
    a1.set_xticks(x, [t.replace("_", "\n") for t in types], fontsize=7)
    a1.set_ylabel("detection rate")
    a1.set_ylim(0, 1)
    a1.legend(fontsize=7)
    a1.set_title("HM3: detection per fault type", fontsize=9)
    pb = [[float(r["alarm_" + d]) / r["frames"] for r in rows if r["fault"] == "healthy"]
          for d in ("cert", "raw")]
    a2.hist(pb, bins=20, label=["certified", "raw"])
    a2.axvline(summary["alpha"], color="k", ls="--", lw=1, label="α")
    a2.set_xlabel("false-alarm rate per test board")
    a2.set_ylabel("boards")
    a2.legend(fontsize=7)
    a2.set_title("HM2: per-board false alarms", fontsize=9)
    fig.text(0.01, 0.01, footer, fontsize=6)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "health_e1.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------- run

def _boards(args, cfg) -> tuple[list[tuple[dict, Any]], str, bool]:
    """[(record, μ or None)], a source label, reportable?"""
    if args.source == "sampler":
        from data.sampler import sample_board
        if args.emulate_rel_error is None:
            raise HealthE1Error("--source sampler needs --emulate-rel-error (no default: it is "
                                "a development stand-in for the surrogate)")
        lo, hi = (int(v) for v in args.boards.split(":"))
        return ([(sample_board(s, "id"), None) for s in range(lo, hi)],
                f"sampler id seeds {lo}:{hi}, emulated μ error {args.emulate_rel_error}", False)
    from models.dataset import TwinHeatDataset
    from models.normalise import dataset_hash
    meta = json.loads((args.mu_dir / "mu_meta.json").read_text(encoding="utf-8"))
    dh = dataset_hash(Path(args.data) / "test")
    if meta["split"] != "test" or meta["dataset_hash"] != dh:
        raise HealthE1Error(f"{args.mu_dir}: μ is for {meta['split']} / "
                            f"{meta['dataset_hash'][:12]}, not test / {dh[:12]}")
    if _sha(args.mu_dir / "mu.npy") != meta["mu_sha256"]:
        raise HealthE1Error(f"{args.mu_dir}/mu.npy does not match its mu_meta.json hash")
    if meta["N"] != cfg.grid_N:
        raise HealthE1Error(f"μ is at N = {meta['N']} but config grid_N is {cfg.grid_N}")
    ds = TwinHeatDataset(args.data, "test", N=meta["N"], allow_eval=True)
    mu = np.load(args.mu_dir / "mu.npy", mmap_mode="r")
    n = meta["n"] if args.limit is None else min(args.limit, meta["n"])
    return ([(ds.record(i), np.asarray(mu[i])) for i in range(n)],
            f"test split {dh[:12]}, FNO μ {meta['mu_sha256'][:12]}", True)


def _map(jobs: list[tuple], workers: int) -> list[dict[str, Any]]:
    if workers == 1:
        return [board_job(j) for j in jobs]
    old = {v: os.environ.get(v) for v in THREAD_VARS}
    os.environ.update(dict.fromkeys(THREAD_VARS, "1"))
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            return list(ex.map(board_job, jobs, chunksize=1))
    finally:
        for v, val in old.items():
            if val is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = val


def _cert_opts(args: argparse.Namespace) -> dict[str, Any]:
    return {"z_accel": args.kappa_accel, "z_iters": args.kappa_iters,
            "w_accel": args.pointwise_accel, "w_iters": args.pointwise_iters}


def run(args: argparse.Namespace) -> dict[str, Any]:
    from health import config as hconfig
    cfg = hconfig.load(args.config)
    boards, source, reportable = _boards(args, cfg)
    if reportable and cfg.provisional:
        raise HealthE1Error(f"{args.config} is marked provisional: its values are placeholders, "
                            "not owner decisions; a reported run needs provisional: false "
                            "(docs/decisions.md)")
    if not 0 < args.n_cal < len(boards):
        raise HealthE1Error(f"--n-cal must leave test boards: {args.n_cal} of {len(boards)}")
    commit = commit_id(reportable)
    cfg_d = cfg.model_dump()
    jobs = [(i, "cal" if i < args.n_cal else "test", rec, mu, cfg_d, args.frames, args.seed,
             args.emulate_rel_error, _cert_opts(args)) for i, (rec, mu) in enumerate(boards)]
    results = _map(jobs, args.workers)
    summary, rows = summarise(results, cfg.alpha, args.seed)
    info = {"commit": commit, "source": source, "reportable": reportable,
            "config": str(args.config), "config_sha256": _sha(args.config),
            "config_provisional": cfg.provisional, "seed": args.seed,
            "frames_per_board": args.frames, "oracle_tol": ORACLE_TOL,
            "certificate": _cert_opts(args),
            "hardware": _hardware(), "date": dt.datetime.now().isoformat()}
    write_outputs(args.out, summary, rows, info)
    if args.replay_out is not None:
        _replay(args, cfg, boards, results, info)
    return summary


def _replay(args, cfg, boards, results, info) -> None:
    """Replay file for the first test board that has a candidate of --replay-fault."""
    from data.raster import rasterise
    from health.detect import certify_reference
    from health.export import replay, write_replay
    from health.isolate import candidate_readings, lower_side_threshold
    from health.sensors import board_cells
    from solvers.fvm import assemble_board
    from twinheat import spec as specmod

    spec = specmod.load(ROOT / "config" / "spec_v2.yaml")
    solve = _solver(spec, cfg.grid_N)
    cal = np.concatenate([r["cert"] for r in results if r["role"] == "cal"])
    for i in range(args.n_cal, len(boards)):
        rec = boards[i][0]
        cells = board_cells(rec, cfg.sensors, cfg.via_array_sensors, spec, cfg.grid_N)
        names, Y = candidate_readings(rec, cfg.severities.model_dump(), cells, solve)
        ks = [k for k in range(1, len(names)) if names[k]["type"] == args.replay_fault]
        if not ks:
            continue
        A, b = assemble_board(spec, rasterise(rec, spec, cfg.grid_N), rec["dirichlet_edges"])
        ref = certify_reference(A, b, solve(rec), **_cert_opts(args))
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([args.seed, i, 1])))
        data = replay(rec, ref, cells, sigma=cfg.sensor_noise_K, alpha=cfg.alpha,
                      cal_scores=cal, names=names, Y=Y, fault_index=ks[0],
                      n_frames=args.replay_frames, onset=args.replay_frames // 2, rng=rng,
                      threshold=lower_side_threshold(len(cells), cfg.alpha), solve=solve,
                      provenance={**info, "board_index": i})
        write_replay(args.replay_out, data)
        return
    raise HealthE1Error(f"no test board has a {args.replay_fault!r} candidate")


def main(argv: list[str] | None = None) -> None:
    from health.faults import FAULT_TYPES
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--source", choices=("sampler", "dataset"), required=True)
    ap.add_argument("--boards", default=None, help="sampler seeds lo:hi (--source sampler)")
    ap.add_argument("--emulate-rel-error", type=float, default=None)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--mu-dir", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-cal", type=int, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    # how the certificate is built; defaults are §8.4's, E13 uses cg / 60 for both on 4 layers
    ap.add_argument("--kappa-accel", choices=("cg",), default=None)
    ap.add_argument("--kappa-iters", type=int, default=3)
    ap.add_argument("--pointwise-accel", choices=("cg",), default=None)
    ap.add_argument("--pointwise-iters", type=int, default=4)
    ap.add_argument("--replay-out", type=Path, default=None)
    ap.add_argument("--replay-fault", choices=FAULT_TYPES, default="chip_power_drift")
    ap.add_argument("--replay-frames", type=int, default=60)
    args = ap.parse_args(argv)
    if args.source == "sampler" and args.boards is None:
        ap.error("--source sampler needs --boards lo:hi")
    if args.source == "dataset" and (args.data is None or args.mu_dir is None):
        ap.error("--source dataset needs --data and --mu-dir")
    s = run(args)
    print(json.dumps({k: s[k] for k in ("HM1", "HM2_per_board_false_alarm")}, indent=2))


if __name__ == "__main__":
    main()
