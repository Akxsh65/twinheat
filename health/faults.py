"""Fault injection: degradations as parameter changes (docs/health_monitoring_plan.md §3.1).

Only the faults that the v1.0 board record can already express are here. No contract change is
needed, and the faulty record validates against contracts/schemas/board_record.json:

  via_array_degraded  F1  via_arrays[index].density_per_mm2 × remaining, 0 ≤ remaining < 1
  fan_off             F3  convection.forced_zone → null (the zone must cool more than the base)
  convection_fouled   F3  h_top, h_bot and forced_zone.h_top × factor, 0 < factor < 1
  heat_sink_lost      F4  `edge` removed from dirichlet_edges
  chip_power_drift    F5  chips[index].P × factor, factor > 1

F2 (delamination), F6 (copper damage) and F7 (sensor fault) need new record fields or the sensor
model, and wait for the contracts v1.1 decision. Severities have no defaults on purpose: their
ranges are an open decision (plan §3.1, config/health.yaml).

MONOTONE_UP lists the faults that meet the hypotheses of Lemma M (tests/test_health_faults.py):
A − A' is diagonal and ≥ 0, and b' ≥ b. The field then rises in every cell. That is a draft proof,
UNSURE until the checker signs it off (CLAUDE.md §0 rule 9). A power drift can push a board
outside the sampler's power envelope (CLAUDE.md §7.4); that is intended, because a faulty board is
not a training board.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from solvers.fvm import EDGES

__all__ = ["FAULT_TYPES", "MONOTONE_UP", "inject"]

_KEYS: dict[str, frozenset[str]] = {
    "via_array_degraded": frozenset({"index", "remaining"}),
    "fan_off": frozenset(),
    "convection_fouled": frozenset({"factor"}),
    "heat_sink_lost": frozenset({"edge"}),
    "chip_power_drift": frozenset({"index", "factor"}),
}
FAULT_TYPES: tuple[str, ...] = tuple(_KEYS)
MONOTONE_UP: frozenset[str] = frozenset(
    {"fan_off", "convection_fouled", "heat_sink_lost", "chip_power_drift"})


def _number(fault: dict[str, Any], key: str) -> float:
    v = fault[key]
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise ValueError(f"fault {fault}: {key} must be a finite number, got {v!r}")
    return float(v)


def _index(fault: dict[str, Any], n: int, what: str) -> int:
    i = fault["index"]
    if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n:
        raise ValueError(f"fault {fault}: index must be an int in [0, {n}) ({n} {what}), "
                         f"got {i!r}")
    return i


def _tag(fault: dict[str, Any]) -> str:
    rest = ",".join(f"{k}={fault[k]}" for k in sorted(fault) if k != "type")
    return f"{fault['type']}({rest})"


def inject(record: dict[str, Any], fault: dict[str, Any]) -> dict[str, Any]:
    """A new board record: `record` with `fault` applied. The input is not modified.

    fault: {"type": one of FAULT_TYPES, plus that type's keys (module docstring)}. The new id is
    "<id>~<type>(<key>=<value>,...)". Raises ValueError naming the fault for an unknown type, a
    missing or unexpected key, an out-of-range severity, or a fault the board cannot have.
    """
    if not isinstance(fault, dict) or fault.get("type") not in _KEYS:
        raise ValueError(f"unknown fault type in {fault!r}; expected one of {FAULT_TYPES}")
    t = fault["type"]
    keys = set(fault) - {"type"}
    if keys - _KEYS[t]:
        raise ValueError(f"fault {fault}: unexpected keys {sorted(keys - _KEYS[t])}")
    if _KEYS[t] - keys:
        raise ValueError(f"fault {fault}: missing keys {sorted(_KEYS[t] - keys)}")

    out = copy.deepcopy(record)
    conv = out["convection"]
    if t == "via_array_degraded":
        i = _index(fault, len(out["via_arrays"]), "via arrays")
        r = _number(fault, "remaining")
        if not 0 <= r < 1:
            raise ValueError(f"fault {fault}: remaining must lie in [0, 1), got {r}")
        out["via_arrays"][i]["density_per_mm2"] *= r
    elif t == "fan_off":
        fz = conv["forced_zone"]
        if fz is None:
            raise ValueError(f"fault {fault}: board {record['id']} has no forced_zone")
        if not fz["h_top"] > conv["h_top"]:
            raise ValueError(f"fault {fault}: forced_zone h_top {fz['h_top']} <= base h_top "
                             f"{conv['h_top']} on {record['id']}; switching it off is not a "
                             "cooling loss")
        conv["forced_zone"] = None
    elif t == "convection_fouled":
        f = _number(fault, "factor")
        if not 0 < f < 1:
            raise ValueError(f"fault {fault}: factor must lie in (0, 1), got {f}")
        conv["h_top"] *= f
        conv["h_bot"] *= f
        if conv["forced_zone"] is not None:
            conv["forced_zone"]["h_top"] *= f
    elif t == "heat_sink_lost":
        e = fault["edge"]
        if e not in EDGES:
            raise ValueError(f"fault {fault}: edge must be one of {EDGES}, got {e!r}")
        if e not in out["dirichlet_edges"]:
            raise ValueError(f"fault {fault}: edge {e} is not heat-sunk on {record['id']} "
                             f"(edges {record['dirichlet_edges']})")
        out["dirichlet_edges"] = [x for x in out["dirichlet_edges"] if x != e]
    else:  # chip_power_drift
        i = _index(fault, len(out["chips"]), "chips")
        f = _number(fault, "factor")
        if not f > 1:
            raise ValueError(f"fault {fault}: factor must be > 1 (a power increase), got {f}")
        out["chips"][i]["P"] *= f
    out["id"] = f"{record['id']}~{_tag(fault)}"
    return out
