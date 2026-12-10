"""Validated loader for config/health.yaml (docs/health_monitoring_plan.md §0a).

A null value is an open decision. load(path) raises HealthConfigError listing every one of them;
load(path, require_complete=False) returns the partial config so that tools can report what is
still missing (open_decisions). Values are validated whenever present.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

__all__ = ["HealthConfig", "HealthConfigError", "Severities", "load", "open_decisions"]

SCORES = ("max_whitened",)
N_LAYERS = 4


class HealthConfigError(ValueError):
    """config/health.yaml is invalid or incomplete. The message names the field."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Severities(_Model):
    via_array_degraded: float | None = None
    convection_fouled: float | None = None
    chip_power_drift: float | None = None

    @model_validator(mode="after")
    def _ranges(self) -> Severities:
        checks = (("via_array_degraded", lambda v: 0 <= v < 1, "[0, 1)"),
                  ("convection_fouled", lambda v: 0 < v < 1, "(0, 1)"),
                  ("chip_power_drift", lambda v: v > 1, "> 1"))
        for name, ok, rng in checks:
            v = getattr(self, name)
            if v is not None and not (math.isfinite(v) and ok(v)):
                raise ValueError(f"severities.{name} must be {rng}, got {v}")
        return self


class HealthConfig(_Model):
    health_config_version: str
    # true while the values are placeholders not yet confirmed by their owner: development runs
    # may use them, a reported run refuses them (experiments/health_e1.py)
    provisional: bool
    grid_N: int | None = None
    sensors: list[tuple[int, int, int]] | None = None
    sensor_noise_K: float | None = None
    alpha: float | None = None
    score: Literal["max_whitened"] | None = None
    via_array_sensors: Literal["none", "L4_centre"] | None = None
    tau_v_K: float | None = None
    severities: Severities = Severities()

    @field_validator("grid_N")
    @classmethod
    def _n(cls, v: int | None) -> int | None:
        if v is not None and v < 2:
            raise ValueError(f"grid_N must be >= 2, got {v}")
        return v

    @field_validator("sensor_noise_K", "tau_v_K")
    @classmethod
    def _positive(cls, v: float | None, info) -> float | None:
        if v is not None and not (math.isfinite(v) and v > 0):
            raise ValueError(f"{info.field_name} must be a positive number of kelvin, got {v}")
        return v

    @field_validator("alpha")
    @classmethod
    def _alpha(cls, v: float | None) -> float | None:
        if v is not None and not (math.isfinite(v) and 0 < v < 1):
            raise ValueError(f"alpha must lie in (0, 1), got {v}")
        return v

    @model_validator(mode="after")
    def _sensors(self) -> HealthConfig:
        if self.sensors is None:
            return self
        if not self.sensors:
            raise ValueError("sensors must list at least one [layer, y, x] cell")
        if len(set(self.sensors)) != len(self.sensors):
            raise ValueError(f"sensors has duplicate cells: {self.sensors}")
        for lay, y, x in self.sensors:
            if not 0 <= lay < N_LAYERS:
                raise ValueError(f"sensor [{lay}, {y}, {x}]: layer must be in 0..3")
            if self.grid_N is None:
                raise ValueError("sensors are given but grid_N is null: cells need their grid")
            if not (0 <= y < self.grid_N and 0 <= x < self.grid_N):
                raise ValueError(f"sensor [{lay}, {y}, {x}] is outside the {self.grid_N}² grid")
        return self


def open_decisions(cfg: HealthConfig) -> list[str]:
    """Field paths still null in `cfg`, in file order."""
    out = [k for k in ("grid_N", "sensors", "via_array_sensors", "sensor_noise_K", "alpha",
                      "score", "tau_v_K")
           if getattr(cfg, k) is None]
    out += [f"severities.{k}" for k in Severities.model_fields
            if getattr(cfg.severities, k) is None]
    return out


def load(path: str | Path, *, require_complete: bool = True) -> HealthConfig:
    """HealthConfig from `path`; HealthConfigError on invalid values or, when require_complete,
    on any open decision (null)."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg = HealthConfig.model_validate(raw)
    except ValidationError as exc:
        msgs = "; ".join(f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}"
                         for e in exc.errors())
        raise HealthConfigError(f"{path}: {msgs}") from exc
    missing = open_decisions(cfg)
    if require_complete and missing:
        raise HealthConfigError(f"{path}: open decisions not yet filled in: {missing} "
                                "(docs/decisions.md, 'Health monitoring component')")
    return cfg
