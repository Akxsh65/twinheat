"""Sensor model (docs/health_monitoring_plan.md §0a).

A sensor is one cell (layer, y, x) of the [4, N, N] field; it reads that cell's θ (K). The noise is
additive Gaussian with standard deviation sigma (K), drawn from the caller's seeded generator
(CLAUDE.md §4). Sensor positions are cell indices, so no mm conversion happens here (CLAUDE.md §0
rule 6). The sigma and the cells are open decisions (config/health.yaml).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["VIA_ARRAY_SENSOR_MODES", "board_cells", "check_cells", "measure", "read"]

Cell = tuple[int, int, int]
VIA_ARRAY_SENSOR_MODES = ("none", "L4_centre")


def board_cells(record: dict[str, Any], base: Sequence[Cell], mode: str, spec: Any,
                n: int) -> list[Cell]:
    """This board's sensor cells: the fixed `base` layout, then for mode "L4_centre" one sensor on
    L4 (layer 3) at the centre of each via array (record mm, converted by
    data.raster.cell_of_point). A cell already in the list is not added twice. L4 because on L1
    the array lies under the chip package, where no sensor can be mounted.
    """
    if mode not in VIA_ARRAY_SENSOR_MODES:
        raise ValueError(f"via_array_sensors must be one of {VIA_ARRAY_SENSOR_MODES}, "
                         f"got {mode!r}")
    cells = [tuple(int(v) for v in c) for c in base]
    if mode == "L4_centre":
        from data.raster import cell_of_point
        for a in record["via_arrays"]:
            c = (3, *cell_of_point(a["x0"] + a["w"] / 2, a["y0"] + a["h"] / 2, spec, n))
            if c not in cells:
                cells.append(c)
    return cells


def check_cells(cells: Sequence[Cell], shape: tuple[int, int, int]) -> np.ndarray:
    """cells as an int array [n_sensors, 3]; ValueError naming the bad cell."""
    if len(cells) == 0:
        raise ValueError("cells is empty: at least one sensor is needed")
    c = np.asarray(cells)
    if c.ndim != 2 or c.shape[1] != 3 or not np.issubdtype(c.dtype, np.integer):
        raise ValueError(f"cells must be integer (layer, y, x) triples, got {cells!r}")
    L, ny, nx = shape
    for lay, y, x in c:
        if not 0 <= lay < L:
            raise ValueError(f"sensor ({lay}, {y}, {x}): layer must be in 0..{L - 1}")
        if not (0 <= y < ny and 0 <= x < nx):
            raise ValueError(f"sensor ({lay}, {y}, {x}) is outside the {ny} x {nx} grid")
    if len({tuple(r) for r in c.tolist()}) != len(c):
        raise ValueError(f"cells has duplicate sensors: {cells!r}")
    return c


def read(theta: np.ndarray, cells: Sequence[Cell]) -> np.ndarray:
    """Noise-free readings θ[cells] (K), in the order of `cells`. theta is [4, N, N]."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim != 3:
        raise ValueError(f"theta must be [layer, y, x], got shape {theta.shape}")
    c = check_cells(cells, theta.shape)
    return theta[c[:, 0], c[:, 1], c[:, 2]]


def measure(theta: np.ndarray, cells: Sequence[Cell], sigma: float,
            rng: np.random.Generator) -> np.ndarray:
    """Noisy readings θ[cells] + N(0, sigma²) (K)."""
    if not (isinstance(sigma, int | float) and math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be a positive number of kelvin, got {sigma!r}")
    clean = read(theta, cells)
    return clean + sigma * rng.standard_normal(clean.size)
