"""Deterministic COP inputs shared by the parity tests and the reference-value generator."""

import numpy as np
import pandas as pd

RATE = 60.0


def cop_xy(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Flat x/y COP trajectory (random walk plus a slow oscillation)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / RATE
    x = np.cumsum(rng.normal(0, 0.5, n)) + 5 * np.sin(2 * np.pi * 0.2 * t)
    y = np.cumsum(rng.normal(0, 0.5, n)) + 3 * np.cos(2 * np.pi * 0.3 * t)
    return pd.DataFrame({"x": x, "y": y}, index=pd.RangeIndex(n, name="sample"))


def with_nan(data: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``data`` with NaN rows (separate and adjacent) in the first column and one in the second."""
    out = data.copy()
    out.iloc[[3, 4, 50, 120], 0] = np.nan
    out.iloc[200, 1] = np.nan
    return out


def zebris_wide(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Wide Zebris-style frame: ``("cop", "both", "total", x/y)`` plus further x/y columns."""
    base = cop_xy(n, seed)
    other = cop_xy(n, seed + 1)
    columns = {
        ("cop", "both", "total", "x"): base["x"],
        ("cop", "both", "total", "y"): base["y"],
        ("cop", "left", "total", "x"): other["x"],
        ("cop", "left", "total", "y"): other["y"],
        ("cop", "right", "total", "x"): other["x"] * 0.5,
        ("cop", "right", "total", "y"): other["y"] * 0.5,
    }
    return pd.DataFrame(columns, index=base.index)


def zebris_realistic(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Zebris-like frame: float ``time`` index, named column levels and additional force columns."""
    wide = zebris_wide(n, seed)
    rng = np.random.default_rng(seed + 10)
    columns = {key: column.to_numpy() for key, column in wide.items()}
    for foot in ("both", "left", "right"):
        columns[("force", foot, "total", "z")] = 400.0 + rng.normal(0, 5, n)
    out = pd.DataFrame(columns, index=pd.Index(np.arange(n) / RATE, name="time"))
    out.columns = pd.MultiIndex.from_tuples(out.columns, names=["channel", "foot", "foot_region", "axis"])
    return out
