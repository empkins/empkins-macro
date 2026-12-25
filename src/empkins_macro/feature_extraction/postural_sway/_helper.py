"""Helpers to validate and prepare COP trajectories."""

from typing import Literal

import numpy as np
import pandas as pd

NanPolicy = Literal["drop", "raise"]

_AXES = ["x", "y", "norm"]


def prepare_cop_data(data: pd.DataFrame, prepro_algo=None, nan_policy: str = "drop") -> pd.DataFrame:
    """Select the COP axes of one trajectory and handle missing samples.

    Columns whose last name level is ``x``, ``y`` or ``norm`` are kept (flat names such as ``cop_x`` are reduced to
    their last ``_``-separated part). No axes are invented, existing time samples are retained.

    Parameters
    ----------
    data : pd.DataFrame
        COP data of exactly one trajectory with unique ``x``/``y``/``norm`` axes.
    prepro_algo : BaseAlgorithm, optional
        Filter that is cloned and applied after the NaN handling; its ``output_`` replaces the data.
    nan_policy : {"drop", "raise", "keep"}
        ``"drop"`` removes rows containing NaN (legacy behavior, index of the remaining rows is retained);
        ``"raise"`` raises a ``ValueError``; ``"keep"`` (internal, used by RSA) leaves NaN untouched.
        Infinite values always raise.

    Returns
    -------
    pd.DataFrame
        Copy of the selected axes.

    Raises
    ------
    TypeError
        If ``data`` is not a data frame.
    ValueError
        If the axes are missing/duplicated, ``nan_policy`` is unknown, or the data contain NaN (``"raise"``) or
        infinite values.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if nan_policy not in ("drop", "raise", "keep"):
        raise ValueError("nan_policy must be 'drop' or 'raise'")
    work = data.copy(deep=True)
    if not isinstance(work.columns, pd.MultiIndex):
        work = work.rename(columns={c: str(c).split("_")[-1] for c in work.columns})
        work.columns.name = work.columns.name or "axis"
    work = work.loc[:, work.columns.get_level_values(-1).isin(_AXES)]
    if work.shape[1] == 0 or work.columns.get_level_values(-1).duplicated().any():
        raise ValueError("Select one nonempty COP trajectory with unique x/y/norm axes")
    values = work.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("COP data must not contain infinite values")
    if nan_policy != "keep" and np.isnan(values).any():
        if nan_policy == "raise":
            raise ValueError("COP data must be finite (nan_policy='raise'); clean gaps or use nan_policy='drop'")
        work = work.dropna()
    if prepro_algo is not None:
        work = prepro_algo.clone().apply(data=work).output_.copy()
        return prepare_cop_data(work, nan_policy=nan_policy)
    return work


def get_cop_axis(data: pd.DataFrame, axis: str) -> pd.Series:
    """Return the single column of a prepared COP frame whose last name level is ``axis``."""
    positions = np.flatnonzero(data.columns.get_level_values(-1) == axis)
    if len(positions) != 1:
        raise ValueError(f"Expected exactly one {axis!r} column")
    return data.iloc[:, positions[0]]


def centered(data: pd.DataFrame, reset_origin: bool, window: tuple[float, float]) -> pd.DataFrame:
    """Subtract the mean of the first ``window`` (elapsed seconds) from ``data`` if ``reset_origin`` is set."""
    if not reset_origin:
        return data.copy()
    if len(window) != 2 or window[1] <= window[0]:
        raise ValueError("window must be an increasing pair in elapsed seconds")
    elapsed = data.index - data.index[0]
    if isinstance(elapsed, pd.TimedeltaIndex):
        elapsed = elapsed.total_seconds()
    mask = (elapsed >= window[0]) & (elapsed <= window[1])
    if not mask.any():
        raise ValueError("Origin window contains no samples")
    return data - data.loc[mask].mean()
