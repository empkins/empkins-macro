"""Helpers to validate and prepare COP trajectories."""

import warnings
from typing import Literal

import numpy as np
import pandas as pd

NanPolicy = Literal["drop", "raise"]

_AXES = ["x", "y", "norm"]


def prepare_cop_data(
    data: pd.DataFrame, prepro_algo=None, nan_policy: str = "drop", sampling_rate_hz: float | None = None
) -> pd.DataFrame:
    """Select the COP axes of one trajectory and handle missing samples.

    Columns whose last name level is ``x``, ``y`` or ``norm`` are kept (flat names such as ``cop_x`` are reduced to
    their last ``_``-separated part). No axes are invented, existing time samples are retained.

    Parameters
    ----------
    data : pd.DataFrame
        COP data of exactly one trajectory with unique ``x``/``y``/``norm`` axes.
    prepro_algo : BaseAlgorithm, optional
        Filter that is cloned and applied to the selected axes with ``sampling_rate_hz``; its ``output_`` replaces
        the data. With ``nan_policy="drop"`` only leading/trailing NaN rows are removed before filtering; NaN inside
        the recording raise, because filtering across the gaps would use a wrong time base.
    sampling_rate_hz : float, optional
        Passed to ``prepro_algo``.
    nan_policy : {"drop", "raise", "keep"}
        ``"drop"`` removes rows containing NaN (index of the remaining rows is retained);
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
        If the axes are missing/duplicated, ``nan_policy`` is unknown, the data contain NaN (``"raise"``) or
        infinite values, no valid sample is left (``"drop"``), or ``prepro_algo`` is combined with NaN inside the
        recording or with too few samples.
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
        raise ValueError(
            "Select one COP trajectory with unique axes named 'x', 'y' or 'norm' (flat column names are reduced to "
            "the part after the last '_', multi-index columns use their last level); got columns "
            f"{list(work.columns)!r} after selection"
        )
    values = work.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("COP data must not contain infinite values")
    if nan_policy != "keep" and np.isnan(values).any():
        if nan_policy == "raise":
            raise ValueError("COP data must be finite (nan_policy='raise'); clean gaps or use nan_policy='drop'")
        valid = np.flatnonzero(~np.isnan(values).any(axis=1))
        if len(valid) == 0:
            raise ValueError("COP data contain no valid samples")
        if prepro_algo is not None and len(valid) != valid[-1] - valid[0] + 1:
            raise ValueError(
                "prepro_algo cannot be combined with NaN samples inside the recording: filtering across gaps is not "
                "meaningful. Interpolate or remove the gaps first (leading/trailing NaN rows are trimmed "
                "automatically)."
            )
        work = work.iloc[valid]
    if prepro_algo is not None:
        try:
            work = prepro_algo.clone().apply(data=work, sampling_rate_hz=sampling_rate_hz).output_.copy()
        except ValueError as err:
            if "padlen" in str(err):
                raise ValueError(
                    f"The data ({len(work)} samples) are too short for prepro_algo (need more samples than the "
                    "filter's padlen)."
                ) from err
            raise
        return prepare_cop_data(work, nan_policy=nan_policy)
    return work


def get_cop_axis(data: pd.DataFrame, axis: str) -> pd.Series:
    """Return the single column of a prepared COP frame whose last name level is ``axis``."""
    positions = np.flatnonzero(data.columns.get_level_values(-1) == axis)
    if len(positions) != 1:
        raise ValueError(f"Expected exactly one {axis!r} column")
    return data.iloc[:, positions[0]]


def centered(
    data: pd.DataFrame, reset_origin: bool, window: tuple[float, float], sampling_rate_hz: float | None = None
) -> pd.DataFrame:
    """Subtract the mean of the first ``window`` seconds from ``data`` if ``reset_origin`` is set.

    Elapsed time is taken from a datetime/timedelta index. For any other index it is computed from the sample
    position and ``sampling_rate_hz`` (``position / sampling_rate_hz``), independent of the index values. Only
    without a sampling rate the numeric index values are interpreted as seconds (an integer index then raises a
    ``UserWarning``, because it usually holds sample numbers; pass ``sampling_rate_hz``).

    With ``nan_policy="drop"`` and a non-time index, the position-based time is counted over the *remaining* rows,
    i.e. it shifts by the number of rows dropped before a sample.
    """
    if not reset_origin:
        return data.copy()
    if len(window) != 2 or window[1] <= window[0]:
        raise ValueError("window must be an increasing pair in elapsed seconds")
    if isinstance(data.index, pd.DatetimeIndex | pd.TimedeltaIndex):
        elapsed = np.asarray((data.index - data.index[0]).total_seconds())
    elif sampling_rate_hz is not None:
        if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be finite and positive")
        elapsed = np.arange(len(data)) / sampling_rate_hz
    else:
        if pd.api.types.is_integer_dtype(data.index.dtype):
            warnings.warn(
                "Integer index interpreted as seconds for the origin window; pass sampling_rate_hz.",
                UserWarning,
                stacklevel=5,
            )
        elapsed = np.asarray(data.index - data.index[0], dtype=float)
    mask = (elapsed >= window[0]) & (elapsed <= window[1])
    if not mask.any():
        raise ValueError("Origin window contains no samples")
    return data - data.loc[mask].mean()
