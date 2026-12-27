"""Features that describe how a value changes over consecutive windows.

All functions expect wide data (one row per feature, one column per window in temporal order) and return one row per
feature. :class:`~empkins_macro.feature_extraction.TemporalChangeFeatures` applies them to data in long format.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

_INDEX_LEVELS: Sequence[str] = ["temporal_change", "metric", "type", "body_part", "channel", "axis"]
_INDEX_LEVELS_OUT: Sequence[str] = ["body_part", "channel", "type", "metric", "temporal_change", "axis"]


def max_min(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the maximum minus the minimum of every row.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One row per feature, one column per window in temporal order.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The column ``max_min``.

    """
    out = data.max(axis=1) - data.min(axis=1)
    return out.to_frame(name="max_min")


def diff_head_tail(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the mean of the first 3 minus the mean of the last 3 values of every row.

    Positive values are a decrease over time.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One row per feature, one column per window in temporal order.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The column ``diff_head_tail``.

    Notes
    -----
    For fewer than 6 values, head and tail overlap; for 3 or fewer values both cover the same samples and the result
    is always 0. NaN values are skipped when computing the means (``skipna``), whereas the polynomial fits
    (:func:`linefit_1d`, :func:`polyfit_2d`, ...) return NaN for rows containing NaN.
    """
    out = data.iloc[:, :3].mean(axis=1) - data.iloc[:, -3:].mean(axis=1)
    return out.to_frame(name="diff_head_tail")


def average_decrease(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the mean difference between consecutive windows of every row.

    Despite the name, a decrease over time gives a negative value. Without missing values, the result only depends on
    the first and the last window: ``(last - first) / (n_windows - 1)``.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One row per feature, one column per window in temporal order.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The column ``average_dec``.

    """
    out = data.diff(axis=1).mean(axis=1)
    return out.to_frame(name="average_dec")


def percent_decrease(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the range of every row relative to its maximum, ``(max - min) / max``.

    Despite the name, the result is a fraction (``0.75``, not 75 %) and does not depend on the order of the windows,
    i.e. a decrease and an increase give the same value.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One row per feature, one column per window in temporal order.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The column ``percent_dec``.

    """
    out = (data.max(axis=1) - data.min(axis=1)) / data.max(axis=1)
    return out.to_frame(name="percent_dec")


def polyfit_2d(data: pd.DataFrame):
    """Fit a second-order polynomial to every row.

    The coefficient ``aN`` belongs to ``x**N``, where ``x`` is the position of the window (0, 1, 2, ...).

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One row per feature, one column per window in temporal order.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The columns ``polyfit_2d_a0``, ``polyfit_2d_a1`` and ``polyfit_2d_a2``. Rows with NaN or infinite
        values give NaN.

    """
    return _slope_helper(data, degree=2, half=False)


def polyfit_2d_half(data: pd.DataFrame):
    """Fit a second-order polynomial to the first half of every row.

    Only the first half of the windows is used (rounded up for an odd number of windows).

    The coefficient ``aN`` belongs to ``x**N``, where ``x`` is the position of the window (0, 1, 2, ...).

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One row per feature, one column per window in temporal order.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The columns ``polyfit_2d_a0_half``, ``polyfit_2d_a1_half`` and ``polyfit_2d_a2_half``. Rows with NaN
        or infinite values give NaN.

    """
    return _slope_helper(data, degree=2, half=True)


def linefit_1d(data: pd.DataFrame) -> pd.DataFrame:
    """Fit a straight line to every row.

    The coefficient ``aN`` belongs to ``x**N``, where ``x`` is the position of the window (0, 1, 2, ...).

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One row per feature, one column per window in temporal order.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The columns ``linefit_a0`` (intercept) and ``linefit_a1`` (slope per window). Rows with NaN or infinite
        values give NaN.

    """
    return _slope_helper(data, degree=1, half=False)


def linefit_1d_half(data: pd.DataFrame) -> pd.DataFrame:
    """Fit a straight line to the first half of every row.

    Only the first half of the windows is used (rounded up for an odd number of windows).

    The coefficient ``aN`` belongs to ``x**N``, where ``x`` is the position of the window (0, 1, 2, ...).

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One row per feature, one column per window in temporal order.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The columns ``linefit_a0_half`` (intercept) and ``linefit_a1_half`` (slope per window). Rows with NaN
        or infinite values give NaN.

    """
    return _slope_helper(data, degree=1, half=True)


def _slope_helper(data: pd.DataFrame, degree: int | None = 1, half: bool | None = False) -> pd.DataFrame:
    """Fit a polynomial to all points in a dataframe (with the option to only use the first half of the values).

    The columns of the result are named ``a{N}``, where ``a{N}`` is the coefficient of ``x**N`` and ``x`` is the
    position (0, 1, 2, ...) of the value within the row. Hence, ``a0`` is the intercept and ``a1`` the slope per step.
    """
    n_windows = len(data.columns)
    if half:
        n_windows = int(np.ceil(n_windows / 2))

    values = data.iloc[:, :n_windows].to_numpy(dtype=float)
    # All rows are fitted at once, so a single infinite value would make the coefficients of all rows NaN.
    invalid = ~np.isfinite(values).all(axis=1)
    values = np.where(invalid[:, np.newaxis], 0, values)
    out = np.polynomial.polynomial.polyfit(x=np.arange(n_windows), y=values.T, deg=degree).T
    out[invalid] = np.nan
    out = pd.DataFrame(out, index=data.index)
    # `np.polynomial.polynomial.polyfit` returns the coefficients in ascending order (column N -> x**N)
    out.columns = [f"a{col}" for col in out.columns]
    out = out.add_prefix("linefit_") if degree == 1 else out.add_prefix(f"polyfit_{degree}d_")

    if half:
        out = out.add_suffix("_half")
    return out
