"""Metrics that describe one feature per participant.

The functions expect a single feature in long format (column ``data``, one row per window in temporal order) and combine
all rows of a participant. For wide data see :mod:`empkins_macro.feature_extraction.temporal_change`.
"""

import numpy as np
import pandas as pd

from empkins_macro.utils._participant_level import resolve_participant_level


def min_max(dataframe: pd.DataFrame, participant_level: str | None = None) -> pd.DataFrame:
    """Calculate the maximum minus the minimum for every participant.

    Parameters
    ----------
    dataframe : :class:`~pandas.DataFrame`
        feature data in long format with one index level that contains the participant IDs
    participant_level : str, optional
        name of the index level with participant IDs or ``None`` to use the default name ``participant`` (the former
        name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        metric per participant

    """
    participant_level = resolve_participant_level(dataframe.index.names, participant_level)
    max = dataframe.groupby(participant_level).max()
    min = dataframe.groupby(participant_level).min()
    diff = max - min
    diff = diff.rename(columns={"data": "min-max"})

    return diff


def averages(series: pd.Series) -> pd.Series:
    """Calculate the mean of the first 3 minus the mean of the last 3 values of ``series``."""
    return series.head(3).mean() - series.tail(3).mean()


def diff_head_tail(dataframe: pd.DataFrame, participant_level: str | None = None) -> pd.DataFrame:
    """Calculate the mean of the first 3 minus the mean of the last 3 values for every participant.

    Positive values are a decrease over time.

    Parameters
    ----------
    dataframe : :class:`~pandas.DataFrame`
        feature data in long format with one index level that contains the participant IDs
    participant_level : str, optional
        name of the index level with participant IDs or ``None`` to use the default name ``participant`` (the former
        name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        metric per participant

    """
    participant_level = resolve_participant_level(dataframe.index.names, participant_level)
    diff_head_tail = dataframe.groupby(participant_level).apply(averages)
    diff_head_tail = diff_head_tail.rename(columns={"data": "diff-head-tail"})

    return diff_head_tail


def average_decrease(dataframe: pd.DataFrame, participant_level: str | None = None) -> pd.DataFrame:
    """Calculate the mean difference between consecutive rows for every participant.

    Despite the name, a decrease over time gives a negative value.

    Parameters
    ----------
    dataframe : :class:`~pandas.DataFrame`
        feature data in long format with one index level that contains the participant IDs
    participant_level : str, optional
        name of the index level with participant IDs or ``None`` to use the default name ``participant`` (the former
        name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        metric per participant

    """
    participant_level = resolve_participant_level(dataframe.index.names, participant_level)
    av = dataframe.groupby(participant_level).apply(lambda x: np.mean(np.diff(x["data"])))
    return av.to_frame(name="average_dec")


def percent_decrease(dataframe: pd.DataFrame, participant_level: str | None = None) -> pd.DataFrame:
    """Calculate the range relative to the maximum, ``(max - min) / max``, for every participant.

    Despite the name, the result is a fraction (``0.75``, not 75 %) and does not depend on the order of the rows, i.e. a
    decrease and an increase give the same value.

    Parameters
    ----------
    dataframe : :class:`~pandas.DataFrame`
        feature data in long format with one index level that contains the participant IDs
    participant_level : str, optional
        name of the index level with participant IDs or ``None`` to use the default name ``participant`` (the former
        name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        metric per participant

    """
    participant_level = resolve_participant_level(dataframe.index.names, participant_level)
    max_ns = dataframe.groupby(participant_level).max()
    min_ns = dataframe.groupby(participant_level).min()

    percent_dec = (max_ns - min_ns) / max_ns

    percent_dec = percent_dec.rename(columns={"data": "percent_dec"})
    return percent_dec


def slp(series):
    """Return the slope of a straight line fitted to all points of ``series`` (per row)."""
    x = np.arange(series.shape[0])
    y = series
    s, i = np.polyfit(x, y, 1)
    return s


def intersct(series):
    """Return the intercept of a straight line fitted to all points of ``series`` (value at the first row)."""
    x = np.arange(series.shape[0])
    y = series
    s, i = np.polyfit(x, y, 1)
    return i


def coefficients_2d(series):
    """Return the coefficients of a second-order polynomial fitted to ``series``, highest order first."""
    x = np.arange(series.shape[0])
    y = series
    c = np.polyfit(x, y, 2)
    return c


def approximation_2d(dataframe: pd.DataFrame, participant_level: str | None = None):
    """Fit a second-order polynomial to the rows of every participant.

    The coefficients are in descending order, unlike ``a0``, ``a1``, ``a2`` of
    :func:`empkins_macro.feature_extraction.temporal_change.polyfit_2d`.

    Parameters
    ----------
    dataframe : :class:`~pandas.DataFrame`
        feature data in long format with one index level that contains the participant IDs
    participant_level : str, optional
        name of the index level with participant IDs or ``None`` to use the default name ``participant`` (the former
        name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        the columns ``coeff1`` (``x**2``), ``coeff2`` (``x``) and ``coeff3`` (constant term), where ``x`` is the
        position of the row (0, 1, 2, ...)

    """
    participant_level = resolve_participant_level(dataframe.index.names, participant_level)
    coeff = dataframe.groupby(participant_level, group_keys=False)["data"].apply(coefficients_2d)
    coeff = pd.DataFrame(coeff.tolist(), index=coeff.index, columns=["coeff1", "coeff2", "coeff3"])

    return coeff


def slope(
    dataframe: pd.DataFrame, half: bool = False, participant_level: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit a straight line to the rows of every participant (optionally only to the first half of the windows).

    Parameters
    ----------
    dataframe : :class:`~pandas.DataFrame`
        feature data in long format with one index level that contains the participant IDs
    half : bool, optional
        ``True`` to use only the first half of the windows. Default: ``False``
    participant_level : str, optional
        name of the index level with participant IDs or ``None`` to use the default name ``participant`` (the former
        name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    tuple of :class:`~pandas.DataFrame`
        slope and intercept per participant

    """
    participant_level = resolve_participant_level(dataframe.index.names, participant_level)
    if half:
        # only use the first half of the windows for the slope calculation
        idx = "window_count"

        if "Recording time" in dataframe.index.names:
            idx = "Recording time"

        half_window_count = int(np.ceil(dataframe.index.get_level_values(idx).nunique() / 2))
        dataframe = dataframe.loc[
            dataframe.index.get_level_values(idx).isin(dataframe.index.get_level_values(idx)[:half_window_count])
        ]

    slopes = dataframe.groupby(participant_level, group_keys=False)["data"].apply(slp)
    intersect = dataframe.groupby(participant_level, group_keys=False)["data"].apply(intersct)

    if half:
        return slopes.to_frame(name="slope_half"), intersect.to_frame(name="intersect_half")

    return slopes.to_frame(name="slope"), intersect.to_frame(name="intersect")
