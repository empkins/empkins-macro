from collections.abc import Sequence

import numpy as np
import pandas as pd

_INDEX_LEVELS: Sequence[str] = ["body_part", "type", "channel", "axis", "metric"]
_INDEX_LEVELS_OUT: Sequence[str] = ["body_part", "channel", "type", "metric", "axis"]


def _check_sampling_rate(sampling_rate: float) -> float:
    try:
        valid = np.isfinite(sampling_rate) and sampling_rate > 0
    except TypeError:
        valid = False
    if not valid:
        raise ValueError(f"`sampling_rate` must be a finite, positive number (in Hz), got {sampling_rate!r}.")
    return float(sampling_rate)


def start_end_array_indices_to_time(data: pd.DataFrame, start_end: np.ndarray, sampling_rate: float) -> pd.DataFrame:
    """Convert half-open sample intervals ``[start, end)`` to start and end times in seconds.

    The end of an interval is *exclusive*, as returned by BioPsyKit >= 0.15 and
    :func:`biopsykit.utils.array_handling.bool_array_to_start_end_array`. An event that consists of a single sample
    therefore lasts ``1 / sampling_rate`` seconds. An interval ending at ``len(data)`` ends one sample period after the
    time of the last sample.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Data whose index contains the sample times in seconds (or a datetime/timedelta index, which is converted to
        seconds relative to the first sample).
    start_end : :class:`~numpy.ndarray`
        Integer array of shape (n, 2) with start (inclusive) and end (exclusive) sample indices. Is not modified.
    sampling_rate : float
        Sampling rate of ``data`` in Hz.

    Returns
    -------
    :class:`~pandas.DataFrame`
        DataFrame with columns ``start`` and ``end`` in seconds (empty if there is no interval).

    Raises
    ------
    ValueError
        If ``sampling_rate`` is not finite and positive, if ``start_end`` is not an integer array of shape (n, 2), or
        if an interval does not satisfy ``0 <= start < end <= len(data)``.
    """
    sampling_rate = _check_sampling_rate(sampling_rate)
    bounds = np.asarray(start_end)
    if bounds.size == 0:
        return pd.DataFrame(columns=["start", "end"], dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or not np.issubdtype(bounds.dtype, np.integer):
        raise ValueError("`start_end` must be an integer array of shape (n, 2).")
    if (bounds[:, 0] < 0).any() or (bounds[:, 1] > len(data)).any() or (bounds[:, 1] <= bounds[:, 0]).any():
        raise ValueError("Intervals must satisfy 0 <= start < end <= len(data).")
    if isinstance(data.index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        times = np.asarray((data.index - data.index[0]).total_seconds(), dtype=float)
    else:
        times = data.index.to_numpy(dtype=float)
    times = np.append(times, times[-1] + 1 / sampling_rate)
    return pd.DataFrame(times[bounds], columns=["start", "end"])


def compute_params_from_start_end_time_array(
    start_end: pd.DataFrame, data: pd.DataFrame, sampling_rate: float
) -> pd.Series:
    sampling_rate = _check_sampling_rate(sampling_rate)
    data_len = len(data) / sampling_rate
    if len(start_end) == 0:
        # no period detected at all: explicit values with the same output form
        return pd.Series(
            {
                "count_per_min": 0.0,
                "ratio_percent": 0.0,
                "max_duration_sec": np.nan,
                "mean_duration_sec": np.nan,
                "std_duration_sec": np.nan,
            }
        )
    start_end_duration = start_end.diff(axis=1)["end"]

    dict_out = {
        "count_per_min": (60 * len(start_end_duration)) / data_len,
        "ratio_percent": 100 * (np.sum(start_end_duration) / data_len),
        "max_duration_sec": start_end_duration.max(),
        "mean_duration_sec": start_end_duration.mean(),
        "std_duration_sec": start_end_duration.std(),
        # "longer_than_3sec": start_end_duration[start_end_duration > 3].count(),
    }

    return pd.Series(dict_out)
