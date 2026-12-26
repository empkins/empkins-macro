import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from empkins_macro.feature_extraction._time_index import _caller_stacklevel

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


def _warn_if_index_mismatch(data: pd.DataFrame, sampling_rate: float) -> None:
    """Warn if the sample spacing of a time-based index does not match ``sampling_rate``."""
    index = data.index
    if len(index) < 2:
        return
    if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        secs = np.asarray((index - index[0]).total_seconds(), dtype=float)
        diffs = np.diff(secs)
    elif pd.api.types.is_float_dtype(index.dtype):
        diffs = np.diff(index.to_numpy(dtype=float))
    else:  # integer / RangeIndex: sample numbers, no time information
        return
    median, mean = float(np.median(diffs)), float(np.mean(diffs))
    if not (np.isfinite(median) and np.isfinite(mean)) or median <= 0 or mean <= 0:
        return  # NaN in the index or no usable time information: no plausibility statement possible
    expected = 1 / sampling_rate
    # Both statistics must deviate: timestamps rounded to milliseconds (e.g. 17/16/17 ms at 60 Hz) shift the median
    # but not the mean spacing, and are still consistent with the given rate.
    if not np.isclose(median, expected, rtol=0.01) and not np.isclose(mean, expected, rtol=0.01):
        warnings.warn(
            f"The sample spacing of the data index (median {median:.6g} s, mean {mean:.6g} s, i.e. about "
            f"{1 / mean:.6g} Hz) does not match the given sampling_rate ({sampling_rate:g} Hz, i.e. {expected:.6g} s). "
            "Durations, counts and ratios are computed with the given sampling_rate.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )


def compute_params_from_start_end_time_array(
    start_end: pd.DataFrame | None,
    data: pd.DataFrame,
    sampling_rate: float,
    n_valid_samples: int | None = None,
    *,
    check_index: bool = True,
) -> pd.Series:
    """Compute count, ratio and duration statistics of events.

    Parameters
    ----------
    start_end : :class:`~pandas.DataFrame` or None
        Events with columns ``start`` and ``end`` in seconds (half-open intervals). An empty DataFrame means that no
        event was detected (count and ratio are 0, durations are NaN). ``None`` means that events are undefined for
        this input, e.g., because it contains no valid sample (all features are NaN).
    data : :class:`~pandas.DataFrame`
        Data the events were detected in; its length defines the recording length.
    sampling_rate : float
        Sampling rate of ``data`` in Hz (required). The recording length is ``len(data) / sampling_rate``. If the
        index of ``data`` is in seconds (float) or a datetime/timedelta index, a ``UserWarning`` is issued when both its
        median and its mean sample spacing deviate by more than 1 % from ``1 / sampling_rate`` (timestamps rounded to
        milliseconds therefore do not warn).
    n_valid_samples : int, optional
        Number of samples without missing values. If given, ``count_per_min`` and ``ratio_percent`` refer to the valid
        duration ``n_valid_samples / sampling_rate`` instead of the recording length. All features are NaN if it is 0.
    check_index : bool, optional
        ``False`` skips the comparison of the index with ``sampling_rate``, for callers that already did it once.

    Returns
    -------
    :class:`~pandas.Series`
        ``count_per_min``, ``ratio_percent``, ``max_duration_sec``, ``mean_duration_sec``, ``std_duration_sec``.
    """
    sampling_rate = _check_sampling_rate(sampling_rate)
    if check_index:
        _warn_if_index_mismatch(data, sampling_rate)
    data_len = (len(data) if n_valid_samples is None else n_valid_samples) / sampling_rate
    if start_end is None or n_valid_samples == 0:
        return pd.Series(
            np.nan,
            index=["count_per_min", "ratio_percent", "max_duration_sec", "mean_duration_sec", "std_duration_sec"],
        )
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
