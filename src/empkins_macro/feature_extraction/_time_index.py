"""Plausibility check of the sampling rate against a time index."""

import warnings

import numpy as np
import pandas as pd

__all__ = ["warn_if_rate_mismatch"]


def warn_if_rate_mismatch(data: pd.DataFrame, sampling_rate_hz: float) -> None:
    """Warn if the time index of ``data`` (seconds, float) does not match ``sampling_rate_hz``.

    Like the check of the expert features, the **median** sample spacing is compared with ``1 / sampling_rate_hz``
    (rtol 1 %). Timestamps rounded to milliseconds (60 Hz -> 16/17 ms steps) have a median of 17 ms, 2 % off, although
    the rate is right; therefore a warning is only issued if the *mean* spacing (``duration / (n - 1)``) deviates by
    more than 1 % as well. Jitter and rounding do not warn, a wrong rate does.
    """
    times = data.index.to_numpy(dtype=float)
    if len(times) < 2:
        return
    diffs = np.diff(times)
    median, mean = float(np.median(diffs)), float(diffs.mean())
    expected = 1 / sampling_rate_hz
    if not (np.isfinite(median) and np.isfinite(mean)) or median <= 0:
        return
    if not np.isclose(median, expected, rtol=0.01) and not np.isclose(mean, expected, rtol=0.01):
        warnings.warn(
            f"The median sample spacing of the data index ({median:.6g} s, i.e. {1 / median:.6g} Hz) does not match "
            f"sampling_rate_hz ({sampling_rate_hz:g} Hz, i.e. {expected:.6g} s). Times are converted with the given "
            "sampling_rate_hz.",
            UserWarning,
            stacklevel=4,
        )
