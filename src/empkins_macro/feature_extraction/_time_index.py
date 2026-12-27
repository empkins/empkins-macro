"""Plausibility check of the sampling rate against a time index."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import tpcp

__all__ = ["warn_if_index_gaps", "warn_if_rate_mismatch"]

_INTERNAL_DIRS = (str(Path(__file__).resolve().parents[1]), str(Path(tpcp.__file__).resolve().parent))


def _caller_stacklevel() -> int:
    """Stack level (for :func:`warnings.warn` called by the caller of this function) of the first outside frame.

    Frames of ``empkins_macro`` and ``tpcp`` (action wrappers) are skipped, so that the warning points to user code.
    ``skip_file_prefixes`` of :func:`warnings.warn` needs Python 3.12.
    """
    frame = sys._getframe(2)  # the caller of the function that warns
    level = 2
    while frame is not None and str(Path(frame.f_code.co_filename).resolve()).startswith(_INTERNAL_DIRS):
        frame = frame.f_back
        level += 1
    return level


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
            stacklevel=_caller_stacklevel(),
        )


def warn_if_index_gaps(index: pd.Index, sampling_rate_hz: float) -> None:
    """Warn if ``index`` (seconds, float) has a gap larger than 1.5 sample periods (dropped frames).

    Position-based gait parameters (``gait_velocity``, ``cadence``) are calculated from the number of samples between
    events, so missing frames bias them. The definition is not changed; interpolate missing frames first.
    """
    times = np.asarray(index, dtype=float)
    if len(times) < 2:
        return
    largest = float(np.max(np.diff(times)))
    if largest > 1.5 / sampling_rate_hz:
        warnings.warn(
            f"The time index has gaps (largest {largest:.6g} s, more than 1.5 sample periods of "
            f"{1 / sampling_rate_hz:.6g} s); position-based gait parameters such as gait_velocity/cadence may be "
            "biased. Interpolate missing frames first.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )
