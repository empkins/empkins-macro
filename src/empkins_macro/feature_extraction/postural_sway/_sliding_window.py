"""Clone and execute an output-producing algorithm in sample windows."""

import warnings

import numpy as np
import pandas as pd
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import BaseAlgorithm

__all__ = ["SlidingWindowComputation"]


class SlidingWindowComputation(BaseAlgorithm):
    """Apply a child algorithm to overlapping windows of the data.

    The child is configured in the constructor (so its parameters are tunable via ``algorithm__<param>``) and cloned
    for every window; the child itself never holds results.

    Window length and step follow the legacy ``biopsykit.utils.array_handling.sliding_window`` convention used by
    ``CopDistanceCalculationSlidingWindow``: ``size = int(window_size_sec * sampling_rate_hz)`` and
    ``step = size - int(overlap_percent / 100 * size)`` samples. ``overlap_percent`` is always read as percent;
    values in ``(0, 1]`` trigger a ``UserWarning`` because biopsykit would read them as fractions.

    Parameters
    ----------
    algorithm : BaseAlgorithm
        Child algorithm; must accept ``apply(data, sampling_rate_hz=...)`` and provide ``output_``.
    window_size_sec : float
        Window length in seconds.
    overlap_percent : float
        Overlap of consecutive windows in percent, ``0 <= overlap_percent < 100``.
    drop_incomplete : bool
        By default (``False``, legacy behavior) trailing windows that start inside the data but are shorter than
        ``window_size_sec`` are kept and passed to the child with fewer samples. If ``True`` only complete windows
        are processed and a ``ValueError`` is raised if there is none. If the data are not longer than one window,
        the default yields a single (possibly shorter) window.

    Attributes
    ----------
    output_ : pd.DataFrame
        Child outputs concatenated with the window number as first index level ``window_index``.
    algorithms_ : dict of int to BaseAlgorithm
        The executed clone of every window.
    windows_ : pd.DataFrame
        Half-open sample bounds ``start``/``end`` of every window (``end`` is clipped to the data length).
    """

    algorithm: BaseAlgorithm | None
    window_size_sec: float
    overlap_percent: float
    drop_incomplete: bool

    algorithms_: dict[int, BaseAlgorithm]
    windows_: pd.DataFrame

    def __init__(
        self,
        *,
        algorithm: BaseAlgorithm | None = None,
        window_size_sec: float = 60.0,
        overlap_percent: float = 75.0,
        drop_incomplete: bool = False,
    ):
        self.algorithm = algorithm
        self.window_size_sec = window_size_sec
        self.overlap_percent = overlap_percent
        self.drop_incomplete = drop_incomplete

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float) -> Self:  # type: ignore[override]
        """Run clones of the child algorithm on all windows of ``data``.

        Parameters
        ----------
        data : pd.DataFrame
            Data to window along the rows.
        sampling_rate_hz : float
            Sampling rate of ``data`` in Hz.

        Returns
        -------
        Self
            The instance with ``output_``, ``algorithms_`` and ``windows_``.

        Raises
        ------
        ValueError
            If no child is set, rate/window/overlap are invalid, or ``drop_incomplete`` leaves no window.
        """
        self._clear_results()
        if self.algorithm is None:
            raise ValueError("An algorithm is required")
        if (
            not np.isfinite(sampling_rate_hz)
            or sampling_rate_hz <= 0
            or not np.isfinite(self.window_size_sec)
            or self.window_size_sec <= 0
            or not 0 <= self.overlap_percent < 100
        ):
            raise ValueError("Require positive finite rate/window and 0 <= overlap_percent < 100")
        if 0 < self.overlap_percent <= 1:
            warnings.warn(
                f"overlap_percent={self.overlap_percent} is interpreted as percent, not as a fraction "
                "(use e.g. 50 for 50 %).",
                UserWarning,
                stacklevel=2,
            )
        size = int(self.window_size_sec * sampling_rate_hz)
        step = size - int(self.overlap_percent / 100 * size)
        if size < 1 or step < 1:
            raise ValueError("Window and step must each contain at least one sample")
        n = len(data)
        if self.drop_incomplete:
            if n < size:
                raise ValueError("Input contains no complete window")
            starts = range(0, n - size + 1, step)
        else:
            if n == 0:
                raise ValueError("Input contains no samples")
            starts = range(0, max(int(np.ceil((n - size) / step)), 0) * step + 1, step)
        results, executed, bounds = {}, {}, []
        for index, start in enumerate(starts):
            end = min(start + size, n)
            algo = self.algorithm.clone().apply(data=data.iloc[start:end].copy(), sampling_rate_hz=sampling_rate_hz)
            results[index] = algo.output_.copy()
            executed[index] = algo
            bounds.append((start, end))
        self.output_ = pd.concat(results, names=["window_index"])
        self.algorithms_ = executed
        self.windows_ = pd.DataFrame(bounds, columns=["start", "end"], index=pd.Index(results, name="window_index"))
        return self
