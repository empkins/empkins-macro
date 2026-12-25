"""Legacy windowed COP distance sums using cloned child algorithms."""

import pandas as pd
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import BaseAlgorithm
from empkins_macro.feature_extraction.postural_sway._helper import prepare_cop_data
from empkins_macro.feature_extraction.postural_sway._sliding_window import SlidingWindowComputation
from empkins_macro.feature_extraction.postural_sway.cop_path._cop_samplewise_distance import (
    CopSamplewiseDistanceCalculation,
)

__all__ = ["CopDistanceCalculationSlidingWindow"]


class _DistanceSum(BaseAlgorithm):
    """Sum of the first column of a distance frame."""

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float | None = None) -> Self:
        self._clear_results()
        self.output_ = pd.DataFrame({"distance_sum": [data.iloc[:, 0].sum()]})
        return self


class CopDistanceCalculationSlidingWindow(BaseAlgorithm):
    """Sum of the sample-wise COP distances in sliding windows (legacy interface).

    The distances are calculated once for the whole recording and then summed per window, so the first sample of a
    window includes the step from the last sample of the previous window.

    Parameters
    ----------
    window_size_sec : int
        Window length in seconds.
    overlap_percent : float
        Window overlap in percent.
    prepro_algo : BaseFilter, optional
        Legacy parameter without effect on the result: as on main, the filter is applied but its output is discarded
        (known bug, deliberately kept for parity; it will be fixed separately).
    distance_algo : CopSamplewiseDistanceCalculation, optional
        Distance child (cloned for every run); defaults to ``CopSamplewiseDistanceCalculation()``.
    nan_policy : {"drop", "raise"}
        Handling of NaN samples (legacy default ``"drop"``).
    drop_incomplete : bool
        Legacy default ``False`` keeps the last, shorter window; ``True`` processes complete windows only.

    Attributes
    ----------
    output_ : pd.DataFrame
        Column ``distance_sum`` indexed by ``window_index``.
    distance_algo_ : BaseAlgorithm
        Executed clone of the distance child.
    window_algorithm_ : SlidingWindowComputation
        Executed window computation (window bounds in ``windows_``).
    feature_data_ : pd.DataFrame
        Legacy alias of ``output_``.
    """

    window_size_sec: int
    overlap_percent: float
    prepro_algo: BaseAlgorithm | None
    distance_algo: BaseAlgorithm | None
    nan_policy: str
    drop_incomplete: bool

    distance_algo_: BaseAlgorithm
    window_algorithm_: SlidingWindowComputation
    feature_data_: pd.DataFrame

    def __init__(
        self,
        *,
        window_size_sec: int = 60,
        overlap_percent: float = 75,
        prepro_algo: BaseAlgorithm | None = None,
        distance_algo: BaseAlgorithm | None = None,
        nan_policy: str = "drop",
        drop_incomplete: bool = False,
    ):
        self.window_size_sec = window_size_sec
        self.overlap_percent = overlap_percent
        self.prepro_algo = prepro_algo
        self.distance_algo = distance_algo
        self.nan_policy = nan_policy
        self.drop_incomplete = drop_incomplete

    @make_action_safe
    def apply(self, cop_data: pd.DataFrame, sampling_rate_hz: float) -> Self:  # type: ignore[override]
        """Calculate the windowed path length.

        Parameters
        ----------
        cop_data : pd.DataFrame
            One COP trajectory, see :class:`CopSamplewiseDistanceCalculation`.
        sampling_rate_hz : float
            Sampling rate in Hz.

        Returns
        -------
        Self
            The instance with the window sums in ``output_``.
        """
        self._clear_results()
        if self.prepro_algo is not None:
            # TODO(known bug, kept for parity with main): the filter is applied to the raw data but its result is
            # discarded, so ``prepro_algo`` has no effect on the output. To be fixed separately (with quantification).
            self.prepro_algo.clone().apply(data=cop_data)
        work = prepare_cop_data(cop_data, nan_policy=self.nan_policy)
        distance = (self.distance_algo or CopSamplewiseDistanceCalculation()).clone().apply(data=work)
        window = SlidingWindowComputation(
            algorithm=_DistanceSum(),
            window_size_sec=self.window_size_sec,
            overlap_percent=self.overlap_percent,
            drop_incomplete=self.drop_incomplete,
        ).apply(distance.output_, sampling_rate_hz=sampling_rate_hz)
        self.output_ = window.output_.droplevel(-1)
        self.distance_algo_ = distance
        self.window_algorithm_ = window
        self.feature_data_ = self.output_  # legacy name
        return self
