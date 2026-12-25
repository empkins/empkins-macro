"""Zero crossings of COP axes, with an optional elapsed-time baseline."""

import pandas as pd
from tpcp import make_action_safe
from tsfresh.feature_extraction.feature_calculators import number_crossing_m
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import BaseAlgorithm
from empkins_macro.feature_extraction.postural_sway._helper import centered, prepare_cop_data

__all__ = ["CopPathZeroCrossings"]


class CopPathZeroCrossings(BaseAlgorithm):
    """Number of zero crossings of every COP axis.

    Parameters
    ----------
    reset_origin : bool
        Subtract the mean of the first ``window`` seconds of the data before counting.
    window : tuple of float
        Increasing pair of elapsed seconds (relative to the first sample) defining the baseline.
    nan_policy : {"drop", "raise"}
        Handling of NaN samples. Defaults to ``"raise"`` because dropping samples would distort the time axis of
        this new algorithm.

    Attributes
    ----------
    output_ : pd.DataFrame
        Column ``data`` indexed by ``feature`` (``"zero_crossings"``) and ``axis``.
    """

    reset_origin: bool
    window: tuple[float, float]
    nan_policy: str

    def __init__(self, reset_origin: bool = True, window: tuple[float, float] = (0.0, 1.0), nan_policy: str = "raise"):
        self.reset_origin = reset_origin
        self.window = window
        self.nan_policy = nan_policy

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float | None = None) -> Self:
        """Count the zero crossings.

        Parameters
        ----------
        data : pd.DataFrame
            COP data with unique ``x``/``y``/``norm`` axes.
        sampling_rate_hz : float, optional
            Used to compute the elapsed time of the baseline ``window`` for non-time indices (see
            :func:`centered`); without it numeric index values are read as seconds.

        Returns
        -------
        Self
            The instance with the counts in ``output_``.
        """
        self._clear_results()
        work = centered(
            prepare_cop_data(data, nan_policy=self.nan_policy), self.reset_origin, self.window, sampling_rate_hz
        )
        index = pd.MultiIndex.from_product(
            [["zero_crossings"], work.columns.get_level_values(-1)], names=["feature", "axis"]
        )
        counts = [number_crossing_m(work[c].to_numpy(), m=0) for c in work]
        self.output_ = pd.DataFrame({"data": counts}, index=index)
        return self
