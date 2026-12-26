"""Length of a COP trajectory, with cloneable optional processing steps."""

import pandas as pd
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import BaseAlgorithm
from empkins_macro.feature_extraction.postural_sway._helper import prepare_cop_data
from empkins_macro.feature_extraction.postural_sway.cop_path._cop_samplewise_distance import (
    CopSamplewiseDistanceCalculation,
)

__all__ = ["CopPathLengthCalculation"]


class CopPathLengthCalculation(BaseAlgorithm):
    """Sum of the sample-wise COP distances.

    Parameters
    ----------
    prepro_algo : BaseFilter, optional
        Filter cloned and applied to the data before the distances are calculated; it receives the
        ``sampling_rate_hz`` given to ``apply``. Leading/trailing NaN rows are trimmed before filtering
        (``nan_policy="drop"``), NaN inside the recording raise a ``ValueError``. As child of
        :class:`~empkins_macro.feature_extraction.postural_sway.SlidingWindowComputation` the filter runs separately
        in every window; filter the whole recording beforehand to avoid filter edge effects in each window.
    distance_algo : CopSamplewiseDistanceCalculation, optional
        Distance child (cloned for every run); defaults to ``CopSamplewiseDistanceCalculation()``.
    nan_policy : {"drop", "raise"}
        Handling of NaN samples, see :func:`prepare_cop_data`.

    Attributes
    ----------
    output_ : pd.DataFrame
        Column ``data`` indexed by ``feature`` (``"path_length_mm"``) and ``axis``; the value has the unit of the input
        (millimeters for Zebris data).
    distance_algo_ : BaseAlgorithm
        The executed clone of the distance child.
    """

    prepro_algo: BaseAlgorithm | None
    distance_algo: BaseAlgorithm | None
    nan_policy: str

    distance_algo_: BaseAlgorithm

    def __init__(
        self,
        *,
        prepro_algo: BaseAlgorithm | None = None,
        distance_algo: BaseAlgorithm | None = None,
        nan_policy: str = "drop",
    ):
        self.prepro_algo = prepro_algo
        self.distance_algo = distance_algo
        self.nan_policy = nan_policy

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float | None = None) -> Self:
        """Calculate the COP path length.

        Parameters
        ----------
        data : pd.DataFrame
            One COP trajectory, see :class:`CopSamplewiseDistanceCalculation`.
        sampling_rate_hz : float, optional
            Passed to ``prepro_algo`` (otherwise its own ``fs`` is used).

        Returns
        -------
        Self
            The instance with the path length in ``output_``.
        """
        self._clear_results()
        work = prepare_cop_data(data, self.prepro_algo, nan_policy=self.nan_policy, sampling_rate_hz=sampling_rate_hz)
        executed = (self.distance_algo or CopSamplewiseDistanceCalculation()).clone().apply(data=work)
        total = executed.output_.sum()
        index = pd.MultiIndex.from_product(
            [["path_length_mm"], total.index.get_level_values(-1)], names=["feature", "axis"]
        )
        output = pd.DataFrame({"data": total.to_numpy()}, index=index)
        self.distance_algo_ = executed
        self.output_ = output
        return self
