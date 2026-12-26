"""Legacy name of the sample-wise COP distance algorithm."""

import pandas as pd
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction.postural_sway.cop_path._cop_samplewise_distance import (
    CopSamplewiseDistanceCalculation,
)

__all__ = ["CopDistanceCalculation"]


class CopDistanceCalculation(CopSamplewiseDistanceCalculation):
    """Legacy shim of :class:`CopSamplewiseDistanceCalculation` with the historical ``feature_data_`` table.

    Deprecated: use :class:`CopSamplewiseDistanceCalculation` and ``output_``.

    Attributes
    ----------
    feature_data_ : pd.DataFrame
        Distances in column ``"distance"``.
    """

    feature_data_: pd.DataFrame

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float | None = None) -> Self:
        """Calculate the distances and additionally provide the legacy ``feature_data_`` frame.

        Parameters
        ----------
        data : pd.DataFrame
            See :meth:`CopSamplewiseDistanceCalculation.apply`.
        sampling_rate_hz : float, optional
            Unused.

        Returns
        -------
        Self
            The instance with ``output_`` and ``feature_data_`` (one column ``"distance"``).
        """
        super().apply(data, sampling_rate_hz=sampling_rate_hz)
        self.feature_data_ = pd.DataFrame(self.output_.to_numpy(), columns=["distance"], index=self.output_.index)
        return self
