"""Sample-wise distances in the physical units of the supplied trajectory."""

import numpy as np
import pandas as pd
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import BaseAlgorithm
from empkins_macro.feature_extraction.postural_sway._helper import prepare_cop_data

__all__ = ["CopSamplewiseDistanceCalculation"]


class CopSamplewiseDistanceCalculation(BaseAlgorithm):
    """Euclidean distance between consecutive COP samples.

    Parameters
    ----------
    nan_policy : {"drop", "raise"}
        ``"drop"`` (legacy default) removes rows with NaN before the differences are taken, so the distance across
        a removed gap is the distance between the neighboring remaining samples. ``"raise"`` raises a ``ValueError``.

    Attributes
    ----------
    output_ : pd.DataFrame
        One column (``"xy"`` for two axes, otherwise the axis name) with the distance to the previous sample; the
        first sample has distance 0. The index is the index of the remaining samples.
    """

    nan_policy: str

    def __init__(self, *, nan_policy: str = "drop"):
        self.nan_policy = nan_policy

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float | None = None) -> Self:
        """Calculate the sample-wise distances.

        Parameters
        ----------
        data : pd.DataFrame
            One trajectory with ``x`` and/or ``y`` columns (or a single ``norm`` column); flat names such as
            ``cop_x`` and multi-index columns whose last level is the axis are accepted.
        sampling_rate_hz : float, optional
            Unused.

        Returns
        -------
        Self
            The instance with the distances in ``output_``.
        """
        self._clear_results()
        work = prepare_cop_data(data, nan_policy=self.nan_policy)
        axes = work.columns.get_level_values(-1)
        use = axes.isin(["x", "y"]) if axes.isin(["x", "y"]).any() else axes == "norm"
        work = work.loc[:, use]
        values = np.r_[0.0, np.linalg.norm(np.diff(work.to_numpy(), axis=0), axis=1)]
        label = "xy" if work.shape[1] == 2 else work.columns.get_level_values(-1)[0]
        if isinstance(work.columns, pd.MultiIndex):
            columns = pd.MultiIndex.from_tuples([(*work.columns[0][:-1], label)], names=work.columns.names)
        else:
            columns = pd.Index([label], name="axis")
        self.output_ = pd.DataFrame(values, index=work.index, columns=columns)
        return self
