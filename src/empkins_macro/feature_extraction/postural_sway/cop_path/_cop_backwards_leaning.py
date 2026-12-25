"""Durations of forward/backward sagittal COP excursions."""

import numpy as np
import pandas as pd
from biopsykit.utils.array_handling import bool_array_to_start_end_array
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import BaseAlgorithm
from empkins_macro.feature_extraction.body_posture_expert._utils import compute_params_from_start_end_time_array
from empkins_macro.feature_extraction.postural_sway._helper import centered, prepare_cop_data

__all__ = ["CopBackwardsLeaning"]


class CopBackwardsLeaning(BaseAlgorithm):
    """Count, ratio and duration of backward (negative) and forward sagittal COP excursions.

    Parameters
    ----------
    reset_origin : bool
        Subtract the mean of the first ``window`` seconds before classifying samples.
    window : tuple of float
        Increasing pair of elapsed seconds defining the baseline.
    nan_policy : {"drop", "raise"}
        Handling of NaN samples. Defaults to ``"raise"`` because durations are derived from sample counts.

    Attributes
    ----------
    output_ : pd.DataFrame
        Column ``data`` with index levels ``direction`` (``backward``/``forward``) and ``feature``.
    """

    reset_origin: bool
    window: tuple[float, float]
    nan_policy: str

    def __init__(self, reset_origin: bool = True, window: tuple[float, float] = (0.0, 1.0), nan_policy: str = "raise"):
        self.reset_origin = reset_origin
        self.window = window
        self.nan_policy = nan_policy

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float) -> Self:  # type: ignore[override]
        """Quantify backward and forward excursions.

        Parameters
        ----------
        data : pd.DataFrame
            Exactly one sagittal COP axis.
        sampling_rate_hz : float
            Sampling rate in Hz (finite and positive); also defines the elapsed time of the baseline ``window`` for
            non-time indices (see :func:`centered`).

        Returns
        -------
        Self
            The instance with the durations in ``output_``.
        """
        self._clear_results()
        work = centered(
            prepare_cop_data(data, nan_policy=self.nan_policy), self.reset_origin, self.window, sampling_rate_hz
        )
        if work.shape[1] != 1:
            raise ValueError("Select exactly one sagittal COP axis")
        if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be finite and positive")
        backward = work.iloc[:, 0].to_numpy() < 0
        results = {}
        for direction, mask in (("backward", backward), ("forward", ~backward)):
            bounds = bool_array_to_start_end_array(mask)
            intervals = pd.DataFrame(bounds, columns=["start", "end"]) / sampling_rate_hz
            results[direction] = compute_params_from_start_end_time_array(intervals, work, sampling_rate_hz)
        self.output_ = pd.concat(results, names=["direction", "feature"]).to_frame("data")
        return self
