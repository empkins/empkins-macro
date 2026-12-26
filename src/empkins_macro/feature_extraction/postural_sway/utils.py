"""Frame-preserving postural signal filters."""

import pandas as pd
from scipy.signal import butter, sosfiltfilt
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import BaseAlgorithm

__all__ = ["BaseFilter", "ButterworthFilter"]


class BaseFilter(BaseAlgorithm):
    """Base class for filters that return a frame with the columns and index of their input in ``output_``."""


class ButterworthFilter(BaseFilter):
    """Zero-phase Butterworth filter applied column-wise.

    Parameters
    ----------
    N : int
        Filter order.
    Wn : float or tuple of float
        Critical frequency or frequencies in Hz.
    btype : str
        Filter type, e.g. ``"low"``, ``"high"`` or ``"bandpass"``.
    fs : float
        Sampling rate in Hz used to design the filter. A ``sampling_rate_hz`` passed to :meth:`apply` takes
        precedence.

    Attributes
    ----------
    output_ : pd.DataFrame
        Filtered data with the index and columns of the input.
    """

    N: int
    Wn: float
    btype: str
    fs: float

    def __init__(self, *, N: int, Wn: float, btype: str, fs: float):  # noqa: N803
        self.N = N
        self.Wn = Wn
        self.btype = btype
        self.fs = fs

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float | None = None) -> Self:
        """Filter ``data`` along the time axis.

        Parameters
        ----------
        data : pd.DataFrame
            Finite data, one column per signal.
        sampling_rate_hz : float, optional
            Sampling rate in Hz. Defaults to ``fs``.

        Returns
        -------
        Self
            The instance with the filtered frame in ``output_``.
        """
        self._clear_results()
        rate = self.fs if sampling_rate_hz is None else sampling_rate_hz
        sos = butter(self.N, self.Wn, btype=self.btype, fs=rate, output="sos")
        self.output_ = pd.DataFrame(sosfiltfilt(sos, data, axis=0), columns=data.columns, index=data.index)
        return self
