"""Legacy name of the COP path-length algorithm."""

import pandas as pd
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction.postural_sway.cop_path._cop_path_length import CopPathLengthCalculation

__all__ = ["CopLengthCalculation"]


class CopLengthCalculation(CopPathLengthCalculation):
    """Legacy shim of :class:`CopPathLengthCalculation` with the historical ``feature_data_`` table.

    Deprecated: use :class:`CopPathLengthCalculation` and ``output_``.

    Attributes
    ----------
    feature_data_ : pd.DataFrame
        Path length in column ``"path_length"``.
    """

    feature_data_: pd.DataFrame

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float | None = None) -> Self:
        """Calculate the path length and additionally provide the legacy ``feature_data_`` frame.

        Parameters
        ----------
        data : pd.DataFrame
            See :meth:`CopPathLengthCalculation.apply`.
        sampling_rate_hz : float, optional
            Unused.

        Returns
        -------
        Self
            The instance with ``output_`` and ``feature_data_`` (one row, column ``"path_length"``).
        """
        super().apply(data, sampling_rate_hz=sampling_rate_hz)
        self.feature_data_ = pd.DataFrame({"path_length": [float(self.output_.to_numpy().sum())]})
        return self
