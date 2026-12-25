"""Common output contract for frame-based algorithms."""

import pandas as pd
from tpcp import Algorithm
from typing_extensions import Self

__all__ = ["BaseAlgorithm"]


class BaseAlgorithm(Algorithm):
    """Base class for algorithms that turn a data frame into an ``output_`` data frame.

    Subclasses implement :meth:`apply`, store their result in ``output_`` and return ``self``. Results of a previous
    run are removed at the start of every run (see :meth:`_clear_results`), so a failed run never leaves stale results
    behind. Constructor parameters are never modified.

    Attributes
    ----------
    output_ : pd.DataFrame
        Result of the last successful call to :meth:`apply`.
    """

    _action_methods = ("apply",)

    output_: pd.DataFrame

    def _clear_results(self) -> None:
        """Delete all result attributes (public names ending with an underscore) of earlier runs."""
        for name in tuple(vars(self)):
            if name.endswith("_") and not name.startswith("_"):
                delattr(self, name)

    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float | None = None) -> Self:
        """Apply the algorithm to ``data``.

        Parameters
        ----------
        data : pd.DataFrame
            Input data. Subclasses document the expected columns.
        sampling_rate_hz : float, optional
            Sampling rate of ``data`` in Hz. Only required by algorithms that depend on time.

        Returns
        -------
        Self
            The instance with the result stored in ``output_``.
        """
        raise NotImplementedError("Subclasses must implement the apply method.")
