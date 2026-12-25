"""Common output contract for frame-based algorithms."""

import pandas as pd
from tpcp import Algorithm
from typing_extensions import Self

__all__ = ["BaseAlgorithm"]


class _AlgorithmWithResults(Algorithm):
    """Result lifecycle shared by algorithms with different result roles (private).

    :class:`BaseAlgorithm` (``apply`` -> ``output_``) and the gait/TUG algorithms (own actions and result names) both
    derive from it, so that gait results are not forced into the COP ``apply`` contract.
    """

    def _clear_results(self) -> None:
        """Delete all result attributes (public names ending with an underscore) of earlier runs."""
        for name in tuple(vars(self)):
            if name.endswith("_") and not name.startswith("_"):
                delattr(self, name)


class BaseAlgorithm(_AlgorithmWithResults):
    """Base class for algorithms that turn a data frame into an ``output_`` data frame.

    Contract for subclasses:

    - implement :meth:`apply`, decorate it with :func:`tpcp.make_action_safe`, call :meth:`_clear_results` first (so
      neither stale results of an earlier run nor results of a failed run survive) and return ``self``;
    - store the main result in ``output_``; further result attributes (name ending in ``_``) are allowed and are
      cleared by :meth:`_clear_results` as well;
    - never modify constructor parameters; child algorithms are given as parameters and are cloned before use;
    - a subclass may require ``sampling_rate_hz`` (keyword-only, no default) if the result depends on time.

    Attributes
    ----------
    output_ : pd.DataFrame
        Result of the last successful call to :meth:`apply`.
    """

    _action_methods = ("apply",)

    output_: pd.DataFrame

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
