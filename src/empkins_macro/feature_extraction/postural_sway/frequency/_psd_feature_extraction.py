"""Spectral summaries for nonnegative PSDs on a uniform frequency grid."""

import numpy as np
import pandas as pd
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import BaseAlgorithm

__all__ = ["PsdFeatureExtraction"]

_FEATURES = (
    "total_power",
    "mean_frequency",
    "median_frequency",
    "mode_frequency",
    "spectral_skewness",
    "bandwidth_95",
    "f25",
    "f50",
    "f75",
)


class PsdFeatureExtraction(BaseAlgorithm):
    """Scalar features of one or more power spectral densities.

    The PSD is a frame with the frequency in Hz as (uniform, increasing) index and one column per channel.

    Attributes
    ----------
    output_ : pd.DataFrame
        Column ``value`` indexed by ``channel`` and ``feature``.
    feature_data_ : pd.DataFrame
        Legacy name of ``output_``; for a single channel without the ``channel`` index level.
    """

    _action_methods = ("apply", "run")

    feature_data_: pd.DataFrame

    @staticmethod
    def _extract_features(frequency_hz: np.ndarray, psd: np.ndarray) -> dict[str, float]:
        freq, power = np.asarray(frequency_hz, dtype=float), np.asarray(psd, dtype=float)
        if (
            len(freq) < 2
            or not np.isfinite(freq).all()
            or (freq < 0).any()
            or not (np.diff(freq) > 0).all()
            or not np.allclose(np.diff(freq), np.diff(freq)[0])
        ):
            raise ValueError("PSD requires at least two nonnegative, uniformly spaced increasing frequencies")
        if not np.isfinite(power).all():
            # A PSD derived from NaN data has no defined features. Main returned 0.0 Hz for the quantile features and
            # silently dropped total_power/mean_frequency/spectral_skewness (via stack()); all nine are NaN here.
            return dict.fromkeys(_FEATURES, np.nan)
        if (power < 0).any():
            raise ValueError("PSD values must be nonnegative")
        step = freq[1] - freq[0]
        total = power.sum() * step
        cumulative = np.cumsum(power)

        def quantile(q: float) -> float:
            if total <= 0:
                return np.nan
            return float(freq[min(np.searchsorted(cumulative, q * cumulative[-1]), len(freq) - 1)])

        m2, m3 = np.sum(freq**2 * power) * step, np.sum(freq**3 * power) * step
        return {
            "total_power": total,
            "mean_frequency": np.sum(freq * power) * step / total if total > 0 else np.nan,
            "median_frequency": quantile(0.5),
            "mode_frequency": freq[np.argmax(power)] if total > 0 else np.nan,
            "spectral_skewness": m3 / m2**1.5 if m2 > 0 else np.nan,
            "bandwidth_95": quantile(0.975) - quantile(0.025),
            "f25": quantile(0.25),
            "f50": quantile(0.5),
            "f75": quantile(0.75),
        }

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float | None = None, label: str = "") -> Self:
        """Extract the spectral features of every column.

        Parameters
        ----------
        data : pd.DataFrame
            PSD with frequencies (Hz) as index and unique channel columns.
        sampling_rate_hz : float, optional
            Unused.
        label : str
            Optional prefix for the feature names.

        Returns
        -------
        Self
            The instance with the features in ``output_``.

        Raises
        ------
        ValueError
            If the data are not a frame with unique channels, the frequency grid is not uniform, or a PSD value is
            negative. A PSD containing NaN yields NaN for all nine features (main returned
            0.0 Hz placeholders and only six rows).
        """
        self._clear_results()
        if not isinstance(data, pd.DataFrame) or data.shape[1] == 0 or not data.columns.is_unique:
            raise ValueError("Expected a PSD DataFrame with unique channels")
        results = {}
        for channel in data:
            values = self._extract_features(data.index.to_numpy(), data[channel].to_numpy())
            results[channel] = pd.Series({f"{label}_{key}" if label else key: value for key, value in values.items()})
        self.output_ = pd.concat(results, names=["channel", "feature"]).to_frame("value")
        # legacy name: no channel level for a single PSD
        self.feature_data_ = self.output_.droplevel("channel") if data.shape[1] == 1 else self.output_
        return self

    def run(self, data: pd.DataFrame, label: str = "") -> Self:
        """Legacy name of :meth:`apply` (``label`` as second argument).

        Parameters
        ----------
        data : pd.DataFrame
            PSD with frequencies (Hz) as index.
        label : str
            Optional prefix for the feature names.

        Returns
        -------
        Self
            The instance with the features in ``output_`` and ``feature_data_``.
        """
        return self.apply(data, label=label)
