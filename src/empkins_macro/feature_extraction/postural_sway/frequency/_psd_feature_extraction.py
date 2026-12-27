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

    The PSD is a frame with the frequency in Hz as (uniform, increasing) index and one column per channel. For the
    features except ``total_power`` and ``mode_frequency``, the PSD is treated as the distribution of the power over the
    frequency.

    Attributes
    ----------
    output_ : pd.DataFrame
        Column ``data`` indexed by ``channel`` and ``feature``.

    Notes
    -----
    Features of every channel (with the PSD in ``unit**2/Hz``):

    - ``total_power`` (``unit**2``): integral of the PSD.
    - ``mean_frequency`` (Hz): mean of the frequencies weighted by the PSD.
    - ``median_frequency`` and ``f50`` (Hz): 50 % of the power is below this frequency (identical values).
    - ``f25``, ``f75`` (Hz): 25 % and 75 % of the power are below this frequency.
    - ``mode_frequency`` (Hz): frequency with the largest PSD value.
    - ``bandwidth_95`` (Hz): distance between the frequencies below which 2.5 % and 97.5 % of the power lie.
    - ``spectral_skewness`` (no unit): standardized skewness, i.e. the third central moment divided by the second central
      moment to the power of 1.5. It does not depend on the total power. It is 0 for a symmetric spectrum and positive if
      the spectrum has a longer tail towards high frequencies. NaN if all power is at one frequency.

    If a PSD contains NaN, all features are NaN. If it is 0 everywhere, ``total_power`` is 0 and all others are NaN.
    """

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
            # A PSD derived from NaN data has no defined features. Never return 0.0 Hz for the quantile features.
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

        mean = np.sum(freq * power) * step / total if total > 0 else np.nan
        # a spectrum with a single frequency has no spread and therefore no defined skewness
        skewness = np.nan
        if np.count_nonzero(power) > 1:
            m2, m3 = (np.sum((freq - mean) ** order * power) * step / total for order in (2, 3))
            skewness = m3 / m2**1.5
        return {
            "total_power": total,
            "mean_frequency": mean,
            "median_frequency": quantile(0.5),
            "mode_frequency": freq[np.argmax(power)] if total > 0 else np.nan,
            "spectral_skewness": skewness,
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
            negative.
        """
        self._clear_results()
        if not isinstance(data, pd.DataFrame) or data.shape[1] == 0 or not data.columns.is_unique:
            raise ValueError("Expected a PSD DataFrame with unique channels")
        results = {}
        for channel in data:
            values = self._extract_features(data.index.to_numpy(), data[channel].to_numpy())
            results[channel] = pd.Series({f"{label}_{key}" if label else key: value for key, value in values.items()})
        self.output_ = pd.concat(results, names=["channel", "feature"]).to_frame("data")
        return self
