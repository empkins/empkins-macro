# Module for rotary spectral analysis (RSA) of postural cop data.
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import BaseAlgorithm
from empkins_macro.feature_extraction.postural_sway._helper import get_cop_axis, prepare_cop_data

__all__ = ["RotarySpectralAnalysis"]

_LEGACY_COLUMNS = (("cop", "both", "total", "x"), ("cop", "both", "total", "y"))


class RotarySpectralAnalysis(BaseAlgorithm):
    """Rotary Spectral Analysis (RSA) for postural COP data.

    Calculates the power spectral density of the clockwise (``PSD_CW``) and counterclockwise (``PSD_CCW``)
    rotary components of the x/y COP trajectory.

    Parameters
    ----------
    lowpass_cutoff_hz : float, optional
        Cutoff of the first (low-pass) Butterworth filter in Hz; ``None`` skips this filter. Legacy default 0.5.
    bandpass_cutoff_hz : tuple of float, optional
        Band-pass cutoffs in Hz applied after the low-pass; ``None`` skips this filter. Legacy default (0.5, 20).
        The legacy filter cascade is kept unchanged.
    filter_order : int
        Butterworth filter order.
    normalization : {"legacy", "density"}
        ``"legacy"`` (default) reproduces the historical scaling ``|W|**2 / T`` on the non-negative FFT bins.
        ``"density"`` returns a one-sided power spectral density (power per Hz) whose integral equals the signal
        variance plus squared mean (Parseval).
    nan_policy : {"propagate", "raise"}
        ``"propagate"`` (legacy default) lets NaN in the COP data result in a NaN spectrum; ``"raise"`` raises a
        ``ValueError``.

    Attributes
    ----------
    output_ : pd.DataFrame
        ``PSD_CW`` and ``PSD_CCW`` indexed by ``frequency_hz``.
    rsa_data_ : pd.DataFrame
        Legacy alias of ``output_``.
    """

    _action_methods = ("run", "apply")

    lowpass_cutoff_hz: float | None
    bandpass_cutoff_hz: tuple[float, float] | None
    filter_order: int
    normalization: str
    nan_policy: str

    rsa_data_: pd.DataFrame

    def __init__(
        self,
        lowpass_cutoff_hz: float | None = 0.5,
        bandpass_cutoff_hz: tuple[float, float] | None = (0.5, 20),
        filter_order: int = 4,
        normalization: str = "legacy",
        nan_policy: str = "propagate",
    ):
        self.lowpass_cutoff_hz = lowpass_cutoff_hz
        self.bandpass_cutoff_hz = bandpass_cutoff_hz
        self.filter_order = filter_order
        self.normalization = normalization
        self.nan_policy = nan_policy

    @make_action_safe
    def apply(self, data: pd.DataFrame, *, sampling_rate_hz: float) -> Self:  # type: ignore[override]
        """Run RSA on the x/y COP data.

        Parameters
        ----------
        data : pd.DataFrame
            Either the Zebris frame with the columns ``("cop", "both", "total", "x"/"y")`` (further columns are
            ignored, legacy column selector) or a frame with exactly one unique ``x`` and ``y`` column.
        sampling_rate_hz : float
            Sampling rate in Hz (finite and positive).

        Returns
        -------
        Self
            The instance with the spectra in ``output_`` and ``rsa_data_``.

        Raises
        ------
        TypeError
            If ``data`` is not a data frame.
        ValueError
            If the rate or an option is invalid, the x/y columns are missing, or ``nan_policy="raise"`` and the
            data contain NaN.
        """
        self._clear_results()
        if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be finite and positive")
        if self.nan_policy not in ("propagate", "raise"):
            raise ValueError("nan_policy must be 'propagate' or 'raise'")
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")
        if all(col in data.columns for col in _LEGACY_COLUMNS):
            cop_x, cop_y = (data[col].to_numpy(dtype=float) for col in _LEGACY_COLUMNS)
        else:
            try:
                work = prepare_cop_data(data, nan_policy="raise" if self.nan_policy == "raise" else "keep")
            except ValueError as error:
                raise ValueError("Data must contain one 'x' and one 'y' sway column.") from error
            cop_x, cop_y = (get_cop_axis(work, axis).to_numpy() for axis in ("x", "y"))
        if self.nan_policy == "raise" and not (np.isfinite(cop_x).all() and np.isfinite(cop_y).all()):
            raise ValueError("COP data must be finite (nan_policy='raise')")
        output = self._calc_power_spectral_density(
            cop_x,
            cop_y,
            sampling_rate_hz,
            self.lowpass_cutoff_hz,
            self.bandpass_cutoff_hz,
            self.filter_order,
            self.normalization,
        )
        self.output_ = output
        self.rsa_data_ = output
        return self

    def run(self, data: pd.DataFrame, sampling_rate_hz: float) -> Self:
        """Legacy name of :meth:`apply`.

        Parameters
        ----------
        data : pd.DataFrame
            See :meth:`apply`.
        sampling_rate_hz : float
            Sampling rate in Hz.

        Returns
        -------
        Self
            The instance with the spectra in ``output_`` and ``rsa_data_``.
        """
        return self.apply(data, sampling_rate_hz=sampling_rate_hz)

    @staticmethod
    def _calc_power_spectral_density(
        x: np.ndarray,
        y: np.ndarray,
        fsamp: float,
        lowpass_cutoff,
        bandpass_cutoff,
        filter_order,
        normalization="legacy",
    ) -> pd.DataFrame:
        """Calculate the power spectral density (PSD) of x and y data using rotary spectral analysis.

        Parameters
        ----------
        x : np.ndarray
            The x component of the postural sway data.
        y : np.ndarray
            The y component of the postural sway data.
        fsamp : float
            Sampling frequency of the input data.
        lowpass_cutoff : float or None
            Cutoff frequency for low-pass filter in Hz; ``None`` skips the filter.
        bandpass_cutoff : tuple or None
            Cutoff frequencies for band-pass filter in Hz (low, high); ``None`` skips the filter.
        filter_order : int
            Order of the Butterworth filter to be applied.
        normalization : {"legacy", "density"}
            Scaling of the spectrum, see :class:`RotarySpectralAnalysis`.

        Returns
        -------
        pd.DataFrame
            DataFrame containing the frequency (index), PSD for clockwise (cw) and counterclockwise (cc)
        """
        t = len(x) / fsamp

        if normalization not in ("legacy", "density"):
            raise ValueError("normalization must be 'legacy' or 'density'")
        for cutoff, kind in ((lowpass_cutoff, "low"), (bandpass_cutoff, "bandpass")):
            if cutoff is not None:
                sos = butter(filter_order, cutoff, kind, fs=fsamp, output="sos")
                x, y = sosfiltfilt(sos, x), sosfiltfilt(sos, y)
        if normalization == "density":
            n = len(x)
            if n < 2:
                raise ValueError("At least two samples are required")
            fx, fy = np.fft.rfft(x), np.fft.rfft(y)
            scale = np.full(len(fx), 4.0 / (fsamp * n))
            scale[0] *= 0.5
            if n % 2 == 0:
                scale[-1] *= 0.5
            return pd.DataFrame(
                {"PSD_CW": abs(0.5 * (fx - 1j * fy)) ** 2 * scale, "PSD_CCW": abs(0.5 * (fx + 1j * fy)) ** 2 * scale},
                index=pd.Index(np.fft.rfftfreq(n, 1 / fsamp), name="frequency_hz"),
            )

        freqs = np.fft.fftfreq(len(x), d=1 / fsamp)
        pos_mask = freqs >= 0
        freqs_pos = freqs[pos_mask]

        x = np.fft.fft(x)
        y = np.fft.fft(y)
        w_plus = 0.5 * (x - 1j * y)
        w_minus = 0.5 * (x + 1j * y)

        psd_cw = (np.abs(w_plus[pos_mask]) ** 2) / t
        psd_ccw = (np.abs(w_minus[pos_mask]) ** 2) / t

        # TODO: Consider applying a smoothing filter to the PSDs if needed.
        """
        kernel_size = min(60, len(psd_plus))
        kernel = np.ones(kernel_size) / kernel_size
        psd_plus = np.convolve(psd_plus, kernel, mode='same')
        psd_minus = np.convolve(psd_minus, kernel, mode='same')
        """
        data = pd.DataFrame({"frequency_hz": freqs_pos, "PSD_CW": psd_cw, "PSD_CCW": psd_ccw}).set_index("frequency_hz")
        return data
