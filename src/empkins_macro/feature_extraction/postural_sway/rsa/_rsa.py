# Module for rotary spectral analysis (RSA) of postural cop data.
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import BaseAlgorithm
from empkins_macro.feature_extraction.postural_sway._helper import get_cop_axis, prepare_cop_data

__all__ = ["RotarySpectralAnalysis"]

_ZEBRIS_COLUMNS = (("cop", "both", "total", "x"), ("cop", "both", "total", "y"))


class RotarySpectralAnalysis(BaseAlgorithm):
    """Rotary Spectral Analysis (RSA) for postural COP data.

    Decomposes the x/y COP trajectory into a clockwise and a counterclockwise rotating component and estimates the
    power spectral density (PSD) of both. The defaults follow Agostini et al. (2013) [1]_: the mean and slow trends
    below 0.05 Hz are removed and the spectra are estimated with Welch's method (segments of 10 s, 50 % overlap). In
    contrast to the paper, the segments are weighted with a Hann window (the paper uses a Gaussian window of unknown
    width), and the band is limited to 10 Hz by a filter instead of downsampling to 20 Hz.

    The trajectory is treated as the complex signal ``x + 1j * y``. Its positive frequencies are the counterclockwise
    and its negative frequencies the clockwise component [2]_. The directions are defined in the coordinate system of
    the data: counterclockwise means from the positive x axis to the positive y axis. This is the direction seen from
    above if x points to the right and y to the front. If one axis is flipped, both directions are swapped.

    Parameters
    ----------
    bandpass_cutoff_hz : tuple of float, optional
        Cutoff frequencies of the zero-phase Butterworth band-pass in Hz; ``None`` skips this filter. The upper cutoff
        has to be below half the sampling rate.
    segment_length_sec : float, optional
        Length of the segments of Welch's method in seconds. Longer segments separate slow oscillations better, but
        fewer segments are averaged, so the spectra are noisier. The mean of the recording is removed before. Recordings
        that are shorter than one segment are analyzed as a single segment and a ``UserWarning`` is issued. ``None``
        computes the periodogram of the whole recording without window function and without removing the mean.
    frequency_step_hz : float
        Upper limit for the spacing of the frequencies in ``output_`` (only with ``segment_length_sec``). The segments
        are zero-padded accordingly, so that recordings with the same sampling rate have the same frequencies and
        features such as the median frequency are not limited to multiples of ``1 / segment_length_sec``. This does not
        improve the actual frequency resolution.
    lowpass_cutoff_hz : float, optional
        Cutoff of an additional Butterworth low-pass applied before the band-pass; ``None`` (default) skips it. Only
        required to reproduce old results, see Notes.
    filter_order : int
        Butterworth filter order.
    normalization : {"density", "legacy"}
        ``"density"`` returns the power per Hz. The sum of both spectra, integrated over the frequency, is the variance
        of x plus the variance of y (plus the squared means if ``segment_length_sec`` is ``None``). ``"legacy"``
        reproduces the historical scaling ``|W|**2 / T`` on the non-negative FFT bins, which depends on the sampling
        rate, and requires ``segment_length_sec=None``.
    nan_policy : {"propagate", "raise"}
        ``"propagate"`` lets NaN in the COP data result in a NaN spectrum; ``"raise"`` raises a ``ValueError``.

    Attributes
    ----------
    output_ : pd.DataFrame
        ``PSD_CW`` (clockwise) and ``PSD_CCW`` (counterclockwise) indexed by ``frequency_hz``.

    Notes
    -----
    With segments of 10 s, the two directions of very slow rotations cannot be separated completely: about 5 % of the
    power of a pure rotation at 0.1 Hz is assigned to the wrong direction (0.5 % at 0.15 Hz). For recordings of 60 s or
    less, edge effects of the filter add up to about 2 % at all frequencies.

    Earlier versions applied a 0.5 Hz low-pass followed by a 0.5-20 Hz band-pass. Together, they remove almost all of
    the sway: about 6 % of the power passes at 0.5 Hz and less than 0.1 % below 0.3 Hz and above 0.8 Hz. These
    results are reproduced by ``RotarySpectralAnalysis(lowpass_cutoff_hz=0.5, bandpass_cutoff_hz=(0.5, 20),
    segment_length_sec=None, normalization="legacy")``. They should not be used for new analyses.

    .. [1] Agostini, V., Chiaramello, E., & Knaflitz, M. (2013). Circular components in center of pressure signals.
       Motor Control, 17(4), 355-369. https://doi.org/10.1123/mcj.17.4.355
    .. [2] Gonella, J. (1972). A rotary-component method for analysing meteorological and oceanographic vector time
       series. Deep-Sea Research, 19(12), 833-846.
    """

    bandpass_cutoff_hz: tuple[float, float] | None
    segment_length_sec: float | None
    frequency_step_hz: float
    lowpass_cutoff_hz: float | None
    filter_order: int
    normalization: str
    nan_policy: str

    def __init__(
        self,
        *,
        bandpass_cutoff_hz: tuple[float, float] | None = (0.05, 10),
        segment_length_sec: float | None = 10.0,
        frequency_step_hz: float = 0.01,
        lowpass_cutoff_hz: float | None = None,
        filter_order: int = 4,
        normalization: str = "density",
        nan_policy: str = "propagate",
    ):
        self.bandpass_cutoff_hz = bandpass_cutoff_hz
        self.segment_length_sec = segment_length_sec
        self.frequency_step_hz = frequency_step_hz
        self.lowpass_cutoff_hz = lowpass_cutoff_hz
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
            ignored) or a frame with exactly one unique ``x`` and ``y`` column.
        sampling_rate_hz : float
            Sampling rate in Hz (finite and positive).

        Returns
        -------
        Self
            The instance with the spectra in ``output_``.

        Raises
        ------
        TypeError
            If ``data`` is not a data frame.
        ValueError
            If the rate or a parameter is invalid, a cutoff frequency is not below half the sampling rate, the x/y
            columns are missing, the recording is too short for the filter, or ``nan_policy="raise"`` and the data
            contain NaN.
        """
        self._clear_results()
        self._validate_parameters(sampling_rate_hz)
        cop_x, cop_y = self._select_axes(data)
        cop_x, cop_y = self._filter(cop_x, cop_y, sampling_rate_hz)
        if self.normalization == "legacy":
            self.output_ = _legacy_spectra(cop_x, cop_y, sampling_rate_hz)
        else:
            self.output_ = self._rotary_density(cop_x + 1j * cop_y, sampling_rate_hz)
        return self

    def _validate_parameters(self, sampling_rate_hz: float) -> None:
        if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be finite and positive")
        if self.nan_policy not in ("propagate", "raise"):
            raise ValueError("nan_policy must be 'propagate' or 'raise'")
        if self.normalization not in ("legacy", "density"):
            raise ValueError("normalization must be 'legacy' or 'density'")
        if self.normalization == "legacy" and self.segment_length_sec is not None:
            raise ValueError("normalization='legacy' requires segment_length_sec=None")
        for name in ("segment_length_sec", "frequency_step_hz"):
            value = getattr(self, name)
            if value is not None and not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and positive")
        for name in ("lowpass_cutoff_hz", "bandpass_cutoff_hz"):
            cutoff = getattr(self, name)
            if cutoff is not None and np.max(cutoff) >= sampling_rate_hz / 2:
                raise ValueError(
                    f"{name}={cutoff} must be below half the sampling rate ({sampling_rate_hz / 2} Hz); choose a lower "
                    "cutoff for this recording"
                )

    def _select_axes(self, data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")
        if all(col in data.columns for col in _ZEBRIS_COLUMNS):
            cop_x, cop_y = (data[col].to_numpy(dtype=float) for col in _ZEBRIS_COLUMNS)
        else:
            try:
                work = prepare_cop_data(data, nan_policy="raise" if self.nan_policy == "raise" else "keep")
            except ValueError as error:
                raise ValueError("Data must contain one 'x' and one 'y' sway column.") from error
            cop_x, cop_y = (get_cop_axis(work, axis).to_numpy(dtype=float) for axis in ("x", "y"))
        if self.nan_policy == "raise" and not (np.isfinite(cop_x).all() and np.isfinite(cop_y).all()):
            raise ValueError("COP data must be finite (nan_policy='raise')")
        if len(cop_x) < 2:
            raise ValueError("At least two samples are required")
        return cop_x, cop_y

    def _filter(self, x: np.ndarray, y: np.ndarray, sampling_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
        for cutoff, kind in ((self.lowpass_cutoff_hz, "low"), (self.bandpass_cutoff_hz, "bandpass")):
            if cutoff is None:
                continue
            sos = butter(self.filter_order, cutoff, kind, fs=sampling_rate_hz, output="sos")
            try:
                x, y = sosfiltfilt(sos, x), sosfiltfilt(sos, y)
            except ValueError as error:
                if "padlen" in str(error):
                    raise ValueError(f"The data ({len(x)} samples) are too short for the {kind} filter.") from error
                raise
        return x, y

    def _rotary_density(self, z: np.ndarray, sampling_rate_hz: float) -> pd.DataFrame:
        """Return the one-sided density of both rotating components of the complex trajectory ``z``."""
        if self.segment_length_sec is None:
            window, n_segment = "boxcar", len(z)
            n_fft = n_segment
        else:
            # Only the mean of the whole recording is removed. Removing the mean of every segment (default of scipy)
            # would distort the spectrum up to about twice the inverse segment length, i.e. in the main frequency range
            # of sway.
            z = z - z.mean()
            window = "hann"
            n_segment = max(round(self.segment_length_sec * sampling_rate_hz), 2)
            if len(z) < n_segment:
                warnings.warn(
                    f"The recording ({len(z) / sampling_rate_hz:.1f} s) is shorter than segment_length_sec "
                    f"({self.segment_length_sec} s) and is analyzed as a single segment.",
                    UserWarning,
                    stacklevel=5,
                )
            # independent of the length of the recording, so that all recordings have the same frequencies
            n_fft = max(n_segment, int(np.ceil(round(sampling_rate_hz / self.frequency_step_hz, 6))))
            n_segment = min(n_segment, len(z))
        _, psd = welch(
            z,
            fs=sampling_rate_hz,
            window=window,
            nperseg=n_segment,
            noverlap=n_segment // 2,
            nfft=n_fft,
            detrend=False,
            return_onesided=False,
            scaling="density",
        )
        bins = np.arange(n_fft // 2 + 1)
        ccw, cw = psd[bins], psd[-bins]
        # 0 Hz and (for an even length) the Nyquist frequency have no direction: half of their power for each component
        undirected = (2 * bins) % n_fft == 0
        ccw, cw = np.where(undirected, ccw / 2, ccw), np.where(undirected, cw / 2, cw)
        return pd.DataFrame(
            {"PSD_CW": cw, "PSD_CCW": ccw}, index=pd.Index(bins * sampling_rate_hz / n_fft, name="frequency_hz")
        )


def _legacy_spectra(x: np.ndarray, y: np.ndarray, sampling_rate_hz: float) -> pd.DataFrame:
    """Return the rotary spectra with the scaling of earlier versions."""
    freqs = np.fft.fftfreq(len(x), d=1 / sampling_rate_hz)
    mask = freqs >= 0
    duration = len(x) / sampling_rate_hz
    fft_x, fft_y = np.fft.fft(x)[mask], np.fft.fft(y)[mask]
    return pd.DataFrame(
        {
            "PSD_CW": np.abs(0.5 * (fft_x - 1j * fft_y)) ** 2 / duration,
            "PSD_CCW": np.abs(0.5 * (fft_x + 1j * fft_y)) ** 2 / duration,
        },
        index=pd.Index(freqs[mask], name="frequency_hz"),
    )
