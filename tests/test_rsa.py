"""Rotary spectral analysis and spectral skewness on signals with known results."""

import warnings

import numpy as np
import pandas as pd
import pytest

from empkins_macro.feature_extraction.postural_sway import SlidingWindowComputation
from empkins_macro.feature_extraction.postural_sway.frequency import PsdFeatureExtraction
from empkins_macro.feature_extraction.postural_sway.rsa import RotarySpectralAnalysis

RATE = 100.0


def _cop(z: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"x": z.real, "y": z.imag})


def _time(duration_sec: float = 60.0, rate: float = RATE) -> np.ndarray:
    return np.arange(round(duration_sec * rate)) / rate


def _power(psd: pd.DataFrame) -> pd.Series:
    """Integral of the PSD over the frequency."""
    return psd.sum() * (psd.index[1] - psd.index[0])


def _noise(duration_sec: float = 60.0, seed: int = 0) -> np.ndarray:
    n = round(duration_sec * RATE)
    rng = np.random.default_rng(seed)
    return rng.normal(size=n) + 1j * rng.normal(size=n)


def _skewness(psd, frequency) -> float:
    data = pd.DataFrame({"psd": psd}, index=pd.Index(frequency, name="frequency_hz"))
    return PsdFeatureExtraction().apply(data).output_.loc[("psd", "spectral_skewness"), "data"]


@pytest.mark.parametrize("frequency", [0.15, 0.3, 1.0, 5.0])
@pytest.mark.parametrize(("sign", "component", "other"), [(1, "PSD_CCW", "PSD_CW"), (-1, "PSD_CW", "PSD_CCW")])
def test_circle_has_only_one_component_at_its_frequency(frequency, sign, component, other):
    # x = 2 cos, y = +-2 sin: from the positive x axis to the positive (negative) y axis; var(x) + var(y) = 4
    cop = _cop(2 * np.exp(sign * 2j * np.pi * frequency * _time(300)))
    psd = RotarySpectralAnalysis().apply(cop, sampling_rate_hz=RATE).output_
    power = _power(psd)
    assert psd[component].idxmax() == pytest.approx(frequency, abs=0.005)
    assert power[component] == pytest.approx(4.0, rel=0.02)
    assert power[other] < 0.01 * power[component]


def test_straight_line_has_two_equal_components():
    line = (3 + 1j) * np.sin(2 * np.pi * 0.5 * _time())
    power = _power(RotarySpectralAnalysis().apply(_cop(line), sampling_rate_hz=RATE).output_)
    assert power["PSD_CW"] == pytest.approx(power["PSD_CCW"], rel=1e-3)
    assert power.sum() == pytest.approx(5.0, rel=0.02)


def test_flipping_one_axis_swaps_the_directions():
    cop = _cop(_noise() + np.exp(2j * np.pi * 0.4 * _time()))
    psd = RotarySpectralAnalysis().apply(cop, sampling_rate_hz=RATE).output_
    flipped = RotarySpectralAnalysis().apply(cop.assign(y=-cop["y"]), sampling_rate_hz=RATE).output_
    np.testing.assert_allclose(flipped["PSD_CW"], psd["PSD_CCW"], rtol=1e-7, atol=1e-15)
    np.testing.assert_allclose(flipped["PSD_CCW"], psd["PSD_CW"], rtol=1e-7, atol=1e-15)


@pytest.mark.parametrize("frequency", [0.05, 0.1, 0.15, 0.2])
def test_low_frequencies_are_not_distorted_by_the_segments(frequency):
    """Removing the mean of every 10 s segment would change the power by -64 % (0.06 Hz) to +20 % (0.15 Hz)."""
    cop = _cop(np.exp(2j * np.pi * frequency * _time(300)))
    psd = RotarySpectralAnalysis(bandpass_cutoff_hz=None).apply(cop, sampling_rate_hz=RATE).output_
    assert _power(psd).sum() == pytest.approx(1.0, rel=0.01)


def test_slow_and_fast_sway_is_kept_and_drift_is_removed():
    """The former filters removed more than 99.9 % of the sway at 0.2 Hz and 1 Hz."""
    t = _time(120)
    for frequency in (0.2, 1.0):
        psd = RotarySpectralAnalysis().apply(_cop(np.exp(2j * np.pi * frequency * t)), sampling_rate_hz=RATE).output_
        assert _power(psd)["PSD_CCW"] == pytest.approx(1.0, rel=0.05)
    for drift in (100 + 50j + 0 * t, 10 * np.exp(2j * np.pi * 0.005 * t)):
        assert _power(RotarySpectralAnalysis().apply(_cop(drift), sampling_rate_hz=RATE).output_).sum() < 0.05


@pytest.mark.parametrize("n", [6000, 5999])
@pytest.mark.parametrize("segment_length_sec", [None, 60.0])
def test_total_power_equals_the_variance(n, segment_length_sec):
    z = _noise()[:n]
    z -= z.mean()
    algo = RotarySpectralAnalysis(bandpass_cutoff_hz=None, segment_length_sec=segment_length_sec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        power = _power(algo.apply(_cop(z), sampling_rate_hz=RATE).output_).sum()
    # exact without window function
    assert power == pytest.approx(np.mean(np.abs(z) ** 2), rel=1e-10 if segment_length_sec is None else 0.05)


def test_density_does_not_depend_on_duration_or_sampling_rate():
    t = _time(120)
    z = sum(np.exp(2j * np.pi * f * t + 1j * f**2) for f in (0.25, 0.5, -0.8, 1.3))
    algo = RotarySpectralAnalysis(bandpass_cutoff_hz=None)
    for part, rate in ((z, RATE), (z[:6000], RATE), (z[::2], RATE / 2)):
        power = _power(algo.apply(_cop(part), sampling_rate_hz=rate).output_)
        assert power["PSD_CW"] == pytest.approx(1.0, rel=0.01)
        assert power["PSD_CCW"] == pytest.approx(3.0, rel=0.01)


def test_frequencies_are_the_same_for_all_recordings():
    index = RotarySpectralAnalysis().apply(_cop(_noise(60)), sampling_rate_hz=RATE).output_.index
    np.testing.assert_allclose(index, np.arange(5001) / 100, atol=1e-12)
    pd.testing.assert_index_equal(
        RotarySpectralAnalysis().apply(_cop(_noise(83.21)), sampling_rate_hz=RATE).output_.index, index
    )
    with pytest.warns(UserWarning, match="shorter than segment_length_sec") as record:
        short = RotarySpectralAnalysis().apply(_cop(_noise(6)), sampling_rate_hz=RATE).output_
    assert record[0].filename == __file__
    pd.testing.assert_index_equal(short.index, index)


def test_averaging_segments_reduces_the_variance():
    """White noise has a flat spectrum; the relative standard deviation of a periodogram is 1."""
    spread = {}
    for segment_length_sec in (None, 10.0):
        algo = RotarySpectralAnalysis(bandpass_cutoff_hz=None, segment_length_sec=segment_length_sec)
        psd = algo.apply(_cop(_noise(300)), sampling_rate_hz=RATE).output_["PSD_CW"].loc[1:40]
        spread[segment_length_sec] = psd.std() / psd.mean()
    assert spread[None] == pytest.approx(1.0, abs=0.05)
    assert spread[10.0] < 0.25


def test_rsa_as_child_of_a_sliding_window():
    algo = SlidingWindowComputation(algorithm=RotarySpectralAnalysis(), window_size_sec=30, overlap_percent=50)
    t = _time(60)
    # clockwise in the first and counterclockwise in the second half
    z = np.exp(2j * np.pi * 0.5 * np.where(t < 30, -t, t))
    out = algo.set_params(drop_incomplete=True).apply(_cop(z), sampling_rate_hz=RATE).output_
    first, last = (_power(out.loc[window]) for window in (0, 2))
    assert first["PSD_CW"] > 20 * first["PSD_CCW"]
    assert last["PSD_CCW"] > 20 * last["PSD_CW"]


def test_features_of_synthetic_sway_before_and_after():
    """Example of the changelog: three known rotations; the former settings miss almost all of the power."""
    t = _time(120)
    # counterclockwise: 16 mm^2 at 0.2 Hz and 1 mm^2 at 1 Hz; clockwise: 4 mm^2 at 0.4 Hz
    z = 4 * np.exp(2j * np.pi * 0.2 * t) + np.exp(2j * np.pi * t) + 2 * np.exp(-2j * np.pi * 0.4 * t)
    legacy = {
        "lowpass_cutoff_hz": 0.5,
        "bandpass_cutoff_hz": (0.5, 20),
        "segment_length_sec": None,
        "normalization": "legacy",
    }
    features = {}
    for name, params in (("before", legacy), ("after", {})):
        psd = RotarySpectralAnalysis(**params).apply(_cop(z), sampling_rate_hz=RATE).output_
        features[name] = PsdFeatureExtraction().apply(psd).output_["data"]
    after, before = features["after"], features["before"]
    # about 3 % too high because of edge effects of the filter
    assert after["PSD_CCW", "total_power"] == pytest.approx(17.0, rel=0.04)
    assert after["PSD_CW", "total_power"] == pytest.approx(4.0, rel=0.04)
    assert after["PSD_CCW", "mean_frequency"] == pytest.approx((16 * 0.2 + 1.0) / 17, rel=0.03)
    assert after["PSD_CCW", "median_frequency"] == pytest.approx(0.2, abs=0.011)
    assert after["PSD_CW", "median_frequency"] == pytest.approx(0.4, abs=0.011)
    assert after["PSD_CCW", "spectral_skewness"] == pytest.approx(3.29, abs=0.01)
    assert after["PSD_CW", "spectral_skewness"] == pytest.approx(-1.91, abs=0.01)
    # the former scaling is RATE**2 / 4 times the density
    power_before = before.xs("total_power", level="feature") / (RATE**2 / 4)
    assert power_before["PSD_CCW"] < 0.0001 * 17
    assert power_before["PSD_CW"] < 0.02 * 4


@pytest.mark.parametrize(
    ("params", "rate", "match"),
    [
        ({}, 20.0, "bandpass_cutoff_hz=.* must be below half the sampling rate"),
        ({"lowpass_cutoff_hz": 60.0}, RATE, "lowpass_cutoff_hz=.* must be below half the sampling rate"),
        ({"segment_length_sec": 0}, RATE, "segment_length_sec must be finite and positive"),
        ({"frequency_step_hz": np.nan}, RATE, "frequency_step_hz must be finite and positive"),
        ({"normalization": "legacy"}, RATE, "requires segment_length_sec=None"),
        ({"normalization": "power"}, RATE, "normalization must be"),
        ({"nan_policy": "drop"}, RATE, "nan_policy must be"),
    ],
)
def test_invalid_parameters_raise(params, rate, match):
    with pytest.raises(ValueError, match=match):
        RotarySpectralAnalysis(**params).apply(_cop(_noise(20)), sampling_rate_hz=rate)


def test_too_short_data_raise_and_nan_propagates():
    with pytest.raises(ValueError, match="too short for the bandpass filter"):
        RotarySpectralAnalysis().apply(_cop(_noise(0.1)), sampling_rate_hz=RATE)
    with pytest.raises(ValueError, match="At least two samples"):
        RotarySpectralAnalysis(bandpass_cutoff_hz=None).apply(_cop(_noise(0.01)), sampling_rate_hz=RATE)
    cop = _cop(_noise(20))
    cop.iloc[700, 0] = np.nan
    assert RotarySpectralAnalysis().apply(cop, sampling_rate_hz=RATE).output_.isna().all().all()


def test_skewness_is_zero_for_symmetric_and_signed_for_skewed_spectra():
    frequency = np.linspace(0, 20, 2001)
    assert _skewness(np.exp(-((frequency - 10) ** 2) / 2), frequency) == pytest.approx(0, abs=1e-10)
    # gamma distribution with shape 2: skewness 2 / sqrt(2)
    right = frequency * np.exp(-frequency)
    assert _skewness(right, frequency) == pytest.approx(np.sqrt(2), rel=1e-3)
    assert _skewness(right[::-1], frequency) == pytest.approx(-np.sqrt(2), rel=1e-3)


def test_skewness_does_not_depend_on_unit_or_frequency_offset():
    frequency = np.linspace(0, 20, 2001)
    psd = frequency * np.exp(-frequency)
    # COP in mm instead of cm: 100 times the power
    assert _skewness(100 * psd, frequency) == pytest.approx(_skewness(psd, frequency), rel=1e-12)
    assert _skewness(psd, frequency + 3) == pytest.approx(_skewness(psd, frequency), rel=1e-9)


def test_skewness_is_nan_if_all_power_is_at_one_frequency():
    psd = np.zeros(100)
    psd[30] = 2.0
    assert np.isnan(_skewness(psd, np.arange(100) / 10))
