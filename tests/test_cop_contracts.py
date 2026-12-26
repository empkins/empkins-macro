import numpy as np
import pandas as pd
import pytest
from tpcp import get_results

from empkins_macro.feature_extraction.postural_sway import SlidingWindowComputation
from empkins_macro.feature_extraction.postural_sway._helper import prepare_cop_data
from empkins_macro.feature_extraction.postural_sway.cop_path import (
    CopSamplewiseDistanceCalculation,
    CopPathLengthCalculation,
    CopPathZeroCrossings,
    CopBackwardsLeaning,
)
from empkins_macro.feature_extraction.postural_sway.frequency import PsdFeatureExtraction
from empkins_macro.feature_extraction.postural_sway.rsa import RotarySpectralAnalysis
from empkins_macro.feature_extraction.postural_sway.utils import ButterworthFilter


@pytest.mark.parametrize(
    "data,expected",
    [
        (pd.DataFrame({"x": [0.0, 3.0, 6.0]}), [0.0, 3.0, 3.0]),
        (pd.DataFrame({"x": [0.0, 3.0, 6.0], "y": [0.0, 4.0, 8.0]}), [0.0, 5.0, 5.0]),
    ],
)
def test_cop_distance_and_idempotent_preparation(data, expected):
    once = prepare_cop_data(data)
    pd.testing.assert_frame_equal(prepare_cop_data(once), once)
    algo = CopSamplewiseDistanceCalculation()
    assert get_results(algo) == {}
    np.testing.assert_allclose(algo.apply(data).output_.iloc[:, 0], expected)
    assert get_results(algo.clone()) == {}


def test_length_clones_child_and_clears_failed_results():
    child = CopSamplewiseDistanceCalculation()
    algo = CopPathLengthCalculation(distance_algo=child)
    assert algo.apply(pd.DataFrame({"x": [0.0, 3.0, 6.0], "y": [0.0, 4.0, 8.0]})) is algo
    assert algo.output_.to_numpy().sum() == 10.0
    assert get_results(child) == {}
    assert algo.get_params()["distance_algo"] is child
    algo.set_params(nan_policy="raise")
    with pytest.raises(ValueError, match="finite"):
        algo.apply(pd.DataFrame({"x": [0.0, np.nan]}))
    assert get_results(algo) == {}


def test_window_child_is_tunable_and_independently_executed():
    child = CopPathZeroCrossings(reset_origin=False)
    algo = SlidingWindowComputation(algorithm=child, window_size_sec=2, overlap_percent=50, drop_incomplete=True)
    assert "algorithm__reset_origin" in algo.get_params()
    data = pd.DataFrame({"cop_y": [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]}, index=np.arange(6) / 2)
    algo.apply(data, sampling_rate_hz=2)
    np.testing.assert_array_equal(algo.output_.to_numpy().ravel(), [3, 3])
    assert algo.windows_.values.tolist() == [[0, 4], [2, 6]]
    assert get_results(child) == {}
    assert algo.algorithms_[0] is not algo.algorithms_[1]
    with pytest.raises(ValueError, match="complete window"):
        algo.apply(data.iloc[:1], sampling_rate_hz=2)
    assert get_results(algo) == {}


@pytest.mark.parametrize("overlap", [-1, 100, 110])
def test_window_rejects_invalid_overlap(overlap):
    with pytest.raises(ValueError, match="overlap"):
        SlidingWindowComputation(algorithm=CopPathZeroCrossings(), overlap_percent=overlap).apply(
            pd.DataFrame({"y": [1.0, 2.0]}), sampling_rate_hz=1
        )


def test_backwards_leaning_measures_one_sample_events():
    data = pd.DataFrame({"y": [-1.0, 1.0, -1.0, 1.0]}, index=np.arange(4) / 2)
    out = CopBackwardsLeaning(reset_origin=False).apply(data, sampling_rate_hz=2).output_
    assert out.loc[("backward", "ratio_percent"), "data"] == 50.0
    assert out.loc[("backward", "mean_duration_sec"), "data"] == 0.5


def test_psd_single_multichannel_and_zero_power():
    index = pd.Index([0.0, 1.0, 2.0], name="frequency_hz")
    data = pd.DataFrame({"a": [0.0, 2.0, 0.0], "b": [0.0, 0.0, 0.0]}, index=index)
    algo = PsdFeatureExtraction().apply(data)
    assert algo.output_.loc[("a", "mean_frequency"), "data"] == 1.0
    assert np.isnan(algo.output_.loc[("b", "mean_frequency"), "data"])
    assert PsdFeatureExtraction().apply(data[["a"]]).output_.loc[("a", "total_power"), "data"] == 2.0


def test_rotary_density_obeys_parseval_and_direction():
    rate, count, frequency = 100.0, 1000, 1.0
    t = np.arange(count) / rate
    data = pd.DataFrame({"x": np.cos(2 * np.pi * frequency * t), "y": np.sin(2 * np.pi * frequency * t)})
    algo = RotarySpectralAnalysis(lowpass_cutoff_hz=None, bandpass_cutoff_hz=None, normalization="density")
    out = algo.apply(data, sampling_rate_hz=rate).output_
    assert out.sum().sum() * (rate / count) == pytest.approx(1.0)
    assert out.PSD_CCW.idxmax() == frequency
    assert out.PSD_CW.max() < 1e-20


def test_filter_preserves_frame_and_parameters():
    data = pd.DataFrame({"x": np.sin(np.arange(100) / 5)})
    algo = ButterworthFilter(N=2, Wn=2.0, btype="low", fs=20.0)
    before = algo.get_params()
    algo.apply(data)
    assert algo.get_params() == before
    pd.testing.assert_index_equal(algo.output_.index, data.index)


@pytest.mark.parametrize(
    "algo",
    [
        CopSamplewiseDistanceCalculation(),
        CopPathLengthCalculation(),
        CopPathZeroCrossings(),
        CopBackwardsLeaning(),
        SlidingWindowComputation(algorithm=CopPathLengthCalculation(), window_size_sec=1),
        RotarySpectralAnalysis(),
        PsdFeatureExtraction(),
        ButterworthFilter(N=2, Wn=2.0, btype="low", fs=60.0),
    ],
    ids=lambda algo: type(algo).__name__,
)
def test_all_algorithms_share_one_interface(algo):
    """``apply`` is the only action, takes ``sampling_rate_hz`` by keyword and stores the result in ``output_``."""
    t = np.arange(300) / 60
    data = pd.DataFrame({"x": np.sin(2 * np.pi * t), "y": np.cos(2 * np.pi * t)}, index=pd.Index(t, name="time"))
    if isinstance(algo, CopBackwardsLeaning):
        data = data[["y"]]
    elif isinstance(algo, PsdFeatureExtraction):
        data = data.abs()
    assert algo._action_methods == ("apply",)
    assert not hasattr(algo, "run")
    assert algo.apply(data, sampling_rate_hz=60.0) is algo
    assert isinstance(algo.output_, pd.DataFrame)
    assert not {"feature_data_", "rsa_data_"} & set(get_results(algo))
