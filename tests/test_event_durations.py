"""Half-open event durations and the explicit sampling rate of the body-posture expert features."""

import importlib
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from empkins_macro.feature_extraction.body_posture_expert._below_threshold import (
    BelowThreshold,
    below_threshold,
)
from empkins_macro.feature_extraction.body_posture_expert._euclidean_distance import euclidean_distance
from empkins_macro.feature_extraction.body_posture_expert._static_periods import StaticPeriods
from empkins_macro.feature_extraction.body_posture_expert._utils import (
    compute_params_from_start_end_time_array,
    start_end_array_indices_to_time,
)

from ._static_periods_cases import KWARGS, make_data
from ._threshold_cases import BELOW_THRESHOLD, EUCLID_THRESHOLD

_MODULE = "empkins_macro.feature_extraction.body_posture_expert._static_periods"


def _metric(out: pd.DataFrame, metric: str) -> float:
    return out.xs(metric, level="metric").iloc[0, 0]


def _data(fs: float, n: int, value=0.0) -> pd.DataFrame:
    return pd.DataFrame({"x": np.full(n, value)}, index=pd.Index(np.arange(n) / fs, name="t"))


def _pose_data(fs: float, low: tuple[int, int], n: int | None = None) -> pd.DataFrame:
    """Velocity data of one body part (10 s): zero in the sample range ``low``, 1 elsewhere."""
    n = n or int(10 * fs)
    sig = np.ones((n, 3))
    sig[low[0] : low[1]] = 0.0
    cols = pd.MultiIndex.from_tuples(
        [("calc", "a", "vel", ax) for ax in "xyz"], names=["data_format", "body_part", "channel", "axis"]
    )
    return pd.DataFrame(sig, columns=cols, index=pd.Index(np.arange(n) / fs, name="t"))


@pytest.mark.parametrize("fs", [10, 60, 100])
def test_single_sample_event_lasts_one_sample_period(fs):
    data = _data(fs, 20)
    out = start_end_array_indices_to_time(data, np.array([[3, 4], [10, 12]]), fs)
    np.testing.assert_allclose(out["end"] - out["start"], [1 / fs, 2 / fs])
    np.testing.assert_allclose(out["start"], [3 / fs, 10 / fs])


@pytest.mark.parametrize("fs", [10, 60])
def test_event_up_to_last_sample_ends_one_sample_after_it(fs):
    data = _data(fs, 20)
    out = start_end_array_indices_to_time(data, np.array([[19, 20]]), fs)
    assert out["end"].iloc[0] - out["start"].iloc[0] == pytest.approx(1 / fs)
    assert out["end"].iloc[0] == pytest.approx(20 / fs)


def test_start_end_conversion_does_not_modify_input():
    bounds = np.array([[1, 2], [2, 3]])
    original = bounds.copy()
    start_end_array_indices_to_time(_data(100, 3), bounds, 100)
    np.testing.assert_array_equal(bounds, original)


def test_start_end_conversion_datetime_index():
    index = pd.date_range("2024-01-01", periods=10, freq="100ms")
    data = pd.DataFrame({"x": np.zeros(10)}, index=index)
    out = start_end_array_indices_to_time(data, np.array([[2, 5]]), 10)
    np.testing.assert_allclose(out.to_numpy(), [[0.2, 0.5]])


@pytest.mark.parametrize("fs", [0, -1, np.nan, np.inf, None])
def test_invalid_sampling_rate_raises(fs):
    data = _data(10, 5)
    with pytest.raises(ValueError, match="sampling_rate"):
        start_end_array_indices_to_time(data, np.array([[0, 1]]), fs)
    with pytest.raises(ValueError, match="sampling_rate"):
        compute_params_from_start_end_time_array(pd.DataFrame(columns=["start", "end"]), data, fs)


@pytest.mark.parametrize(
    "bounds",
    [
        np.array([[0, 6]]),
        np.array([[-1, 2]]),
        np.array([[2, 2]]),
        np.array([[3, 2]]),
        np.array([[0.0, 2.0]]),
        np.array([0, 2]),
    ],
)
def test_invalid_intervals_raise(bounds):
    with pytest.raises(ValueError, match=r"start_end|Intervals"):
        start_end_array_indices_to_time(_data(10, 5), bounds, 10)


def test_sampling_rate_is_required():
    for func, args in [(below_threshold, ([],)), (euclidean_distance, ([],))]:
        with pytest.raises(TypeError, match="sampling_rate"):
            func(pd.DataFrame(), *args)
    with pytest.raises(TypeError, match="sampling_rate"):
        compute_params_from_start_end_time_array(pd.DataFrame(columns=["start", "end"]), _data(10, 5))


@pytest.mark.parametrize("fs", [10, 30, 60, 100])
def test_below_threshold_features_are_sampling_rate_independent(fs):
    # a 2 s event in a 10 s recording, at every sampling rate
    data = _pose_data(fs, (int(3 * fs), int(5 * fs)))
    feature = BelowThreshold(body_parts=["a"], data_format="calc", channel="vel", threshold=BELOW_THRESHOLD)
    start_end = feature.extract(data, system="xsens", sampling_rate_hz=fs).periods_
    params = compute_params_from_start_end_time_array(start_end, data, fs)
    assert params["ratio_percent"] == pytest.approx(20.0)
    assert params["count_per_min"] == pytest.approx(6.0)
    assert params["max_duration_sec"] == pytest.approx(2.0)


@pytest.mark.parametrize("fs", [10, 30, 100])
def test_euclidean_distance_features_are_sampling_rate_independent(fs):
    n = 10 * fs
    dist = np.full(n, 100.0)
    dist[3 * fs : 5 * fs] = 5.0
    zeros = np.zeros(n)
    cols = {("global_pose", "a", "pos_global", ax): zeros for ax in "xyz"} | {
        ("global_pose", "b", "pos_global", "x"): dist,
        ("global_pose", "b", "pos_global", "y"): zeros,
        ("global_pose", "b", "pos_global", "z"): zeros,
    }
    data = pd.DataFrame(cols, index=pd.Index(np.arange(n) / fs, name="t"))
    data.columns = pd.MultiIndex.from_tuples(data.columns, names=["data_format", "body_part", "channel", "axis"])
    out = euclidean_distance(data, ["a", "b"], fs, distance_thres=EUCLID_THRESHOLD)
    assert _metric(out, "ratio_percent") == pytest.approx(20.0)
    assert _metric(out, "max_duration_sec") == pytest.approx(2.0)
    assert _metric(out, "count_per_min") == pytest.approx(6.0)


@pytest.mark.parametrize("fs", [60, 100])
def test_static_event_duration_is_sampling_rate_independent(fs):
    module = importlib.import_module(_MODULE)
    columns = pd.MultiIndex.from_product(
        [["mvnx_segment"], ["Pelvis"], ["vel"], list("xyz")], names=["data_format", "body_part", "channel", "axis"]
    )
    data = pd.DataFrame(np.zeros((10 * fs, 3)), columns=columns, index=pd.Index(np.arange(10 * fs) / fs, name="t"))
    # BioPsyKit >= 0.15 static_moments returns exclusive end positions: samples [0, fs) are one second.
    with patch.object(module, "find_static_moments", return_value=pd.DataFrame({"start": [0], "end": [fs]})):
        out = module.static_periods(data, "Pelvis", fs, data_format="mvnx_segment", system="xsens")
    assert _metric(out, "ratio_percent") == pytest.approx(10.0)
    assert _metric(out, "count_per_min") == pytest.approx(6.0)
    assert _metric(out, "max_duration_sec") == pytest.approx(1.0)


@pytest.mark.parametrize("fs", [10, 60])
def test_static_one_sample_event_and_multi_part_intersection(fs):
    """Mocked detection: the AND of two body parts keeps every shared sample (half-open, no sample lost)."""
    module = importlib.import_module(_MODULE)
    n = 10 * fs
    cols = pd.MultiIndex.from_product(
        [["calc"], ["a", "b"], ["vel"], list("xyz")], names=["data_format", "body_part", "channel", "axis"]
    )
    data = pd.DataFrame(np.zeros((n, 6)), columns=cols, index=pd.Index(np.arange(n) / fs, name="t"))
    regions = {
        "a": pd.DataFrame({"start": [2, 10], "end": [8, 11]}),  # [2, 8) and the single sample 10
        "b": pd.DataFrame({"start": [5, 10], "end": [8, 11]}),  # [5, 8) and the single sample 10
    }

    def fake(data_slice, **_):
        return regions[data_slice.columns.get_level_values("body_part")[0]]

    with patch.object(module, "find_static_moments", side_effect=fake):
        result = StaticPeriods(body_parts=[["a", "b"]]).extract(data, system="xsens", sampling_rate_hz=fs).periods_
    np.testing.assert_allclose(result["start"], [5 / fs, 10 / fs])
    np.testing.assert_allclose(result["end"], [8 / fs, 11 / fs])  # 3 samples and exactly 1 sample


def test_static_periods_does_not_modify_find_static_moments_result():
    module = importlib.import_module(_MODULE)
    data = make_data({"a": [2, 3]})
    regions = pd.DataFrame({"start": [20], "end": [40]})
    original = regions.copy()
    with patch.object(module, "find_static_moments", return_value=regions):
        StaticPeriods(body_parts=["a"], window_sec=KWARGS["window_sec"]).extract(
            data, system="xsens", sampling_rate_hz=10.0
        )
    pd.testing.assert_frame_equal(regions, original)


def test_index_sampling_rate_mismatch_warns():
    data = _data(30, 60)  # 30 Hz index
    events = pd.DataFrame({"start": [0.1], "end": [0.5]})
    with pytest.warns(UserWarning, match=r"30 Hz.*60 Hz|60 Hz"):
        compute_params_from_start_end_time_array(events, data, 60)


def test_matching_or_sample_number_index_does_not_warn(recwarn):
    events = pd.DataFrame({"start": [0.1], "end": [0.5]})
    compute_params_from_start_end_time_array(events, _data(30, 60), 30)
    compute_params_from_start_end_time_array(events, pd.DataFrame({"x": np.zeros(60)}), 30)  # RangeIndex
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_index_mismatch_warns_for_datetime_index():
    data = pd.DataFrame({"x": np.zeros(20)}, index=pd.date_range("2024-01-01", periods=20, freq="100ms"))
    with pytest.warns(UserWarning, match="sampling_rate"):
        compute_params_from_start_end_time_array(pd.DataFrame({"start": [0.0], "end": [0.5]}), data, 60)


@pytest.mark.parametrize(
    ("unit", "freq", "fs"), [("s", "1s", 1), ("ms", "100ms", 10), ("us", "100ms", 10), ("ns", "100ms", 10)]
)
def test_no_false_warning_for_datetime_index_units(recwarn, unit, freq, fs):
    index = pd.date_range("2024-01-01", periods=20, freq=freq).as_unit(unit)
    assert index.unit == unit
    data = pd.DataFrame({"x": np.zeros(20)}, index=index)
    compute_params_from_start_end_time_array(pd.DataFrame({"start": [0.0], "end": [0.5]}), data, fs)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_no_false_warning_for_timedelta_index_us(recwarn):
    index = pd.to_timedelta(np.arange(60) * (1e6 / 60), unit="us").as_unit("us")
    data = pd.DataFrame({"x": np.zeros(60)}, index=index)
    compute_params_from_start_end_time_array(pd.DataFrame({"start": [0.0], "end": [0.5]}), data, 60)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_nan_in_float_index_skips_plausibility_check(recwarn):
    index = np.arange(10) / 10
    index[2:] = np.nan
    data = pd.DataFrame({"x": np.zeros(10)}, index=index)
    compute_params_from_start_end_time_array(pd.DataFrame({"start": [0.0], "end": [0.5]}), data, 10)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def _ms_rounded_60hz_seconds(n: int = 600) -> np.ndarray:
    return np.round(np.arange(n) / 60, 3)  # steps of 17/17/16 ms: the median is 17 ms (2 % off), the mean is exact


def test_ms_rounded_timestamps_at_60hz_do_not_warn_float_index(recwarn):
    secs = _ms_rounded_60hz_seconds()
    assert np.median(np.diff(secs)) == pytest.approx(0.017)  # the case that used to produce a false positive
    data = pd.DataFrame({"x": np.zeros(len(secs))}, index=secs)
    compute_params_from_start_end_time_array(pd.DataFrame({"start": [0.0], "end": [0.5]}), data, 60)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_ms_rounded_timestamps_at_60hz_do_not_warn_datetime_index(recwarn):
    secs = _ms_rounded_60hz_seconds()
    index = pd.Timestamp("2024-01-01") + pd.to_timedelta(secs, unit="s")
    data = pd.DataFrame({"x": np.zeros(len(secs))}, index=index)
    compute_params_from_start_end_time_array(pd.DataFrame({"start": [0.0], "end": [0.5]}), data, 60)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_30hz_data_with_fs_60_still_warns_with_median_and_mean():
    data = _data(30, 300)
    with pytest.warns(UserWarning, match=r"median.*mean"):
        compute_params_from_start_end_time_array(pd.DataFrame({"start": [0.0], "end": [0.5]}), data, 60)


def test_dropped_frames_still_warn():
    """60 % dropped frames (gaps alternate 2 and 3 frames): median and mean both deviate -> warning.

    A *mean* check alone would also catch this; the median is only needed to let rounded timestamps pass.
    """
    kept = np.cumsum(np.tile([2, 3], 100))  # 200 of 500 frames kept = 60 % dropped
    data = pd.DataFrame({"x": np.zeros(len(kept))}, index=kept / 60)
    with pytest.warns(UserWarning, match="sample spacing"):
        compute_params_from_start_end_time_array(pd.DataFrame({"start": [0.0], "end": [0.5]}), data, 60)
