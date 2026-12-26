"""NaN and constant-signal handling of ``below_threshold`` and ``euclidean_distance`` (issue #3).

Before, a single NaN made ``below_threshold`` report 0 % and ``euclidean_distance`` report a distance of 0 for 100 % of
the recording. The expected values follow from the synthetic data: 100 samples at 10 Hz with one event ``[20, 50)``.
"""

import numpy as np
import pandas as pd
import pytest

from empkins_macro.feature_extraction.base_functions import euclidean_distance as distance
from empkins_macro.feature_extraction.body_posture_expert import below_threshold, euclidean_distance
from empkins_macro.feature_extraction.body_posture_expert._utils import compute_params_from_start_end_time_array

from ._threshold_cases import SAMPLING_RATE, make_below_data, make_euclid_data

_NAN = float("nan")
EVENT = (20, 50)
PERIOD_METRICS = ["count_per_min", "ratio_percent", "max_duration_sec", "mean_duration_sec", "std_duration_sec"]
# NaN sample -> period features
PERIODS = {
    "outside_event": (70, [6.0, 30.0, 3.0, 3.0, _NAN]),
    # the NaN sample splits the event into [20, 30) and [31, 50)
    "inside_event": (30, [12.0, 29.0, 1.9, 1.45, np.std([1.0, 1.9], ddof=1)]),
}


def _below(data: pd.DataFrame, parts: list[str]) -> pd.Series:
    return below_threshold(data, parts, SAMPLING_RATE)["data"].astype(float)


def _euclid(data: pd.DataFrame) -> pd.Series:
    return euclidean_distance(data, ["a", "b"], SAMPLING_RATE)["data"].astype(float)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("case", list(PERIODS))
def test_below_threshold_single_nan(case, axis):
    sample, expected = PERIODS[case]
    data = make_below_data({"a": [EVENT]})
    data.iloc[sample, axis] = np.nan
    assert list(_below(data, ["a"])) == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize("parts", [["a"], ["a", "b"]], ids=["single", "one_of_two"])
@pytest.mark.parametrize("value", [0.0, np.nan], ids=["constant_zero", "all_nan"])
def test_below_threshold_undefined(value, parts):
    data = make_below_data({part: [EVENT] for part in parts})
    data.loc[:, pd.IndexSlice[:, [parts[-1]]]] = value
    result = _below(data, parts)
    assert list(result.index.get_level_values("metric")) == PERIOD_METRICS
    assert result.isna().all()


def test_below_threshold_constant_nonzero_is_never_below():
    result = _below(make_below_data({"a": []}), ["a"])
    assert list(result) == pytest.approx([0.0, 0.0, _NAN, _NAN, _NAN], nan_ok=True)


@pytest.mark.parametrize("column", range(6))
@pytest.mark.parametrize("case", list(PERIODS))
def test_euclidean_distance_single_nan(case, column):
    sample, expected = PERIODS[case]
    data = make_euclid_data([EVENT])
    dist = np.delete(distance(data, ["a", "b"])["data"].to_numpy(), sample)
    data.iloc[sample, column] = np.nan
    result = _euclid(data)
    assert list(result) == pytest.approx([dist.mean(), dist.std(), *expected], nan_ok=True)
    assert np.flatnonzero(distance(data, ["a", "b"])["data"].isna()).tolist() == [sample]


@pytest.mark.parametrize("case", ["all_nan", "one_axis_nan", "axis_missing"])
def test_euclidean_distance_undefined(case):
    data = make_euclid_data([EVENT])
    column = ("global_pose", "b", "pos_global", "x")
    if case == "all_nan":
        data.loc[:, :] = np.nan
    elif case == "one_axis_nan":
        data[column] = np.nan
    else:
        data = data.drop(columns=[column])
    result = _euclid(data)
    assert list(result.index.get_level_values("metric")) == ["mean", "std", *PERIOD_METRICS]
    assert result.isna().all()


def test_euclidean_distance_constant_is_valid():
    """The distance threshold is absolute, so a constant distance is a regular input."""
    result = _euclid(make_euclid_data([(0, 100)]))
    assert list(result) == pytest.approx([5.0, 0.0, 6.0, 100.0, 10.0, 10.0, _NAN], nan_ok=True)


def test_distance_matches_numpy_reference():
    data = make_euclid_data([])
    data.loc[:, :] = np.random.default_rng(0).normal(size=data.shape)
    values = data.to_numpy()
    expected = np.sqrt(((values[:, 3:] - values[:, :3]) ** 2).sum(axis=1))
    for parts in (["a", "b"], ["b", "a"]):
        np.testing.assert_allclose(distance(data, parts)["data"], expected)


def test_compute_params_none_is_undefined():
    data = make_euclid_data([])
    result = compute_params_from_start_end_time_array(None, data, SAMPLING_RATE)
    assert list(result.index) == PERIOD_METRICS
    assert result.isna().all()
    with pytest.raises(ValueError, match="sampling_rate"):
        compute_params_from_start_end_time_array(None, data, 0)
