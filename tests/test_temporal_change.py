from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tpcp.testing import TestAlgorithmMixin

from empkins_macro.feature_extraction import TemporalChangeFeatures, extract_temporal_features
from empkins_macro.feature_extraction.temporal_change._temporal_change import (
    diff_head_tail,
    linefit_1d,
    linefit_1d_half,
    polyfit_2d,
    polyfit_2d_half,
)
from tests.data.make_temporal_change_reference import FEATURES, WINDOW_COUNTS, make_windows


def _former_function(*args, **kwargs) -> pd.DataFrame:
    with pytest.warns(DeprecationWarning, match="TemporalChangeFeatures"):
        return extract_temporal_features(*args, **kwargs)


def _rows(*coefs: tuple[float, ...], n: int = 10) -> pd.DataFrame:
    """One row per coefficient tuple (ascending order, c0 first), evaluated at x = 0..n-1."""
    x = np.arange(n)
    return pd.DataFrame([np.polynomial.polynomial.polyval(x, c) for c in coefs])


def test_linefit_coefficient_labels():
    # y = 2 + 3x -> a0 (intercept) = 2, a1 (slope) = 3
    out = linefit_1d(_rows((2, 3), (-1, 0.5)))
    assert list(out.columns) == ["linefit_a0", "linefit_a1"]
    np.testing.assert_allclose(out["linefit_a0"], [2, -1], atol=1e-9)
    np.testing.assert_allclose(out["linefit_a1"], [3, 0.5], atol=1e-9)


def test_polyfit_2d_coefficient_labels():
    # y = 1 + 2x + 3x^2
    out = polyfit_2d(_rows((1, 2, 3), (-4, 0, 0.5)))
    assert list(out.columns) == ["polyfit_2d_a0", "polyfit_2d_a1", "polyfit_2d_a2"]
    np.testing.assert_allclose(out["polyfit_2d_a0"], [1, -4], atol=1e-8)
    np.testing.assert_allclose(out["polyfit_2d_a1"], [2, 0], atol=1e-8)
    np.testing.assert_allclose(out["polyfit_2d_a2"], [3, 0.5], atol=1e-8)


def test_half_variants_use_first_half_and_suffix():
    # 10 columns -> first 5 used; make the second half garbage
    data = _rows((2, 3))
    data.iloc[:, 5:] = 1000.0
    lin = linefit_1d_half(data)
    assert list(lin.columns) == ["linefit_a0_half", "linefit_a1_half"]
    np.testing.assert_allclose(lin.to_numpy(), [[2, 3]], atol=1e-9)

    data = _rows((1, 2, 3))
    data.iloc[:, 5:] = -1000.0
    poly = polyfit_2d_half(data)
    assert list(poly.columns) == ["polyfit_2d_a0_half", "polyfit_2d_a1_half", "polyfit_2d_a2_half"]
    np.testing.assert_allclose(poly.to_numpy(), [[1, 2, 3]], atol=1e-8)


def test_diff_head_tail_known_sequence():
    # head = mean(1, 2, 3) = 2, tail = mean(8, 9, 10) = 9 -> -7
    data = pd.DataFrame([np.arange(1.0, 11.0)])
    np.testing.assert_allclose(diff_head_tail(data)["diff_head_tail"], [-7.0])


def test_diff_head_tail_includes_last_sample():
    data = pd.DataFrame([[0.0, 0, 0, 5, 5, 5, 5, 0, 0, 30]])
    # tail = mean(0, 0, 30) = 10, head = 0
    assert diff_head_tail(data)["diff_head_tail"].iloc[0] == pytest.approx(-10.0)


def test_diff_head_tail_short_series_overlap():
    # n = 4: head = mean(0, 1, 2) = 1, tail = mean(1, 2, 3) = 2
    assert diff_head_tail(pd.DataFrame([[0.0, 1, 2, 3]]))["diff_head_tail"].iloc[0] == pytest.approx(-1.0)
    # n = 3: head and tail are identical
    assert diff_head_tail(pd.DataFrame([[5.0, 1, 9]]))["diff_head_tail"].iloc[0] == pytest.approx(0.0)


def test_extract_temporal_features_long_format():
    x = np.arange(10)
    index = pd.MultiIndex.from_product([["s1"], x], names=["participant", "window_count"])
    data = pd.DataFrame({"value": 2.0 + 3.0 * x}, index=index)
    out = _former_function(data, ["linefit_1d"])
    values = out["data"]
    a1 = values[values.index.get_level_values("temporal_change") == "linefit_a1"]
    a0 = values[values.index.get_level_values("temporal_change") == "linefit_a0"]
    assert a1.iloc[0] == pytest.approx(3.0)
    assert a0.iloc[0] == pytest.approx(2.0)


# --- TemporalChangeFeatures ---------------------------------------------------------------------------------------


class TestTemporalChangeFeatures(TestAlgorithmMixin):
    __test__ = True
    ALGORITHM_CLASS = TemporalChangeFeatures
    ONLY_DEFAULT_PARAMS = False

    @pytest.fixture
    def after_action_instance(self):
        return TemporalChangeFeatures(["max_min", "linefit_1d"]).extract(make_windows(6))

    def test_passes_safe_action_checks(self, after_action_instance):
        # tpcp 2.x passes the instance twice if the action is already decorated with make_action_safe (fixed in 3.0).
        after_action_instance.extract(after_action_instance.data)


def _series(values: dict[str, list[float]], window_level: str = "window_count") -> pd.DataFrame:
    """Long format with one series of windows per key."""
    index = pd.MultiIndex.from_tuples(
        [(name, i) for name, row in values.items() for i in range(len(row))], names=["metric", window_level]
    )
    return pd.DataFrame({"data": np.concatenate(list(values.values())).astype(float)}, index=index)


def _reference(n_windows: int) -> pd.DataFrame:
    reference = pd.read_csv(
        Path(__file__).parent / "data" / "temporal_change_reference.csv", float_precision="round_trip"
    )
    reference = reference[reference["n"] == n_windows].drop(columns="n")
    return reference.set_index(["participant", "condition", "body_part", "metric", "temporal_change"])


@pytest.mark.parametrize("n_windows", WINDOW_COUNTS)
def test_same_results_as_former_function(n_windows):
    data = make_windows(n_windows)
    reference = _reference(n_windows)
    features = TemporalChangeFeatures(FEATURES).extract(data).features_
    # values, index and order; the former function dropped results that are NaN
    pd.testing.assert_frame_equal(features.dropna(), reference, rtol=1e-9, atol=1e-9)
    pd.testing.assert_frame_equal(_former_function(data, FEATURES), reference, rtol=1e-9, atol=1e-9)


def test_class_keeps_nan_results():
    data = _series({"gap": [1, np.nan, 3, 4], "zero": [0, 0, 0, 0]})
    features = TemporalChangeFeatures(["linefit_1d", "max_min", "percent_decrease"]).extract(data).features_["data"]
    labels = ["linefit_a0", "linefit_a1", "max_min", "percent_dec"]
    assert features.index.tolist() == [(metric, label) for metric in ["gap", "zero"] for label in labels]
    assert features[features.isna()].index.tolist() == [
        ("gap", "linefit_a0"),
        ("gap", "linefit_a1"),
        ("zero", "percent_dec"),
    ]
    dropped = _former_function(data, ["linefit_1d", "max_min", "percent_decrease"])["data"]
    pd.testing.assert_series_equal(dropped, features.dropna())


@pytest.mark.parametrize("name", ["linefit_1d", "linefit_1d_half", "polyfit_2d", "polyfit_2d_half"])
@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_invalid_value_only_affects_its_own_series(name, value):
    valid = {"mean": [1, 5, 2, 8, 3, 4]}
    expected = TemporalChangeFeatures([name]).extract(_series(valid)).features_
    data = _series({**valid, "cov": [1, value, 3, 4, 5, 6]})
    features = TemporalChangeFeatures([name]).extract(data).features_
    np.testing.assert_allclose(features.loc[["mean"]].to_numpy(), expected.to_numpy())
    assert features.loc["cov", "data"].isna().all()


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [3, 0, 2, 1]])
def test_windows_are_sorted(order):
    # pd.concat keeps the order of the keys as internal order of the index level
    windows = {i: pd.DataFrame({"data": [2.0 + 3 * i]}, index=pd.Index(["mean"], name="metric")) for i in order}
    data = pd.concat(windows, names=["window_count"])
    for features in (
        TemporalChangeFeatures(["linefit_1d"]).extract(data).features_,
        _former_function(data, ["linefit_1d"]),
    ):
        np.testing.assert_allclose(features["data"], [2, 3])


def test_former_function_is_deprecated():
    data = _series({"mean": [1, 2, 6], "zero": [0, 0, 0]}, "window_index")
    names = ["percent_decrease", "linefit_1d"]
    with pytest.warns(DeprecationWarning, match="extract_temporal_features") as record:
        former = extract_temporal_features(data, names, "window_index")
    assert [warning.filename for warning in record] == [__file__]  # points to the caller
    # the replacement named in the changelog
    replacement = TemporalChangeFeatures(names, window_level="window_index").extract(data).features_.dropna()
    pd.testing.assert_frame_equal(former, replacement)


def test_window_level():
    algorithm = TemporalChangeFeatures(["average_decrease"], window_level="window_index")
    features = algorithm.extract(_series({"mean": [1, 2, 6]}, "window_index")).features_
    assert features.index.names == ["metric", "temporal_change"]
    assert features["data"].tolist() == [2.5]


@pytest.mark.parametrize(
    ("params", "data", "error", "message"),
    [
        ({"features": ["slope"]}, None, ValueError, r"Unknown temporal-change feature\(s\) \['slope'\]"),
        ({"features": []}, None, ValueError, "must not be empty"),
        ({"features": "max_min"}, None, TypeError, "must be a list"),
        ({"features": ["max_min", "max_min"]}, None, ValueError, "more than once"),
        ({"window_level": "window"}, None, ValueError, "no index level 'window'"),
        ({}, lambda data: data["data"], TypeError, "DataFrame"),
        ({}, lambda data: data.assign(other=1.0), ValueError, "single value column"),
        ({}, lambda data: data.droplevel("metric"), ValueError, "at least one index level"),
        ({}, lambda data: pd.concat([data, data]), ValueError, "occurs more than once"),
    ],
)
def test_invalid_input_leaves_no_results(params, data, error, message):
    valid = _series({"mean": [1, 2, 3]})
    algorithm = TemporalChangeFeatures(["max_min"]).extract(valid).set_params(**params)
    with pytest.raises(error, match=message):
        algorithm.extract(valid if data is None else data(valid))
    assert not hasattr(algorithm, "features_")
