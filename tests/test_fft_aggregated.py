"""``fft_aggregated`` is computed per axis and returns exactly one aggregate per call.

On main, ``np.nansum(data, axis=0) != 0`` raised for more than one axis, so ``extract_generic_features`` with
``fft_aggregated`` on 3-axis data failed with "No objects to concatenate" and the features vanished silently.
"""

import numpy as np
import pandas as pd
import pytest

from empkins_macro.feature_extraction import extract_generic_features
from empkins_macro.feature_extraction.base_functions import fft_aggregated, fft_aggregated_nan_safe

AGGREGATES = ["centroid", "variance", "skew", "kurtosis"]
N = 64


def _signal(seed: int = 0, n: int = N) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)) + np.linspace(0, 1, n)[:, None]


def numpy_reference(x: np.ndarray, aggtype: str) -> float:
    """Independent numpy re-implementation of the aggregates, weighting the rfft bin index with the magnitude.

    The kurtosis intentionally mirrors tsfresh, whose fourth-moment expansion reads ``- 3 * centroid`` instead of
    ``- 3 * centroid**4`` (so it is *not* the standardized fourth moment, see ``test_tsfresh_kurtosis_differs``).
    """
    weights = np.abs(np.fft.rfft(x))
    k = np.arange(len(weights), dtype=float)

    def moment(order: int) -> float:
        return np.sum(weights * k**order) / np.sum(weights)

    centroid = moment(1)
    variance = moment(2) - centroid**2
    if aggtype == "centroid":
        return centroid
    if aggtype == "variance":
        return variance
    if variance < 0.5:
        return np.nan
    if aggtype == "skew":
        return (moment(3) - 3 * centroid * variance - centroid**3) / variance**1.5
    return (moment(4) - 4 * centroid * moment(3) + 6 * moment(2) * centroid**2 - 3 * centroid) / variance**2


def test_tsfresh_kurtosis_differs_from_standardized_fourth_moment():
    x = _signal(7)[:, 0]
    weights = np.abs(np.fft.rfft(x))
    k = np.arange(len(weights), dtype=float)
    centroid = np.sum(weights * k) / np.sum(weights)
    central = np.sum(weights * (k - centroid) ** 4) / np.sum(weights)
    true_kurtosis = central / (np.sum(weights * (k - centroid) ** 2) / np.sum(weights)) ** 2
    out = fft_aggregated(pd.DataFrame({"x": x}), "kurtosis")["x"]
    assert out == pytest.approx(numpy_reference(x, "kurtosis"))
    assert out != pytest.approx(true_kurtosis, rel=0.05)  # known tsfresh behaviour, pinned on purpose


def _frame(values: np.ndarray, body_part: str = "Head", channel: str = "vel") -> pd.DataFrame:
    columns = pd.MultiIndex.from_product(
        [["mvnx_segment"], [body_part], [channel], list("xyz")[: values.shape[1]]],
        names=["data_format", "body_part", "channel", "axis"],
    )
    return pd.DataFrame(values, columns=columns, index=pd.Index(np.arange(len(values)) / 60, name="t"))


def _extract(data: pd.DataFrame, features: list[str], channel: str = "vel", body_part: str = "Head") -> pd.DataFrame:
    spec = {"data_format": "mvnx_segment", "param_dict": {channel: [body_part]}}
    return extract_generic_features(data, {f: spec for f in features}, system="xsens")


# --- reproduction -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["fft_aggregated", "fft_aggregated_nan_safe"])
def test_three_axes_via_extract_generic_features(name):
    values = _signal()
    out = _extract(_frame(values), [name])
    metrics = out.index.get_level_values("metric")
    assert sorted(set(metrics)) == sorted(f"fft_aggregated_{a}" for a in AGGREGATES)
    for agg in AGGREGATES:
        got = out.xs(f"fft_aggregated_{agg}", level="metric")["data"]
        assert list(got.index.get_level_values("axis")) == ["x", "y", "z"]
        expected = [numpy_reference(values[:, i], agg) for i in range(3)]
        np.testing.assert_allclose(got.to_numpy(), expected, rtol=1e-9)


def test_single_axis_and_combination_with_other_features():
    values = _signal()
    one_axis = _frame(values[:, :1])
    out = _extract(one_axis, ["mean", "fft_aggregated", "std"])
    metrics = set(out.index.get_level_values("metric"))
    assert {"mean", "std"} | {f"fft_aggregated_{a}" for a in AGGREGATES} <= metrics

    three_axes = _extract(_frame(values), ["mean", "fft_aggregated", "fft_aggregated_nan_safe", "std"])
    metrics = set(three_axes.index.get_level_values("metric"))
    assert {"mean", "std"} | {f"fft_aggregated_{a}" for a in AGGREGATES} <= metrics
    assert three_axes.xs("fft_aggregated_centroid", level="metric")["data"].notna().all()


# --- base function ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("aggregate", AGGREGATES)
def test_values_match_numpy_reference(aggregate):
    values = _signal(1)
    out = fft_aggregated(pd.DataFrame(values, columns=list("xyz")), aggregate)
    assert list(out.index) == ["x", "y", "z"]
    np.testing.assert_allclose(out.to_numpy(), [numpy_reference(values[:, i], aggregate) for i in range(3)], rtol=1e-9)


def test_default_is_centroid_and_str_or_list_accepted():
    data = pd.DataFrame(_signal(2), columns=list("xyz"))
    expected = fft_aggregated(data, "centroid")
    pd.testing.assert_series_equal(fft_aggregated(data), expected)
    pd.testing.assert_series_equal(fft_aggregated(data, ["centroid"]), expected)


@pytest.mark.parametrize("param", [["centroid", "variance"], []])
def test_more_than_one_aggregate_raises(param):
    data = pd.DataFrame(_signal(3), columns=list("xyz"))
    with pytest.raises(ValueError, match="exactly one"):
        fft_aggregated(data, param)
    with pytest.raises(ValueError, match="exactly one"):
        fft_aggregated_nan_safe(data, param)


def test_nan_zero_and_empty_give_nan():
    good = _signal(4)[:, 0]
    data = pd.DataFrame(
        {
            "zero": np.zeros(N),
            "nan": np.where(np.arange(N) == 5, np.nan, good),
            "inf": np.r_[np.inf, good[1:]],
            "ok": good,
        }
    )
    out = fft_aggregated(data, "centroid")
    assert out[["zero", "nan", "inf"]].isna().all()
    assert out["ok"] == pytest.approx(numpy_reference(good, "centroid"))
    empty = fft_aggregated(pd.DataFrame({"x": [], "y": []}, dtype=float), "centroid")
    assert list(empty.index) == ["x", "y"] and empty.isna().all()


def test_symmetric_signal_with_zero_sum_now_has_value():
    # sum == 0 (main returned NaN / failed on this); the spectrum is non-zero
    x = np.tile([1.0, -1.0], N // 2)
    out = fft_aggregated(pd.DataFrame({"x": x}), "centroid")
    assert out["x"] == pytest.approx(numpy_reference(x, "centroid"))
    assert np.isfinite(out["x"])


# --- nan_safe ---------------------------------------------------------------------------------------------------


def test_nan_safe_uses_longest_section_where_all_axes_are_finite():
    values = _signal(5, 40)
    values[0:3, 0] = np.nan  # x: finite 3..39
    values[10:12, 1] = np.nan  # y: finite 0..9, 12..39 -> joint finite: 3..9, 12..39
    values[30, 2] = np.nan  # z -> joint finite: 3..9, 12..29, 31..39
    data = pd.DataFrame(values, columns=list("xyz"))
    out = fft_aggregated_nan_safe(data, "centroid")
    # longest joint section: rows 12..29 (18 samples)
    expected = [numpy_reference(values[12:30, i], "centroid") for i in range(3)]
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-9)


def test_nan_safe_ignores_only_first_column_nans_correctly():
    # main only looked at the first column: here the first column is complete, the second has the long gap
    values = _signal(6, 30)
    values[0:20, 1] = np.nan
    data = pd.DataFrame(values[:, :2], columns=list("xy"))
    out = fft_aggregated_nan_safe(data, "variance")
    np.testing.assert_allclose(out.to_numpy(), [numpy_reference(values[20:, i], "variance") for i in range(2)])


def test_nan_safe_without_complete_section_gives_nan():
    data = pd.DataFrame({"x": [np.nan, 1.0, 2.0], "y": [1.0, np.nan, 3.0]}).iloc[[0, 1]]
    assert fft_aggregated_nan_safe(data, "centroid").isna().all()
    assert fft_aggregated_nan_safe(pd.DataFrame({"x": [np.nan] * 5}), "centroid").isna().all()


# --- generic wrappers pass a single aggregate -------------------------------------------------------------------


@pytest.mark.parametrize("name", ["fft_aggregated", "fft_aggregated_nan_safe"])
def test_generic_wrappers_pass_one_aggregate_per_call(name, monkeypatch):
    from dataclasses import replace

    from empkins_macro.feature_extraction import generic
    from empkins_macro.feature_extraction._registry import GENERIC_FEATURES

    seen = []
    spec = GENERIC_FEATURES[name]

    def spy(data, param=None):
        seen.append(param)
        return spec.calculator(data, param)

    # the calculators are bound in the central registry, not looked up in ``base_functions`` at call time
    monkeypatch.setitem(GENERIC_FEATURES, name, replace(spec, calculator=spy))
    getattr(generic, name)(_frame(_signal()), "mvnx_segment", {"vel": ["Head"]}, system="xsens")
    assert seen == AGGREGATES


# --- norm variants ----------------------------------------------------------------------------------------------

NORM_FUNCS = ["fft_aggregated_norm", "fft_aggregated_norm_nan_safe"]
MAIN_NORM_CENTROID = 9.23071598111995  # recorded on main for _signal(8)
MAIN_NORM_VARIANCE = 115.90952378361345


def _norm_func(name):
    from empkins_macro.feature_extraction import base_functions

    return getattr(base_functions, name)


@pytest.mark.parametrize("name", NORM_FUNCS)
@pytest.mark.parametrize("aggregate", AGGREGATES)
def test_norm_values_match_numpy_reference(name, aggregate):
    values = _signal(8)
    out = _norm_func(name)(pd.DataFrame(values, columns=list("xyz")), aggregate)
    assert list(out.index) == ["norm"]
    assert out["norm"] == pytest.approx(numpy_reference(np.linalg.norm(values, axis=1), aggregate), rel=1e-9)


def test_norm_values_unchanged_to_main():
    # values produced by main for ``_signal(8)`` (single aggregate; default was the first aggregate, the centroid)
    data = pd.DataFrame(_signal(8), columns=list("xyz"))
    for name in NORM_FUNCS:
        assert _norm_func(name)(data)["norm"] == pytest.approx(MAIN_NORM_CENTROID, rel=1e-12)
        assert _norm_func(name)(data, "variance")["norm"] == pytest.approx(MAIN_NORM_VARIANCE, rel=1e-12)


@pytest.mark.parametrize("name", NORM_FUNCS)
def test_norm_more_than_one_aggregate_raises(name):
    data = pd.DataFrame(_signal(9), columns=list("xyz"))
    with pytest.raises(ValueError, match="exactly one"):
        _norm_func(name)(data, ["centroid", "variance"])


def test_norm_nan_safe_edge_cases():
    func = _norm_func("fft_aggregated_norm_nan_safe")
    for data in (pd.DataFrame({"x": [], "y": []}, dtype=float), pd.DataFrame({"x": [np.nan] * 5, "y": [1.0] * 5})):
        out = func(data)
        assert list(out.index) == ["norm"] and out.isna().all()
    values = _signal(10, 40)
    values[5, 1] = np.inf
    values[20:23, 0] = np.nan  # longest finite section: rows 23..39
    out = func(pd.DataFrame(values, columns=list("xyz")), "centroid")
    assert out["norm"] == pytest.approx(numpy_reference(np.linalg.norm(values[23:], axis=1), "centroid"))


def test_nan_safe_excludes_inf_rows():
    values = _signal(11, 40)
    values[10, 2] = np.inf  # splits into rows 0..9 and 11..39
    out = fft_aggregated_nan_safe(pd.DataFrame(values, columns=list("xyz")), "centroid")
    np.testing.assert_allclose(out.to_numpy(), [numpy_reference(values[11:, i], "centroid") for i in range(3)])
