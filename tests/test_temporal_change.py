import numpy as np
import pandas as pd
import pytest

from empkins_macro.feature_extraction import extract_temporal_features
from empkins_macro.feature_extraction.temporal_change._temporal_change import (
    diff_head_tail,
    linefit_1d,
    linefit_1d_half,
    polyfit_2d,
    polyfit_2d_half,
)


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
    out = extract_temporal_features(data, ["linefit_1d"])
    values = out["data"]
    a1 = values[values.index.get_level_values("temporal_change") == "linefit_a1"]
    a0 = values[values.index.get_level_values("temporal_change") == "linefit_a0"]
    assert a1.iloc[0] == pytest.approx(3.0)
    assert a0.iloc[0] == pytest.approx(2.0)
