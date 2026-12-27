"""Missing samples in ``zero_crossings`` and ``mean_crossings_norm``.

Before, a missing sample counted as "not above the threshold", so every gap within a section above it added two crossings.
"""

import numpy as np
import pandas as pd
import pytest

from empkins_macro.feature_extraction import GenericFeatures
from empkins_macro.feature_extraction.base_functions import mean_crossings_norm, zero_crossings

from ._expert_cases import make_motion

NAN = float("nan")


def _frame(**axes) -> pd.DataFrame:
    columns = pd.MultiIndex.from_product([["Head"], ["vel"], list(axes)], names=["body_part", "channel", "axis"])
    return pd.DataFrame(np.column_stack(list(axes.values())).astype(float), columns=columns)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1, 2, 3, 4], 0),
        ([1, NAN, 3, 4], 0),  # before: 2
        ([1, NAN, NAN, 4], 0),  # before: 2
        ([NAN, 2, 3, NAN], 0),  # before: 2
        ([-1, NAN, -3, -4], 0),
        ([1, NAN, -3, -4], 1),  # the sign changes within the gap
        ([-1, NAN, 3, NAN, 4], 1),  # before: 3
        ([1, -1, NAN, 1, NAN, 1], 2),  # before: 4
        ([NAN, NAN, 5, NAN], 0),  # a single valid sample; before: 2
        ([NAN, NAN, NAN, NAN], NAN),  # undefined; before: 0
    ],
)
def test_zero_crossings(values, expected):
    assert zero_crossings(_frame(x=values)).tolist() == pytest.approx([expected], nan_ok=True)


def test_zero_crossings_axes_are_independent():
    result = zero_crossings(_frame(x=[1, NAN, 1, -1], y=[1, -1, 1, -1], z=[NAN] * 4))
    assert result.index.tolist() == ["x", "y", "z"]
    assert result.tolist() == pytest.approx([1, 3, NAN], nan_ok=True)


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        ([3, 3, 3, 1, 1, 1], [0] * 6, 1),
        ([3, NAN, 3, 1, 1, 1], [0] * 6, 1),  # before: 3
        ([3, 3, 3, 1, 1, 1], [0, NAN, 0, 0, 0, 0], 1),  # a sample needs all axes; before: 3
        ([3, 3, NAN, 1, 1, 1], [0] * 6, 1),  # the norm crosses its mean within the gap
        ([NAN] * 6, [0] * 6, NAN),  # undefined; before: 0
    ],
)
def test_mean_crossings_norm(x, y, expected):
    result = mean_crossings_norm(_frame(x=x, y=y))
    assert result.index.tolist() == ["norm"]
    assert result.tolist() == pytest.approx([expected], nan_ok=True)


@pytest.mark.parametrize("function", [zero_crossings, mean_crossings_norm])
def test_missing_samples_equal_removed_samples(function):
    rng = np.random.default_rng(5)
    data = _frame(**{axis: rng.normal(size=300) for axis in "xyz"})
    rows = rng.choice(300, size=40, replace=False)
    missing = data.copy()
    missing.iloc[rows] = np.nan
    pd.testing.assert_series_equal(function(missing), function(data.drop(index=rows)))


def test_generic_features_with_gaps():
    """Isolated missing samples of a slow, always positive signal do not add crossings (before: 2 per gap)."""
    motion = make_motion()
    head = [column for column in motion.columns if column[1:3] == ("Head", "vel")]
    time = motion.index.to_numpy()
    motion[head] = np.column_stack([2 + np.sin(2 * np.pi * 0.5 * time + 0.1)] * 3)
    features = GenericFeatures(
        ["zero_crossings", "mean_crossings_norm"], data_format="mvnx_segment", channels=["vel"], body_parts=["Head"]
    )
    complete = features.clone().extract(motion, system="xsens").features_
    motion.loc[motion.index[[20, 200, 201, 400]], head] = np.nan
    gaps = features.clone().extract(motion, system="xsens").features_
    pd.testing.assert_frame_equal(gaps, complete)
    values = complete["data"].droplevel(["feature_type", "body_part", "channel", "metric"])
    assert values.to_dict() == {
        ("mean_crossing", "norm"): 10.0,
        ("zero_crossing", "x"): 0.0,
        ("zero_crossing", "y"): 0.0,
        ("zero_crossing", "z"): 0.0,
    }
