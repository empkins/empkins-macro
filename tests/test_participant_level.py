import warnings

import numpy as np
import pandas as pd
import pytest

from empkins_macro.feature_extraction.feature_extraction import relative_to_baseline
from empkins_macro.utils import _metrics

METRICS = ["min_max", "diff_head_tail", "average_decrease", "percent_decrease", "approximation_2d", "slope"]


def _window_data(level: str) -> pd.DataFrame:
    # Vp01: y = 10 - x, Vp02: y = 20 - 2x
    index = pd.MultiIndex.from_product([["Vp01", "Vp02"], range(8)], names=[level, "window_count"])
    x = np.arange(8)
    return pd.DataFrame({"data": np.concatenate([10.0 - x, 20.0 - 2 * x])}, index=index)


def _trial_data(level: str) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([["Vp02", "Vp01"], ["a", "b"], [0, 1, 2]], names=[level, "feature", "trial"])
    return pd.DataFrame({"data": np.arange(12.0) ** 2}, index=index)


def _to_tuple(result):
    return result if isinstance(result, tuple) else (result,)


def _compute(name: str, level: str, **kwargs):
    if name == "relative_to_baseline":
        return (relative_to_baseline(_trial_data(level), ["trial"], **kwargs),)
    return _to_tuple(getattr(_metrics, name)(_window_data(level), **kwargs))


@pytest.mark.parametrize("name", [*METRICS, "relative_to_baseline"])
def test_level_name_does_not_change_results(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        default = _compute(name, "participant")
        explicit = _compute(name, "ID", participant_level="ID")
        explicit_subject = _compute(name, "subject", participant_level="subject")
    with pytest.warns(DeprecationWarning, match="participant_level") as record:
        legacy = _compute(name, "subject")
    assert [w.filename for w in record if "participant_level" in str(w.message)] == [__file__]

    for level, results in {"ID": explicit, "subject": explicit_subject}.items():
        for result, expected in zip(results, default, strict=True):
            assert "participant" in expected.index.names
            pd.testing.assert_frame_equal(result.rename_axis(index={level: "participant"}), expected)
    for result, expected in zip(legacy, explicit_subject, strict=True):
        pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("name", [*METRICS, "relative_to_baseline"])
def test_missing_level_raises(name):
    with pytest.raises(ValueError, match="No index level 'participant'.*participant_level"):
        _compute(name, "ID")
    with pytest.raises(ValueError, match="No index level 'ID'"):
        _compute(name, "participant", participant_level="ID")


def test_participant_is_preferred_over_subject():
    data = _window_data("participant")
    data = data.assign(subject="x").set_index("subject", append=True)
    result = _metrics.min_max(data)
    assert result.index.tolist() == ["Vp01", "Vp02"]


def test_known_values():
    data = _window_data("participant")
    assert _metrics.min_max(data)["min-max"].tolist() == [7.0, 14.0]
    slope, intersect = _metrics.slope(data)
    np.testing.assert_allclose(slope["slope"], [-1, -2])
    np.testing.assert_allclose(intersect["intersect"], [10, 20])


def test_relative_to_baseline_known_values():
    result = relative_to_baseline(_trial_data("participant"), ["trial"])
    assert result.index.names == ["participant", "feature", "trial"]
    assert result["data"].loc[("Vp02", "a")].tolist() == [1.0, 4.0]
    assert result["data"].loc[("Vp01", "b")].tolist() == [19.0, 40.0]
