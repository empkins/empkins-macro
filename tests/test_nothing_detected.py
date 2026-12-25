"""If no period is detected at all, the features are explicit values (0 / 0 / NaN) with the usual output form.

Before (BioPsyKit < 0.15 returned a ``[[0, 0]]`` / ``end=-1`` marker for "nothing found") this case was counted as
"100 % of the recording" being one period.
"""

import numpy as np
import pandas as pd
import pytest

from empkins_macro.feature_extraction.body_posture_expert._below_threshold import below_threshold
from empkins_macro.feature_extraction.body_posture_expert._euclidean_distance import euclidean_distance
from empkins_macro.feature_extraction.body_posture_expert._static_periods import static_periods

from ._static_periods_cases import KWARGS, SAMPLING_RATE, make_data
from ._threshold_cases import BELOW_THRESHOLD, EUCLID_THRESHOLD, make_below_data, make_euclid_data

PERIOD_METRICS = ["count_per_min", "ratio_percent", "max_duration_sec", "mean_duration_sec", "std_duration_sec"]
INDEX_NAMES = ["body_part", "channel", "type", "metric", "axis"]


def _check(out: pd.DataFrame, metrics: list[str], body_part: str, name: str, channel: str):
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["data"]
    assert list(out.index.names) == INDEX_NAMES
    assert list(out.index.get_level_values("metric")) == metrics
    assert set(out.index.get_level_values("body_part")) == {body_part}
    assert set(out.index.get_level_values("type")) == {name}
    assert set(out.index.get_level_values("channel")) == {channel}
    values = out["data"].astype(float)
    n = len(PERIOD_METRICS)
    assert list(values.iloc[-n:-3]) == [0.0, 0.0]
    assert values.iloc[-3:].isna().all()


STATIC_CASES = {
    "single": {"a": []},
    "multi_all_empty": {"a": [], "b": []},
    "multi_one_empty": {"a": [], "b": [3, 4, 5]},
}
BELOW_CASES = {
    "single": {"a": []},
    "multi_all_empty": {"a": [], "b": []},
    "multi_one_empty": {"a": [], "b": [(10, 50)]},
}


@pytest.mark.parametrize("windows", STATIC_CASES.values(), ids=list(STATIC_CASES))
def test_static_periods_nothing_static(windows):
    """No (common) static period: explicit 0 / 0 / NaN values in the usual output form."""
    parts = list(windows)
    out = static_periods(make_data(windows), parts, SAMPLING_RATE, data_format="calc", channel="vel", **KWARGS)
    _check(out, PERIOD_METRICS, "_".join(parts), "static_periods", "vel")


@pytest.mark.parametrize("low_ranges", BELOW_CASES.values(), ids=list(BELOW_CASES))
def test_below_threshold_nothing_below(low_ranges):
    """Never (jointly) below the threshold: explicit 0 / 0 / NaN values in the usual output form."""
    parts = list(low_ranges)
    out = below_threshold(make_below_data(low_ranges), parts, SAMPLING_RATE, threshold=BELOW_THRESHOLD)
    _check(out, PERIOD_METRICS, "_".join(parts), "below_threshold", "vel")


def test_euclidean_distance_nothing_below():
    """Distance never below the threshold: the five period rows are present with 0 / 0 / NaN."""
    data = make_euclid_data([])
    out = euclidean_distance(data, ["a", "b"], SAMPLING_RATE, distance_thres=EUCLID_THRESHOLD)
    _check(out, ["mean", "std", *PERIOD_METRICS], "a_b", "euclidean_distance", "pos_global")
    assert out["data"].iloc[0] == pytest.approx(100.0)
    assert out["data"].iloc[1] == pytest.approx(0.0)
    assert np.isfinite(out["data"].iloc[:4]).all()
