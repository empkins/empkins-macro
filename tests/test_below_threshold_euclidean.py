"""Regression tests for the region detection of ``below_threshold`` and ``euclidean_distance``.

Regions are half-open ``[start, end)`` in seconds and the period features use the real sampling rate (10 Hz here).
The expected values are hard-coded and were re-pinned deliberately for this correction (before: end = time of the last
sample inside the region, and a hard-coded 60 Hz in the feature calculation). Only cases with at least one region are
covered; "nothing detected" is in ``test_nothing_detected.py``.
"""

import pytest

from empkins_macro.feature_extraction.body_posture_expert._below_threshold import BelowThreshold
from empkins_macro.feature_extraction.body_posture_expert._euclidean_distance import euclidean_distance

from ._threshold_cases import (
    BELOW_CASES,
    BELOW_THRESHOLD,
    EUCLID_CASES,
    EUCLID_THRESHOLD,
    SAMPLING_RATE,
    make_below_data,
    make_euclid_data,
)

BELOW_EXPECTED = {
    "single_one_region": ([2.0], [5.0]),
    "single_two_regions": ([1.0, 6.0], [3.0, 9.0]),
    "single_region_at_start": ([0.0], [2.5]),
    "single_region_at_end": ([7.0], [10.0]),
    "multi_overlapping": ([3.0, 8.0], [6.0, 9.0]),
    "multi_region_at_end": ([6.0], [10.0]),
}

_NAN = float("nan")
# metric -> value, in output order
EUCLID_EXPECTED = {
    "one_region": [71.5, 43.53446910208048, 6.0, 30.0, 3.0, 3.0, _NAN],
    "two_regions": [52.5, 47.5, 12.0, 50.0, 3.0, 2.5, 0.7071067811865476],
    "region_at_start": [76.25, 41.13620667976084, 6.0, 25.0, 2.5, 2.5, _NAN],
    "region_at_end": [71.5, 43.53446910208048, 6.0, 30.0, 3.0, 3.0, _NAN],
}
EUCLID_METRICS = [
    "mean",
    "std",
    "count_per_min",
    "ratio_percent",
    "max_duration_sec",
    "mean_duration_sec",
    "std_duration_sec",
]


@pytest.mark.parametrize("case", list(BELOW_CASES))
def test_below_threshold(case):
    low = BELOW_CASES[case]
    feature = BelowThreshold(body_parts=[list(low)], data_format="calc", channel="vel", threshold=BELOW_THRESHOLD)
    result = feature.extract(make_below_data(low), system="xsens", sampling_rate_hz=SAMPLING_RATE).periods_
    start, end = BELOW_EXPECTED[case]
    assert list(result["start"]) == pytest.approx(start)
    assert list(result["end"]) == pytest.approx(end)


@pytest.mark.parametrize("case", list(EUCLID_CASES))
def test_euclidean_distance(case):
    data = make_euclid_data(EUCLID_CASES[case])
    result = euclidean_distance(data, ["a", "b"], SAMPLING_RATE, distance_thres=EUCLID_THRESHOLD)
    assert list(result.index.get_level_values("metric")) == EUCLID_METRICS
    assert list(result["data"]) == pytest.approx(EUCLID_EXPECTED[case], nan_ok=True)
