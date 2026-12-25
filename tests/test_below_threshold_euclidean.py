"""Regression tests for the region detection of ``below_threshold`` and ``euclidean_distance``.

Expected values were generated once with the previous code and BioPsyKit 0.13.2 and are hard-coded here. They must
stay identical with BioPsyKit >= 0.15 (exclusive region ends). Only cases with at least one region are covered.
"""

import pytest

from empkins_macro.feature_extraction.body_posture_expert._below_threshold import _below_threshold_per_body_part
from empkins_macro.feature_extraction.body_posture_expert._euclidean_distance import euclidean_distance

from ._threshold_cases import (
    BELOW_CASES,
    BELOW_THRESHOLD,
    EUCLID_CASES,
    EUCLID_THRESHOLD,
    make_below_data,
    make_euclid_data,
)

BELOW_EXPECTED = {
    "single_one_region": ([2.0], [4.9]),
    "single_two_regions": ([1.0, 6.0], [2.9, 8.9]),
    "single_region_at_start": ([0.0], [2.4]),
    "single_region_at_end": ([7.0], [9.9]),
    "multi_overlapping": ([3.0, 8.0], [5.9, 8.9]),
    "multi_region_at_end": ([6.0], [9.9]),
}

_NAN = float("nan")
# metric -> value, in output order
EUCLID_EXPECTED = {
    "one_region": [71.5, 43.53446910208048, 36.0, 174.00000000000003, 2.9000000000000004, 2.9000000000000004, _NAN],
    "two_regions": [52.5, 47.5, 72.0, 288.00000000000006, 2.9000000000000004, 2.4000000000000004, 0.7071067811865478],
    "region_at_start": [76.25, 41.13620667976084, 36.0, 144.0, 2.4, 2.4, _NAN],
    "region_at_end": [71.5, 43.53446910208048, 36.0, 174.00000000000003, 2.9000000000000004, 2.9000000000000004, _NAN],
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
def test_below_threshold_per_body_part(case):
    low = BELOW_CASES[case]
    result = _below_threshold_per_body_part(make_below_data(low), "calc", list(low), "vel", BELOW_THRESHOLD)
    start, end = BELOW_EXPECTED[case]
    assert list(result["start"]) == pytest.approx(start)
    assert list(result["end"]) == pytest.approx(end)


@pytest.mark.parametrize("case", list(EUCLID_CASES))
def test_euclidean_distance(case):
    result = euclidean_distance(make_euclid_data(EUCLID_CASES[case]), ["a", "b"], distance_thres=EUCLID_THRESHOLD)
    assert list(result.index.get_level_values("metric")) == EUCLID_METRICS
    assert list(result["data"]) == pytest.approx(EUCLID_EXPECTED[case], nan_ok=True)
