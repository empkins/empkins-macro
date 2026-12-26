"""Regression test for the static-period detection.

Regions are half-open ``[start, end)`` in seconds (BioPsyKit >= 0.15 returns exclusive ends), so the end of a region is
the time of the first sample after it. Before, the end was the time of the last sample *inside* the region (one sample
too early) and, for several body parts, one more sample was lost in the intersection. The expected values are
hard-coded and were re-pinned deliberately for this correction.
"""

import pytest

from empkins_macro.feature_extraction.body_posture_expert._static_periods import StaticPeriods

from ._static_periods_cases import CASES, KWARGS, SAMPLING_RATE, make_data

# (start, end) times of the detected regions (end exclusive, 10 Hz: one sample = 0.1 s)
EXPECTED = {
    "single_one_region": ([2.0], [5.0]),
    "single_two_regions": ([1.0, 6.0], [3.0, 9.0]),
    "single_region_at_end": ([7.0], [10.0]),
    # BioPsyKit 0.13.2 returned end=-1 for "nothing static", which wrapped around and reported the whole recording
    # as static. BioPsyKit >= 0.15 returns an empty result; the empty result is the intended behavior.
    "single_nothing_static": ([], []),
    "single_all_static": ([0.0], [10.0]),
    "multi_one_region": ([3.0], [6.0]),
    "multi_two_regions": ([1.0, 6.0], [3.0, 8.0]),
    "multi_region_at_end": ([8.0], [10.0]),
    "multi_nothing_static": ([], []),
    "multi_one_empty": ([], []),
    "multi_no_intersection": ([], []),
}


@pytest.mark.parametrize("case", list(CASES))
def test_static_periods(case):
    static_windows = CASES[case]
    feature = StaticPeriods(
        body_parts=[list(static_windows)],
        data_format="calc",
        channel="vel",
        window_sec=KWARGS["window_sec"],
        overlap_fraction=KWARGS["overlap_percent"],
        threshold=KWARGS["threshold"],
    )
    result = feature.extract(make_data(static_windows), system="xsens", sampling_rate_hz=SAMPLING_RATE).periods_
    start, end = EXPECTED[case]
    assert list(result["start"]) == pytest.approx(start)
    assert list(result["end"]) == pytest.approx(end)
