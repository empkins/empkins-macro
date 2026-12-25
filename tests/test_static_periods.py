"""Regression test for the static-period detection.

Expected values were generated once with the previous code and BioPsyKit 0.13.2 (inclusive region ends) and are
hard-coded here. BioPsyKit >= 0.15 returns exclusive ends; the result of ``_static_periods_per_body_part`` must not
change.
"""

import pytest

from empkins_macro.feature_extraction.body_posture_expert._static_periods import _static_periods_per_body_part

from ._static_periods_cases import CASES, KWARGS, SAMPLING_RATE, make_data

# (start, end) times of the detected regions
EXPECTED = {
    "single_one_region": ([2.0], [4.9]),
    "single_two_regions": ([1.0, 6.0], [2.9, 8.9]),
    "single_region_at_end": ([7.0], [9.9]),
    # BioPsyKit 0.13.2 returned end=-1 for "nothing static", which wrapped around and reported the whole recording
    # ([0.0], [9.9]) as static. BioPsyKit >= 0.15 returns an empty result; the empty result is the intended behavior.
    "single_nothing_static": ([], []),
    "single_all_static": ([0.0], [9.9]),
    "multi_one_region": ([3.0], [5.8]),
    "multi_two_regions": ([1.0, 6.0], [2.8, 7.8]),
    "multi_region_at_end": ([8.0], [9.8]),
    "multi_nothing_static": ([], []),
    "multi_one_empty": ([], []),
    "multi_no_intersection": ([], []),
}


@pytest.mark.parametrize("case", list(CASES))
def test_static_periods_per_body_part(case):
    static_windows = CASES[case]
    result = _static_periods_per_body_part(
        make_data(static_windows),
        "calc",
        list(static_windows),
        "vel",
        SAMPLING_RATE,
        KWARGS["window_sec"],
        KWARGS["overlap_percent"],
        KWARGS["threshold"],
    )
    start, end = EXPECTED[case]
    assert list(result["start"]) == pytest.approx(start)
    assert list(result["end"]) == pytest.approx(end)
