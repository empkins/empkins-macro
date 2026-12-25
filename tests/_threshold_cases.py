"""Synthetic inputs for the below-threshold / euclidean-distance regression tests (shared with the baseline generator)."""

import numpy as np
import pandas as pd

# NOTE: ``compute_params_from_start_end_time_array`` always assumes 60 Hz because ``sampling_rate`` is not passed through
# by the feature functions. The pinned ratios above 100 % in the regression tests result from these 10 Hz test data.
# Fixing this would change results and is not part of this PR.
N_SAMPLES = 100
SAMPLING_RATE = 10.0

# below_threshold: per case {body_part: sample ranges (start, stop) that are "low" (below threshold)}
BELOW_CASES = {
    "single_one_region": {"a": [(20, 50)]},
    "single_two_regions": {"a": [(10, 30), (60, 90)]},
    "single_region_at_start": {"a": [(0, 25)]},
    "single_region_at_end": {"a": [(70, 100)]},
    "multi_overlapping": {"a": [(10, 60), (80, 100)], "b": [(30, 90)]},
    "multi_region_at_end": {"a": [(40, 100)], "b": [(60, 100)]},
}
BELOW_THRESHOLD = 0.1

# euclidean_distance: per case sample ranges where the distance of the two body parts is small
EUCLID_CASES = {
    "one_region": [(20, 50)],
    "two_regions": [(10, 30), (60, 90)],
    "region_at_start": [(0, 25)],
    "region_at_end": [(70, 100)],
}
EUCLID_THRESHOLD = 20


def _index() -> pd.Index:
    return pd.Index(np.arange(N_SAMPLES) / SAMPLING_RATE, name="t")


def make_below_data(low_ranges: dict[str, list[tuple[int, int]]]) -> pd.DataFrame:
    cols, values = [], []
    for part, ranges in low_ranges.items():
        sig = np.ones((N_SAMPLES, 3))
        for start, stop in ranges:
            sig[start:stop] = 0.0
        values.append(sig)
        cols += [("calc", part, "vel", ax) for ax in "xyz"]
    names = ["data_format", "body_part", "channel", "axis"]
    return pd.DataFrame(
        np.concatenate(values, axis=1), index=_index(), columns=pd.MultiIndex.from_tuples(cols, names=names)
    )


def make_euclid_data(small_ranges: list[tuple[int, int]]) -> pd.DataFrame:
    dist = np.full(N_SAMPLES, 100.0)
    for start, stop in small_ranges:
        dist[start:stop] = 5.0
    zeros = np.zeros(N_SAMPLES)
    values = {
        ("global_pose", "a", "pos_global", "x"): zeros,
        ("global_pose", "a", "pos_global", "y"): zeros,
        ("global_pose", "a", "pos_global", "z"): zeros,
        ("global_pose", "b", "pos_global", "x"): dist,
        ("global_pose", "b", "pos_global", "y"): zeros,
        ("global_pose", "b", "pos_global", "z"): zeros,
    }
    names = ["data_format", "body_part", "channel", "axis"]
    df = pd.DataFrame(values, index=_index())
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=names)
    return df
