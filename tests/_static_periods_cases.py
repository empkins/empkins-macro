"""Synthetic inputs for the static-period regression tests (shared with the baseline generator)."""

import numpy as np
import pandas as pd

SAMPLING_RATE = 10.0
WINDOW_SEC = 1
N_SAMPLES = 100  # 10 windows of 10 samples
KWARGS = {"window_sec": WINDOW_SEC, "overlap_percent": 0.5, "threshold": 0.0001}

# per case: {body_part: windows (0-9) that are static}
CASES = {
    "single_one_region": {"a": [2, 3, 4]},
    "single_two_regions": {"a": [1, 2, 6, 7, 8]},
    "single_region_at_end": {"a": [7, 8, 9]},
    "single_nothing_static": {"a": []},
    "single_all_static": {"a": list(range(10))},
    "multi_one_region": {"a": [2, 3, 4, 5], "b": [3, 4, 5, 6]},
    "multi_two_regions": {"a": [0, 1, 2, 5, 6, 7], "b": [1, 2, 3, 6, 7, 8]},
    "multi_region_at_end": {"a": [6, 7, 8, 9], "b": [8, 9]},
    "multi_nothing_static": {"a": [], "b": []},
    "multi_one_empty": {"a": [], "b": [3, 4, 5]},
    "multi_no_intersection": {"a": [1, 2], "b": [5, 6]},
}


def make_data(static_windows: dict[str, list[int]]) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    index = pd.Index(np.arange(N_SAMPLES) / SAMPLING_RATE, name="t")
    cols, values = [], []
    for part, windows in static_windows.items():
        sig = rng.normal(0, 1, size=(N_SAMPLES, 3))
        for w in windows:
            sig[w * 10 : (w + 1) * 10] = 0.0
        values.append(sig)
        cols += [("calc", part, "vel", ax) for ax in "xyz"]
    return pd.DataFrame(np.concatenate(values, axis=1), index=index, columns=pd.MultiIndex.from_tuples(cols))
