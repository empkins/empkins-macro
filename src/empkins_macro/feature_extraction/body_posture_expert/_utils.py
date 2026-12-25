from collections.abc import Sequence

import numpy as np
import pandas as pd

_INDEX_LEVELS: Sequence[str] = ["body_part", "type", "channel", "axis", "metric"]
_INDEX_LEVELS_OUT: Sequence[str] = ["body_part", "channel", "type", "metric", "axis"]


def start_end_array_indices_to_time(data: pd.DataFrame, start_end: np.ndarray) -> pd.DataFrame:
    if len(start_end) == 0:
        return pd.DataFrame(columns=["start", "end"])
    # end indices are *inclusive*!
    start_end[:, 1] -= 1

    out = pd.DataFrame({"start": data.iloc[start_end[:, 0]].index, "end": data.iloc[start_end[:, 1]].index})

    return out


def compute_params_from_start_end_time_array(
    start_end: pd.DataFrame, data: pd.DataFrame, sampling_rate: float = 60
) -> pd.Series:
    data_len = len(data) / sampling_rate
    if len(start_end) == 0:
        # no period detected at all: explicit values with the same output form
        return pd.Series(
            {
                "count_per_min": 0.0,
                "ratio_percent": 0.0,
                "max_duration_sec": np.nan,
                "mean_duration_sec": np.nan,
                "std_duration_sec": np.nan,
            }
        )
    start_end_duration = start_end.diff(axis=1)["end"]

    dict_out = {
        "count_per_min": (60 * len(start_end_duration)) / data_len,
        "ratio_percent": 100 * (np.sum(start_end_duration) / data_len),
        "max_duration_sec": start_end_duration.max(),
        "mean_duration_sec": start_end_duration.mean(),
        "std_duration_sec": start_end_duration.std(),
        # "longer_than_3sec": start_end_duration[start_end_duration > 3].count(),
    }

    return pd.Series(dict_out)
