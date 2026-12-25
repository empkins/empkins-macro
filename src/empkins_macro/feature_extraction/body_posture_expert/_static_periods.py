from collections.abc import Sequence

import numpy as np
import pandas as pd
from biopsykit.signals.imu.static_moment_detection import find_static_moments
from biopsykit.utils.array_handling import bool_array_to_start_end_array

from empkins_macro.feature_extraction._utils import _extract_body_part
from empkins_macro.feature_extraction.body_posture_expert._utils import (
    _INDEX_LEVELS,
    _INDEX_LEVELS_OUT,
    compute_params_from_start_end_time_array,
    start_end_array_indices_to_time,
)
from empkins_macro.utils._types import str_t


def static_periods(
    data: pd.DataFrame,
    body_part: str_t,
    sampling_rate: float,
    data_format: str | None = "calc",
    channel: str | None = "vel",
    axis: str | None = "norm",
    window_sec: int | None = 1,
    overlap_percent: float | None = 0.5,
    threshold: float | None = 0.0001,
    system: str | None = "xsens",
    **kwargs,
) -> pd.DataFrame:
    name = "static_periods"
    if kwargs.get("suffix", False):
        for val in [window_sec, overlap_percent, threshold]:
            name += f"_{np.format_float_positional(val)}"

    body_part_name, body_part = _extract_body_part(system=system, body_parts=body_part)

    static_periods_start_end = _static_periods_per_body_part(
        data,
        data_format,
        body_part,
        channel,
        sampling_rate,
        window_sec,
        overlap_percent,
        threshold,
    )

    out = compute_params_from_start_end_time_array(static_periods_start_end, data, sampling_rate)
    out = {(body_part_name, name, channel, axis): out}
    out = pd.concat(out, names=_INDEX_LEVELS)
    out = out.reorder_levels(_INDEX_LEVELS_OUT)

    return pd.DataFrame(out, columns=["data"])


def _static_periods_per_body_part(
    data: pd.DataFrame,
    data_format: str,
    body_part: Sequence[str],
    channel: str,
    sampling_rate: float,
    window_sec: int,
    overlap_percent: float,
    threshold: float,
) -> pd.DataFrame:
    # find_static_moments (BioPsyKit >= 0.15) returns half-open regions [start, end); combine all body parts as a
    # mask AND and convert the common regions to times.
    mask = np.ones(len(data), dtype=bool)
    for part in body_part:
        data_slice = data.loc[:, pd.IndexSlice[data_format, [part], channel, :]]
        sp_arr = find_static_moments(
            data_slice,
            window_sec=window_sec,
            overlap_percent=overlap_percent,
            sampling_rate=sampling_rate,
            threshold=threshold,
        )
        part_mask = np.zeros(len(data), dtype=bool)
        for start, end in sp_arr[["start", "end"]].to_numpy(dtype=int):
            part_mask[start:end] = True
        mask &= part_mask

    bounds = bool_array_to_start_end_array(mask)
    return start_end_array_indices_to_time(data, bounds, sampling_rate)
