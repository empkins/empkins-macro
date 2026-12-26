from collections.abc import Sequence

import biopsykit as bp
import numpy as np
import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.feature_extraction._utils import _extract_body_part
from empkins_macro.feature_extraction.body_posture_expert._utils import (
    _INDEX_LEVELS,
    _INDEX_LEVELS_OUT,
    compute_params_from_start_end_time_array,
    start_end_array_indices_to_time,
)
from empkins_macro.utils._types import str_t


def below_threshold(
    data: pd.DataFrame,
    body_part: str_t,
    sampling_rate: float,
    data_format: str | None = "calc",
    channel: str | None = "vel",
    axis: str | None = "norm",
    threshold: float | None = 0.1,
    system: MOTION_CAPTURE_SYSTEM | None = "xsens",
    **kwargs,
) -> pd.DataFrame:
    """Compute the periods in which the velocity is below a fraction of its maximum.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data; its index contains the sample times in seconds.
    body_part : str or list of str
        Body part(s); periods are those in which all are below the threshold.
    sampling_rate : float
        Sampling rate of ``data`` in Hz (required, no default). It must match the index of ``data`` (sample spacing
        ``1 / sampling_rate``); it defines the recording length and the event durations.
    **kwargs
        Further parameters (e.g., ``suffix``); the remaining parameters are described by the signature defaults.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Features ``count_per_min``, ``ratio_percent`` and ``max/mean/std_duration_sec``. All of them are NaN if the
        threshold is undefined for any body part, i.e., if it has no valid sample or its maximum is 0 (constant-zero
        signal).

    Notes
    -----
    Samples in which any axis is NaN are ignored for the maximum. They split periods, and ``count_per_min`` and
    ``ratio_percent`` refer only to the duration of the valid samples (all axes of all body parts available).
    """
    name = "below_threshold"
    if kwargs.get("suffix", False):
        name += f"_{threshold}"

    body_part_name, body_part = _extract_body_part(system=system, body_parts=body_part)
    start_end_below = _below_threshold_per_body_part(data, data_format, body_part, channel, threshold, sampling_rate)

    data_used = data.loc[:, pd.IndexSlice[data_format, list(body_part), channel, :]]
    n_valid = int(np.isfinite(data_used.to_numpy(dtype=float)).all(axis=1).sum())
    out = compute_params_from_start_end_time_array(start_end_below, data, sampling_rate, n_valid)
    out = {(body_part_name, name, channel, axis): out}
    out = pd.concat(out, names=_INDEX_LEVELS)
    out = out.reorder_levels(_INDEX_LEVELS_OUT)

    return pd.DataFrame(out, columns=["data"])


def _below_threshold_per_body_part(
    data: pd.DataFrame,
    data_format: str,
    body_part: Sequence[str],
    channel: str,
    threshold: float,
    sampling_rate: float,
) -> pd.DataFrame | None:
    """Return the periods in which all body parts are below their threshold (None if a threshold is undefined)."""
    below_thres_list = []
    for part in body_part:
        data_slice = data.loc[:, pd.IndexSlice[data_format, [part], channel, :]]
        data_norm = np.linalg.norm(data_slice, axis=1)
        valid = data_norm[np.isfinite(data_norm)]
        if len(valid) == 0 or np.max(valid) == 0:
            return None
        data_below_thres = data_norm < threshold * np.max(valid)
        below_thres_list.append(data_below_thres)

    out = np.array(below_thres_list)
    out = np.sum(out, axis=0) == len(body_part)
    start_end = bp.utils.array_handling.bool_array_to_start_end_array(out)

    return start_end_array_indices_to_time(data, start_end, sampling_rate)
