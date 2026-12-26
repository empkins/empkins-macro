from collections.abc import Sequence

import numpy as np
import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.feature_extraction.body_posture_expert._base import (
    _BaseMotionEventFeature,
    _to_function_output,
    _warn_ignored_arguments,
)
from empkins_macro.utils._types import str_t


class BelowThreshold(_BaseMotionEventFeature):
    """Periods in which the movement of one or several body parts is small relative to its maximum.

    A sample is below the threshold if the vector norm of the channel is smaller than ``threshold`` times the largest
    norm of the same body part in the recording. For several body parts, only the samples that are below the threshold
    for all of them count.

    Parameters
    ----------
    body_part : str or list of str
        Body part, body-part group (e.g. ``"UpperExtremities"``), or list of body parts.
    data_format : str
        Data format to select from the data.
    channel : str
        Channel to evaluate, e.g. ``"vel"``.
    threshold : float
        Fraction of the maximum norm; ``0.1`` is 10 % of the maximum.

    Other Parameters
    ----------------
    data
        The motion data passed to :meth:`extract`.
    system
        The motion capture system passed to :meth:`extract`.
    sampling_rate_hz
        The sampling rate passed to :meth:`extract` (required).

    Attributes
    ----------
    periods_ : :class:`~pandas.DataFrame`
        One row per period with ``start`` and ``end`` in seconds. The end is exclusive.
    features_ : :class:`~pandas.DataFrame`
        ``count_per_min``, ``ratio_percent`` and ``max/mean/std_duration_sec`` of the periods. Without any period,
        count and ratio are 0 and the durations NaN. All features are NaN if the threshold is undefined for any body
        part, i.e., if it has no valid sample or its maximum is 0 (constant-zero signal).

    Notes
    -----
    Samples in which any axis is NaN are ignored for the maximum. They split periods, and ``count_per_min`` and
    ``ratio_percent`` refer only to the duration of the valid samples (all axes of all body parts available).

    """

    _feature_name = "below_threshold"

    threshold: float

    def __init__(
        self,
        *,
        body_part: str | Sequence[str],
        data_format: str = "calc",
        channel: str = "vel",
        threshold: float = 0.1,
    ) -> None:
        self.body_part = body_part
        self.data_format = data_format
        self.channel = channel
        self.threshold = threshold

    def _detect(
        self,
        data: pd.DataFrame,
        body_parts: Sequence[str],
        sampling_rate_hz: float,  # noqa: ARG002
    ) -> tuple[np.ndarray | None, int]:
        below = np.ones(len(data), dtype=bool)
        valid = np.ones(len(data), dtype=bool)
        defined = True
        for part in body_parts:
            norm = np.linalg.norm(data.loc[:, pd.IndexSlice[self.data_format, [part], self.channel, :]], axis=1)
            part_valid = np.isfinite(norm)
            valid &= part_valid
            maximum = np.max(norm[part_valid], initial=0)
            defined = defined and maximum > 0
            below &= norm < self.threshold * maximum
        return below if defined else None, int(valid.sum())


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

    Thin wrapper around :class:`BelowThreshold`, which also gives access to the detected periods.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data; its index contains the sample times in seconds.
    body_part : str or list of str
        Body part(s); periods are those in which all are below the threshold.
    sampling_rate : float
        Sampling rate of ``data`` in Hz (required, no default). It must match the index of ``data`` (sample spacing
        ``1 / sampling_rate``); it defines the recording length and the event durations.
    data_format, channel, threshold
        See :class:`BelowThreshold`.
    axis : str
        Label of the index level ``axis``. The vector norm is used in any case.
    system : str
        Motion capture system.
    **kwargs
        ``suffix=True`` appends the threshold to the feature name. Other keyword arguments are ignored with a
        ``UserWarning``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Features ``count_per_min``, ``ratio_percent`` and ``max/mean/std_duration_sec``.

    """
    _warn_ignored_arguments("below_threshold", kwargs, known=("suffix",))
    name = f"below_threshold_{threshold}" if kwargs.get("suffix", False) else "below_threshold"
    feature = BelowThreshold(body_part=body_part, data_format=data_format, channel=channel, threshold=threshold)
    feature = feature.extract(data, system=system, sampling_rate_hz=sampling_rate)
    return _to_function_output(feature.features_, type_name=name, axis=axis)
