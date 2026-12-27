from collections.abc import Sequence

import numpy as np
import pandas as pd
from biopsykit.signals.imu.static_moment_detection import find_static_moments
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.feature_extraction._body_parts import BodyParts, resolve_body_parts
from empkins_macro.feature_extraction.body_posture_expert._base import (
    _as_single_element,
    _BaseMotionEventFeature,
    _to_function_output,
    _warn_ignored_arguments,
)
from empkins_macro.utils._types import str_t


class StaticPeriods(_BaseMotionEventFeature):
    """Periods in which body parts do not move.

    A window is static if the variance of the vector norm of the channel does not exceed ``threshold``. For a group of
    body parts, only the samples that are static for all of them count.

    Parameters
    ----------
    body_parts : list
        Every element gives its own result: a body part (``"Head"``), a body-part group (``"UpperExtremities"``), or a
        list of body parts that form one group (``["LeftHand", "RightHand"]``, label ``LeftHand_RightHand``).
    data_format : str
        Data format to select from the data.
    channel : str
        Channel to evaluate, e.g. ``"vel"`` or ``"ang_vel"``.
    window_sec : float
        Window length in seconds.
    overlap_fraction : float or None
        Overlap of consecutive windows as a fraction in ``[0, 1)``; ``0.5`` is an overlap of 50 %. ``None`` moves the
        window by one sample.
    threshold : float
        Largest variance of a static window, in the squared unit of the channel.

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
        One row per static period with ``start`` and ``end`` in seconds. The end is exclusive. The index levels are
        ``body_part`` (label) and ``period`` (0, 1, ... per label); a label without periods has no rows.
    features_ : :class:`~pandas.DataFrame`
        ``count_per_min``, ``ratio_percent`` and ``max/mean/std_duration_sec`` of the periods. Without any period,
        count and ratio are 0 and the durations NaN.

    Examples
    --------
    The head on its own, and both hands together:

    >>> feature = StaticPeriods(body_parts=["Head", ["LeftHand", "RightHand"]], data_format="mvnx_segment")
    >>> feature = feature.extract(data, system="xsens", sampling_rate_hz=60)  # doctest: +SKIP
    >>> feature.periods_.loc["LeftHand_RightHand"]  # doctest: +SKIP

    """

    _feature_name = "static_periods"

    body_parts: BodyParts
    window_sec: float
    overlap_fraction: float | None
    threshold: float

    def __init__(
        self,
        *,
        body_parts: BodyParts,
        data_format: str = "calc",
        channel: str = "vel",
        window_sec: float = 1,
        overlap_fraction: float | None = 0.5,
        threshold: float = 0.0001,
    ) -> None:
        self.body_parts = body_parts
        self.data_format = data_format
        self.channel = channel
        self.window_sec = window_sec
        self.overlap_fraction = overlap_fraction
        self.threshold = threshold

    def _resolve(self, system: MOTION_CAPTURE_SYSTEM) -> list[tuple[str, list[str]]]:
        return resolve_body_parts(self.body_parts, system)

    def _detect(
        self,
        data: pd.DataFrame,
        label: str,  # noqa: ARG002
        parts: Sequence[str],
        sampling_rate_hz: float,
    ) -> tuple[np.ndarray, None]:
        if self.window_sec <= 0:
            raise ValueError(f"window_sec must be positive, got {self.window_sec}.")
        if self.overlap_fraction is not None and not 0 <= self.overlap_fraction < 1:
            raise ValueError(f"overlap_fraction must be in [0, 1), e.g. 0.5 for 50 %, got {self.overlap_fraction}.")
        mask = np.ones(len(data), dtype=bool)
        for part in parts:
            # half-open regions [start, end)
            regions = find_static_moments(
                data.loc[:, pd.IndexSlice[self.data_format, [part], self.channel, :]],
                window_sec=self.window_sec,
                overlap_percent=self.overlap_fraction,  # BioPsyKit reads values <= 1 as a fraction
                sampling_rate=sampling_rate_hz,
                threshold=self.threshold,
            )
            part_mask = np.zeros(len(data), dtype=bool)
            for start, end in regions[["start", "end"]].to_numpy(dtype=int):
                part_mask[start:end] = True
            mask &= part_mask
        return mask, None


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
    """Compute the periods in which all body parts are static.

    Thin wrapper around :class:`StaticPeriods`, which also gives access to the detected periods.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data; its index contains the sample times in seconds.
    body_part : str or list of str
        Body part(s); periods are those in which all are static.
    sampling_rate : float
        Sampling rate of ``data`` in Hz.
    data_format, channel, window_sec, threshold
        See :class:`StaticPeriods`.
    axis : str
        Label of the index level ``axis``. The vector norm is used in any case.
    overlap_percent : float
        Window overlap. Values up to 1 are read as a fraction (``0.5`` = 50 %), larger values as percent.
    system : str
        Motion capture system.
    **kwargs
        ``suffix=True`` appends the window length, overlap, and threshold to the feature name. Other keyword arguments
        are ignored with a ``UserWarning``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Features ``count_per_min``, ``ratio_percent`` and ``max/mean/std_duration_sec``.

    """
    _warn_ignored_arguments("static_periods", kwargs, known=("suffix",))
    name = "static_periods"
    if kwargs.get("suffix", False):
        for val in [window_sec, overlap_percent, threshold]:
            name += f"_{np.format_float_positional(val)}"
    if overlap_percent is not None and overlap_percent > 1:
        overlap_percent = overlap_percent / 100
    feature = StaticPeriods(
        body_parts=_as_single_element(body_part),
        data_format=data_format,
        channel=channel,
        window_sec=window_sec,
        overlap_fraction=overlap_percent,
        threshold=threshold,
    ).extract(data, system=system, sampling_rate_hz=sampling_rate)
    return _to_function_output(feature.features_, type_name=name, axis=axis)
