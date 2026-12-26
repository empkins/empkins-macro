from collections.abc import Sequence

import numpy as np
import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.feature_extraction._body_parts import resolve_pairs
from empkins_macro.feature_extraction.base_functions import euclidean_distance as distance
from empkins_macro.feature_extraction.body_posture_expert._base import (
    _BaseMotionEventFeature,
    _to_function_output,
    _warn_ignored_arguments,
)


class EuclideanDistance(_BaseMotionEventFeature):
    """Distance of pairs of body parts and the periods in which they are close to each other.

    Parameters
    ----------
    pairs : list of list of str
        Every element consists of the two body parts between which the distance is computed and gives its own result,
        e.g. ``[["LeftHand", "RightHand"], ["LeftHand", "Head"]]``. The label is ``LeftHand_RightHand``.
    data_format : str
        Data format to select from the data.
    channel : str
        Position channel, e.g. ``"pos"``.
    distance_thres : float
        The body parts are close if their distance is smaller than this value, in the unit of the channel. The default
        is meant for centimeters (Perception Neuron); Xsens positions are in meters.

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
    distance_ : :class:`~pandas.DataFrame`
        Distance of every sample with one column per pair label. The index is the index of the data (in seconds, as
        ``periods_``, if the data have a :class:`~pandas.DatetimeIndex`).
    periods_ : :class:`~pandas.DataFrame`
        One row per period below ``distance_thres`` with ``start`` and ``end`` in seconds. The end is exclusive. The
        index levels are ``body_part`` (label of the pair) and ``period`` (0, 1, ... per label); a label without periods
        has no rows.
    features_ : :class:`~pandas.DataFrame`
        ``mean`` and ``std`` of the distance, followed by ``count_per_min``, ``ratio_percent`` and
        ``max/mean/std_duration_sec`` of the periods. Without any period, count and ratio are 0 and the durations NaN.

    Notes
    -----
    Samples in which any axis of either body part is NaN are ignored for the mean and std. They split periods, and
    ``count_per_min`` and ``ratio_percent`` refer only to the duration of the valid samples. All features are NaN if
    there is no valid sample.

    """

    _feature_name = "euclidean_distance"

    pairs: Sequence[Sequence[str]]
    distance_thres: float

    distance_: pd.DataFrame

    def __init__(
        self,
        *,
        pairs: Sequence[Sequence[str]],
        data_format: str = "global_pose",
        channel: str = "pos_global",
        distance_thres: float = 20,
    ) -> None:
        self.pairs = pairs
        self.data_format = data_format
        self.channel = channel
        self.distance_thres = distance_thres

    def _resolve(self, system: MOTION_CAPTURE_SYSTEM) -> list[tuple[str, list[str]]]:  # noqa: ARG002
        return resolve_pairs(self.pairs)

    def _compute(
        self, data: pd.DataFrame, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None
    ) -> pd.DataFrame:
        distances = {
            label: distance(data, pair, self.data_format, self.channel)["data"].to_numpy()
            for label, pair in self._resolve(system)
        }
        self.distance_ = pd.DataFrame(distances, index=data.index).rename_axis(columns="body_part")
        return super()._compute(data, system, sampling_rate_hz)

    def _detect(
        self,
        data: pd.DataFrame,  # noqa: ARG002
        label: str,
        parts: Sequence[str],  # noqa: ARG002
        sampling_rate_hz: float,  # noqa: ARG002
    ) -> tuple[np.ndarray, int]:
        values = self.distance_[label].to_numpy()
        return values < self.distance_thres, int(np.isfinite(values).sum())

    def _additional_values(self, label: str) -> dict[str, float]:
        values = self.distance_[label]
        return {"mean": np.mean(values), "std": np.std(values)}


def euclidean_distance(
    data: pd.DataFrame,
    body_part: Sequence[str],
    sampling_rate: float,
    data_format: str | None = "global_pose",
    channel: str | None = "pos_global",
    axis: str | None = "norm",
    min_distance_cutoff: float | None = 120,
    distance_thres: float | None = 20,
    **kwargs,
) -> pd.DataFrame:
    """Compute the Euclidean distance of two body parts and the periods in which it is below a threshold.

    Thin wrapper around :class:`EuclideanDistance`, which also gives access to the distance and the periods.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data; its index contains the sample times in seconds.
    body_part : list of str
        The two body parts between which the distance is computed.
    sampling_rate : float
        Sampling rate of ``data`` in Hz (required, no default). It must match the index of ``data`` (sample spacing
        ``1 / sampling_rate``); it defines the recording length and the event durations.
    data_format, channel, distance_thres
        See :class:`EuclideanDistance`.
    axis : str
        Label of the index level ``axis``. The vector norm is used in any case.
    min_distance_cutoff : float
        Has no effect on the values and never had one; it is only part of the feature name with ``suffix=True``.
    **kwargs
        ``system`` is the motion capture system (default ``"xsens"``). ``suffix=True`` appends ``min_distance_cutoff``
        and ``distance_thres`` to the feature name. Other keyword arguments are ignored with a ``UserWarning``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Features ``count_per_min``, ``ratio_percent`` and ``max/mean/std_duration_sec``, preceded by the mean and std
        of the distance.

    """
    _warn_ignored_arguments("euclidean_distance", kwargs, known=("suffix", "system"))
    name = "euclidean_distance"
    if kwargs.get("suffix", False):
        name += f"_{min_distance_cutoff}_{distance_thres}"
    feature = EuclideanDistance(
        pairs=[body_part], data_format=data_format, channel=channel, distance_thres=distance_thres
    ).extract(data, system=kwargs.get("system", "xsens"), sampling_rate_hz=sampling_rate)
    return _to_function_output(feature.features_, type_name=name, axis=axis)
