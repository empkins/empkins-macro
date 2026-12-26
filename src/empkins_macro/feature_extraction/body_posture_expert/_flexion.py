import warnings
from collections.abc import Sequence

import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.feature_extraction._body_parts import BodyParts
from empkins_macro.feature_extraction._time_index import _caller_stacklevel
from empkins_macro.feature_extraction.body_posture_expert._base import (
    BaseMotionFeature,
    _as_single_element,
    _resolve_joints,
    _to_function_output,
    _warn_ignored_arguments,
)


class Flexion(BaseMotionFeature):
    """Range (maximum minus minimum) of one axis, e.g. of a joint angle.

    Parameters
    ----------
    body_parts : list of str
        Every element gives its own result. Only single joints or body parts are possible, e.g. ``["jL5S1", "jT1C7"]``;
        a group raises a ``ValueError``.
    data_format : str
        Data format to select from the data, e.g. ``"mvnx_joint"``.
    channel : str
        Channel to evaluate, e.g. ``"ang"``.
    axis : str
        Axis to evaluate, e.g. ``"y"``.

    Other Parameters
    ----------------
    data
        The motion data passed to :meth:`extract`.
    system
        The motion capture system passed to :meth:`extract`.
    sampling_rate_hz
        The sampling rate passed to :meth:`extract` (not used).

    Attributes
    ----------
    features_ : :class:`~pandas.DataFrame`
        The range as metric ``flexion``, in the unit of the channel.

    """

    _feature_name = "flexion"

    body_parts: BodyParts
    data_format: str
    channel: str
    axis: str

    def __init__(
        self,
        *,
        body_parts: BodyParts,
        data_format: str = "global_pose",
        channel: str = "pos_global",
        axis: str = "norm",
    ) -> None:
        self.body_parts = body_parts
        self.data_format = data_format
        self.channel = channel
        self.axis = axis

    def _compute(self, data: pd.DataFrame, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None):  # noqa: ARG002
        features = []
        for joint in _resolve_joints(self.body_parts, system):
            signal = data.loc[:, pd.IndexSlice[self.data_format, joint, self.channel, self.axis]]
            values = {"flexion": signal.max() - signal.min()}
            features.append(self._feature_frame(values, body_part=joint, channel=self.channel, axis=self.axis))
        return pd.concat(features)


def flexion(
    data: pd.DataFrame,
    body_part: str | Sequence[str],
    data_format: str | None = "global_pose",
    channel: str | None = "pos_global",
    axis: str | None = "norm",
    **kwargs,
) -> pd.DataFrame:
    """Compute the range of one axis.

    Thin wrapper around :class:`Flexion`.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data.
    body_part : str or list of str
        The body part or joint. Only the first element of a longer list is used, with a ``UserWarning``.
    data_format, channel, axis
        See :class:`Flexion`.
    **kwargs
        ``system`` is the motion capture system (default ``"xsens"``). Other keyword arguments are ignored with a
        ``UserWarning``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The range as metric ``flexion``.

    """
    _warn_ignored_arguments("flexion", kwargs, known=("system",))
    if not isinstance(body_part, str) and len(body_part) > 1:
        warnings.warn(
            f"flexion only uses the first body part ({body_part[0]!r}) of {list(body_part)!r}.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )
        body_part = body_part[0]
    feature = Flexion(body_parts=_as_single_element(body_part), data_format=data_format, channel=channel, axis=axis)
    return _to_function_output(feature.extract(data, system=kwargs.get("system", "xsens")).features_)
