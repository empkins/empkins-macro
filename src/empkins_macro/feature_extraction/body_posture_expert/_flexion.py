import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.feature_extraction._body_parts import BodyParts
from empkins_macro.feature_extraction._utils import _assert_selection_in_data
from empkins_macro.feature_extraction.body_posture_expert._base import BaseMotionFeature, _resolve_joints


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
        joints = _resolve_joints(self.body_parts, system)
        _assert_selection_in_data(data, self.data_format, [self.channel], joints)
        features = []
        for joint in joints:
            if (self.data_format, joint, self.channel, self.axis) not in data.columns:
                raise ValueError(f"The channel {self.channel!r} of {joint!r} does not have the axis {self.axis!r}.")
            signal = data.loc[:, pd.IndexSlice[self.data_format, joint, self.channel, self.axis]]
            values = {"flexion": signal.max() - signal.min()}
            features.append(self._feature_frame(values, body_part=joint, channel=self.channel, axis=self.axis))
        return pd.concat(features)
