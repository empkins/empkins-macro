import numpy as np
import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM
from scipy.spatial.transform import Rotation

from empkins_macro.feature_extraction._body_parts import BodyParts
from empkins_macro.feature_extraction._utils import _assert_selection_in_data
from empkins_macro.feature_extraction.body_posture_expert._base import BaseMotionFeature, _resolve_joints


class RangeOfMotion(BaseMotionFeature):
    """Range of the total rotation angle of a joint.

    The ``x``, ``y`` and ``z`` values are read as Euler angles in degrees (extrinsic ``xyz``), combined into one
    rotation per sample, and the range (maximum minus minimum) of the rotation magnitude is computed.

    Parameters
    ----------
    body_parts : list of str
        Every element gives its own result. Only single joints or body parts are possible, e.g. ``["jL5S1", "jT1C7"]``;
        a group raises a ``ValueError``.
    data_format : str
        Data format to select from the data, e.g. ``"mvnx_joint"``.
    channel : str
        Channel with angles in degrees, e.g. ``"ang"``. The default is a position channel, whose values are no
        angles, so set it explicitly.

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
        The range in degrees as metric ``range_of_motion`` with the axis label ``x_y_z``.

    """

    _feature_name = "range_of_motion"

    body_parts: BodyParts
    data_format: str
    channel: str

    def __init__(self, *, body_parts: BodyParts, data_format: str = "global_pose", channel: str = "pos_global") -> None:
        self.body_parts = body_parts
        self.data_format = data_format
        self.channel = channel

    def _compute(self, data: pd.DataFrame, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None):  # noqa: ARG002
        joints = _resolve_joints(self.body_parts, system)
        _assert_selection_in_data(data, self.data_format, [self.channel], joints)
        features = []
        for joint in joints:
            euler_deg = data.loc[:, pd.IndexSlice[self.data_format, joint, self.channel, ["x", "y", "z"]]].to_numpy()
            magnitude_deg = np.rad2deg(Rotation.from_euler("xyz", euler_deg, degrees=True).magnitude())
            values = {"range_of_motion": magnitude_deg.max() - magnitude_deg.min()}
            features.append(self._feature_frame(values, body_part=joint, channel=self.channel, axis="x_y_z"))
        return pd.concat(features)
