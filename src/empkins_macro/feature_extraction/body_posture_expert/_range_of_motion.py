from collections.abc import Sequence

import numpy as np
import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM
from scipy.spatial.transform import Rotation

from empkins_macro.feature_extraction.body_posture_expert._base import (
    BaseMotionFeature,
    _single_body_part,
    _to_function_output,
    _warn_ignored_arguments,
)


class RangeOfMotion(BaseMotionFeature):
    """Range of the total rotation angle of a joint.

    The ``x``, ``y`` and ``z`` values are read as Euler angles in degrees (extrinsic ``xyz``), combined into one
    rotation per sample, and the range (maximum minus minimum) of the rotation magnitude is computed.

    Parameters
    ----------
    body_part : str or list of str
        The joint, e.g. ``"jL5S1"``. A list must contain exactly one element.
    data_format : str
        Data format to select from the data, e.g. ``"mvnx_joint"``.
    channel : str
        Channel with angles in degrees, e.g. ``"ang"``. The default is the position channel of the feature function
        and only kept for compatibility; its values are no angles.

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

    body_part: str | Sequence[str]
    data_format: str
    channel: str

    def __init__(
        self, *, body_part: str | Sequence[str], data_format: str = "global_pose", channel: str = "pos_global"
    ) -> None:
        self.body_part = body_part
        self.data_format = data_format
        self.channel = channel

    def _compute(self, data: pd.DataFrame, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None):  # noqa: ARG002
        body_part = _single_body_part(self.body_part)
        euler_deg = data.loc[:, pd.IndexSlice[self.data_format, body_part, self.channel, ["x", "y", "z"]]].to_numpy()
        magnitude_deg = np.rad2deg(Rotation.from_euler("xyz", euler_deg, degrees=True).magnitude())
        values = {"range_of_motion": magnitude_deg.max() - magnitude_deg.min()}
        return self._feature_frame(values, body_part=body_part, channel=self.channel, axis="x_y_z")


def range_of_motion(
    data: pd.DataFrame,
    body_part: str | Sequence[str],
    data_format: str | None = "global_pose",
    channel: str | None = "pos_global",
    **kwargs,
) -> pd.DataFrame:
    """Compute the range of the total rotation angle of a joint.

    Thin wrapper around :class:`RangeOfMotion`.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data.
    body_part, data_format, channel
        See :class:`RangeOfMotion`.
    **kwargs
        ``system`` is the motion capture system (default ``"xsens"``). Other keyword arguments are ignored with a
        ``UserWarning``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The range in degrees as metric ``range_of_motion``.

    """
    _warn_ignored_arguments("range_of_motion", kwargs, known=("system",))
    feature = RangeOfMotion(body_part=body_part, data_format=data_format, channel=channel)
    return _to_function_output(feature.extract(data, system=kwargs.get("system", "xsens")).features_)
