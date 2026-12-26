import numpy as np
import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.feature_extraction._body_parts import BodyParts, resolve_body_parts
from empkins_macro.feature_extraction._utils import _assert_selection_in_data
from empkins_macro.feature_extraction.body_posture_expert._base import BaseMotionFeature

_system_map = {
    "perception_neuron": {"data_format": "global_pose", "channel": "pos_global", "channel_display": "pos_global"},
    "xsens": {"data_format": "mvnx_segment", "channel": "pos", "channel_display": "pos_global"},
}


class AbsoluteMovement(BaseMotionFeature):
    """Mean change of the position norm per sample, summed over the body parts of a group.

    The data format and channel are given by the motion capture system: global positions of ``perception_neuron`` or
    ``xsens``. Other systems are not supported.

    Parameters
    ----------
    body_parts : list
        Every element gives its own result: a body part (``"Head"``), a body-part group (``"UpperExtremities"``), or a
        list of body parts that form one group (``["LeftHand", "RightHand"]``, label ``LeftHand_RightHand``).
        ``["TotalBody"]`` uses all body parts.

    Other Parameters
    ----------------
    data
        The motion data passed to :meth:`extract`. The index must have the name ``t``.
    system
        The motion capture system passed to :meth:`extract`.
    sampling_rate_hz
        The sampling rate passed to :meth:`extract` (not used).

    Attributes
    ----------
    features_ : :class:`~pandas.DataFrame`
        The movement as metric ``absolute_movement``. The value depends on the sampling rate of the data.

    """

    _feature_name = "absolute_movement"

    body_parts: BodyParts

    def __init__(self, *, body_parts: BodyParts) -> None:
        self.body_parts = body_parts

    def _compute(self, data: pd.DataFrame, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None):  # noqa: ARG002
        if system not in _system_map:
            raise ValueError(f"AbsoluteMovement supports the systems {sorted(_system_map)}, got {system!r}.")
        selection = _system_map[system]
        elements = resolve_body_parts(self.body_parts, system)
        all_parts = [part for _, parts in elements for part in parts]
        _assert_selection_in_data(data, selection["data_format"], [selection["channel"]], all_parts)
        features = []
        for label, parts in elements:
            position = data.loc[:, pd.IndexSlice[selection["data_format"], parts, selection["channel"], :]]
            position = position.stack(["data_format", "body_part", "channel"])
            norm = pd.DataFrame(np.linalg.norm(position, axis=1), index=position.index, columns=["norm"])
            change = norm.unstack("t").diff(axis=1).abs()
            values = {"absolute_movement": change.sum(axis=0).mean(axis=0)}
            features.append(
                self._feature_frame(values, body_part=label, channel=selection["channel_display"], axis="norm")
            )
        return pd.concat(features)
