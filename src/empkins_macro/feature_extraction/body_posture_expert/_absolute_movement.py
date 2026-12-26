from collections.abc import Sequence

import numpy as np
import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.feature_extraction._utils import _extract_body_part
from empkins_macro.feature_extraction.body_posture_expert._base import (
    BaseMotionFeature,
    _to_function_output,
    _warn_ignored_arguments,
)

_system_map = {
    "perception_neuron": {"data_format": "global_pose", "channel": "pos_global", "channel_display": "pos_global"},
    "xsens": {"data_format": "mvnx_segment", "channel": "pos", "channel_display": "pos_global"},
}


class AbsoluteMovement(BaseMotionFeature):
    """Mean change of the position norm per sample, summed over the body parts.

    The data format and channel are given by the motion capture system: global positions of ``perception_neuron`` or
    ``xsens``. Other systems are not supported.

    Parameters
    ----------
    body_part : str, list of str, or None
        Body part, body-part group (e.g. ``"UpperExtremities"``), or list of body parts. ``None`` uses all body parts.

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

    body_part: str | Sequence[str] | None

    def __init__(self, *, body_part: str | Sequence[str] | None = None) -> None:
        self.body_part = body_part

    def _compute(self, data: pd.DataFrame, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None):  # noqa: ARG002
        if system not in _system_map:
            raise ValueError(f"AbsoluteMovement supports the systems {sorted(_system_map)}, got {system!r}.")
        selection = _system_map[system]
        label, body_parts = _extract_body_part(system=system, body_parts=self.body_part)
        position = data.loc[:, pd.IndexSlice[selection["data_format"], body_parts, selection["channel"], :]]
        position = position.stack(["data_format", "body_part", "channel"])
        norm = pd.DataFrame(np.linalg.norm(position, axis=1), index=position.index, columns=["norm"])
        change = norm.unstack("t").diff(axis=1).abs()
        values = {"absolute_movement": change.sum(axis=0).mean(axis=0)}
        return self._feature_frame(values, body_part=label, channel=selection["channel_display"], axis="norm")


def absolute_movement(
    data: pd.DataFrame, data_format: str | None = "global_pose", system: str | None = "perception_neuron", **kwargs
) -> pd.DataFrame:
    """Compute the mean change of the position norm per sample, summed over the body parts.

    Thin wrapper around :class:`AbsoluteMovement`.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data. The index must have the name ``t``.
    data_format : str
        Has no effect and never had one; the data format is given by ``system``.
    system : str
        Motion capture system, ``"perception_neuron"`` or ``"xsens"``.
    **kwargs
        ``body_part`` is the body part, body-part group, or list of body parts (default: all). Other keyword arguments
        are ignored with a ``UserWarning``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The movement as metric ``absolute_movement``.

    """
    _warn_ignored_arguments("absolute_movement", kwargs, known=("body_part",))
    feature = AbsoluteMovement(body_part=kwargs.get("body_part")).extract(data, system=system)
    return _to_function_output(feature.features_)
