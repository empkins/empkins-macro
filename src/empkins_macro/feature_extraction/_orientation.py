"""Quaternion order and inclination of segment orientations."""

from typing import Literal

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

__all__ = ["QuaternionOrder", "as_xyzw", "x_axis_elevation_deg"]

QuaternionOrder = Literal["xyzw", "wxyz"]


def as_xyzw(data: pd.DataFrame, order: QuaternionOrder = "wxyz") -> np.ndarray:
    """Return the quaternions of ``data`` as an array in ``xyzw`` order.

    If the last column level is named ``x``, ``y``, ``z``, ``w`` the columns are selected by name and ``order`` is
    ignored. Otherwise (e.g. Xsens/MVNX columns ``q0`` ... ``q3``) the four columns are taken positionally and
    interpreted according to ``order``.

    Parameters
    ----------
    data : pd.DataFrame
        Four quaternion columns.
    order : {"xyzw", "wxyz"}
        Convention of positional (unnamed) columns. ``"wxyz"`` (scalar first) is the order of MVNX files: their
        identity pose is stored as ``1 0 0 0``.

    Returns
    -------
    np.ndarray
        Array of shape ``(n_samples, 4)`` in ``xyzw`` order.

    Raises
    ------
    ValueError
        If there are not exactly four columns, ``order`` is unknown, or a quaternion is non-finite or zero.
    """
    axes = list(data.columns.get_level_values(-1))
    if len(axes) == 4 and set(axes) == set("xyzw"):
        values = data.iloc[:, [axes.index(axis) for axis in "xyzw"]].to_numpy(dtype=float)
    else:
        if len(axes) != 4 or order not in ("xyzw", "wxyz"):
            raise ValueError("Quaternion input requires four axes and an explicit xyzw/wxyz convention")
        values = data.to_numpy(dtype=float)
        if order == "wxyz":
            values = values[:, [1, 2, 3, 0]]
    if not np.isfinite(values).all() or (np.linalg.norm(values, axis=1) == 0).any():
        raise ValueError("Quaternions must be finite and nonzero")
    return values


def x_axis_elevation_deg(data: pd.DataFrame, order: QuaternionOrder = "wxyz") -> pd.Series:
    """Return the angle between the ``x`` axis of a segment and the horizontal plane.

    The ``x`` axis of Xsens segments points forward and the global ``z`` axis points up, so the angle of a foot is
    positive if the toe is up (same sign as ``ic_angle`` and ``tc_angle`` of gaitmap) and the angle of the chest is
    negative if the person leans forward.

    Parameters
    ----------
    data : pd.DataFrame
        Four quaternion columns (segment to global frame), see :func:`as_xyzw`.
    order : {"xyzw", "wxyz"}
        Convention of positional (unnamed) columns.

    Returns
    -------
    pd.Series
        Angle in degrees (-90 to 90), positive if the axis points upwards. Same index as ``data``.
    """
    forward = Rotation.from_quat(as_xyzw(data, order)).apply([1, 0, 0])
    return pd.Series(np.rad2deg(np.arcsin(np.clip(forward[:, 2], -1, 1))), index=data.index)
