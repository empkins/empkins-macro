"""Convert named quaternion axes or explicitly configured arrays to the ``xyzw`` order used by SciPy."""

from typing import Literal

import numpy as np
import pandas as pd

__all__ = ["QuaternionOrder", "as_xyzw"]

QuaternionOrder = Literal["xyzw", "wxyz"]


def as_xyzw(data: pd.DataFrame, order: QuaternionOrder = "xyzw") -> np.ndarray:
    """Return the quaternions of ``data`` as an array in ``xyzw`` order.

    If the last column level is named ``x``, ``y``, ``z``, ``w`` the columns are selected by name and ``order`` is
    ignored. Otherwise (e.g. Xsens/MVNX columns ``q0`` ... ``q3``) the four columns are taken positionally and
    interpreted according to ``order``.

    Parameters
    ----------
    data : pd.DataFrame
        Four quaternion columns.
    order : {"xyzw", "wxyz"}
        Convention of positional (unnamed) columns. ``"xyzw"`` is the order SciPy expects and the order of the
        legacy implementation.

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
