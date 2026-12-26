from typing import Any

import pandas as pd

from empkins_macro.feature_extraction._registry import _INDEX_LEVELS, _INDEX_LEVELS_OUT
from empkins_macro.feature_extraction._utils import _apply_func_per_group, _groups_from_param_dict, _sanitize_output


def torso_bounce(
    data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], *, system: str = "xsens"
) -> pd.DataFrame:
    """Mean vertical velocity of the chest (torso bounce).

    Defined by 10.1016/j.humov.2017.11.008.

    Parameters
    ----------
    data : pd.DataFrame
        Motion capture data (columns ``data_format``, body part, channel, axis).
    data_format : str
        Top-level column name that holds the segment data, e.g. ``"mvnx_segment"``.
    param_dict : dict
        Channel -> body part(s), e.g. ``{"vel": "T8"}``.
    system : str, optional
        Motion capture system (default ``"xsens"``).

    Returns
    -------
    pd.DataFrame
        Column ``data`` with the mean of the ``z`` axis of every selected body part and channel.
    """
    groups = _groups_from_param_dict(data, data_format, param_dict, system)
    return_dict = _apply_func_per_group(data, data_format, _torso_bounce, groups)
    return _sanitize_output(return_dict, "torso_bounce", _INDEX_LEVELS, _INDEX_LEVELS_OUT)


def _torso_bounce(data: pd.DataFrame) -> pd.Series:
    # as defined by 10.1016/j.humov.2017.11.008: mean vertical velocity of chest
    return pd.Series([data.xs("z", level="axis", axis=1).to_numpy().mean()], index=pd.Index(["z"], name="axis"))
