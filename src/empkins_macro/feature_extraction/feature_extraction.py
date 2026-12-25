from collections.abc import Sequence
from inspect import getmembers, isfunction, signature
from typing import TYPE_CHECKING, Any

import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

if TYPE_CHECKING:
    from empkins_macro.feature_extraction.spatio_temporal import StrideDetection

param_dict_gait_all = {
    "stride_time": ["TemporalFeatures"],
    "stance_time": ["TemporalFeatures"],
    "swing_time": ["TemporalFeatures"],
    "stride_length": ["SpatialFeatures"],
    "gait_velocity": ["SpatialFeatures"],
    "ic_angle": ["SpatialFeatures"],
    "tc_angle": ["SpatialFeatures"],
    "turning_angle": ["SpatialFeatures"],
    "arc_length": ["SpatialFeatures"],
    "max_sensor_lift": ["SpatialFeatures"],
    "max_lateral_excursion": ["SpatialFeatures"],
    "max_knee_flexion": ["SpatialFeatures"],
    "min_knee_flexion": ["SpatialFeatures"],
    "max_arm_flexion": ["SpatialFeatures"],
    "min_arm_flexion": ["SpatialFeatures"],
    "cadence": ["SpatialFeatures"],
}

feature_dict_all = {
    "mean": [
        {"data_format": "gait_features", "param_dict": param_dict_gait_all},
    ],
}


def extract_generic_features(
    data: pd.DataFrame,
    feature_dict: dict[str, dict[str, Any] | Sequence[dict[str, Any]]],
    system: MOTION_CAPTURE_SYSTEM,
) -> pd.DataFrame:
    from empkins_macro.feature_extraction import generic

    if isinstance(data.index, pd.DatetimeIndex):
        data.index -= data.index[0]
        data.index = data.index.total_seconds()

    feature_funcs = dict(getmembers(generic, isfunction))
    feature_funcs = {key: val for key, val in feature_funcs.items() if not str(key).startswith("_")}
    result_list = []
    for feature_name, param_list in feature_dict.items():
        assert feature_name in feature_funcs, f"Function {feature_name} not found!"
        if isinstance(param_list, dict):
            param_list = [param_list]
        for param_dict in param_list:
            result_list.append(feature_funcs[feature_name](data=data, system=system, **param_dict))

    result_data = pd.concat(result_list)
    result_data = pd.concat({"generic": result_data}, names=["feature_type"])
    result_data = result_data.sort_index()
    return result_data


def extract_expert_features(
    data: pd.DataFrame,
    feature_dict: dict[str, dict[str, Any]],
    system: MOTION_CAPTURE_SYSTEM,
    sampling_rate: float | None = None,
) -> pd.DataFrame:
    """Extract expert (body posture) features.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data.
    feature_dict : dict
        Feature name -> parameter dict (or list of parameter dicts).
    system : str
        Motion capture system.
    sampling_rate : float, optional
        Sampling rate of ``data`` in Hz. Passed to every feature function that has a ``sampling_rate`` parameter
        (``static_periods``, ``below_threshold``, ``euclidean_distance``) unless the parameter dict of the feature
        contains it already. There is no default: if neither this argument nor the parameter dict provides it for
        such a feature, a ``TypeError`` is raised. If both are given and differ, a ``ValueError`` is raised.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Features of all requested functions.

    Examples
    --------
    >>> extract_expert_features(data, feature_dict, system="xsens", sampling_rate=60)  # doctest: +SKIP
    """
    import empkins_macro.feature_extraction.body_posture_expert as expert

    if isinstance(data.index, pd.DatetimeIndex):
        data.index -= data.index[0]
        data.index = data.index.total_seconds()

    feature_funcs = dict(getmembers(expert, isfunction))
    feature_funcs = {key: val for key, val in feature_funcs.items() if not str(key).startswith("_")}

    result_list = []
    for feature_name, param_list in feature_dict.items():
        assert feature_name in feature_funcs, f"Function {feature_name} not found!"
        if isinstance(param_list, dict):
            param_list = [param_list]
        accepts_rate = "sampling_rate" in signature(feature_funcs[feature_name]).parameters
        for param_dict in param_list:
            param_dict = dict(param_dict)
            if accepts_rate and sampling_rate is not None:
                if param_dict.get("sampling_rate", sampling_rate) != sampling_rate:
                    raise ValueError(
                        f"Conflicting sampling rates for '{feature_name}': sampling_rate={sampling_rate} was passed "
                        f"to extract_expert_features, but the parameter dict contains "
                        f"sampling_rate={param_dict['sampling_rate']}."
                    )
                param_dict["sampling_rate"] = sampling_rate
            result_list.append(feature_funcs[feature_name](data=data, system=system, **param_dict))

    result_data = pd.concat(result_list)
    result_data = pd.concat({"expert": result_data}, names=["feature_type"])
    result_data = result_data.sort_index()
    return result_data


def extract_spatio_temporal_features(
    data: pd.DataFrame, feature_dict: dict[str, dict[str, Any]] | None = None
) -> (pd.DataFrame, "StrideDetection"):
    from empkins_macro.feature_extraction import generic, spatio_temporal

    sd = spatio_temporal.StrideDetection(data)
    sd.calc_spatio_temporal_features()

    feature_funcs = dict(getmembers(generic, isfunction))
    feature_funcs = {key: val for key, val in feature_funcs.items() if not str(key).startswith("_")}

    result_list = []

    if feature_dict is None:
        feature_dict = feature_dict_all

    for feature_name, param_list in feature_dict.items():
        assert feature_name in feature_funcs, f"Function {feature_name} not found!"
        if isinstance(param_list, dict):
            param_list = [param_list]
        for param_dict in param_list:
            result_list.append(feature_funcs[feature_name](data=sd.features, **param_dict))

    result_data = pd.concat(result_list)
    result_data = pd.concat({"gait": result_data}, names=["feature_type"])
    result_data = result_data.sort_index()

    return result_data, sd


def extract_tug_features(data: pd.DataFrame) -> pd.DataFrame:
    from empkins_macro.feature_extraction.tug._tug import TUG  # pylint: disable=import-outside-toplevel

    tug = TUG(data)
    tug.extract_tug_features()

    return tug.features


def extract_temporal_features(
    data: pd.DataFrame,
    feature_list: Sequence[str],
    index_name: str | None = "window_count",
) -> pd.DataFrame:
    import empkins_macro.feature_extraction.temporal_change as temporal

    data_wide = data.unstack(index_name)
    feature_funcs = dict(getmembers(temporal, isfunction))
    feature_funcs = {key: val for key, val in feature_funcs.items() if not str(key).startswith("_")}
    result_list = []
    for feature_name in feature_list:
        assert feature_name in feature_funcs, f"Function {feature_name} not found!"
        data_out = feature_funcs[feature_name](data=data_wide)
        result_list.append(data_out)

    result_data = pd.concat(result_list)
    result_data = result_data.sort_index()
    result_data.columns.name = "temporal_change"
    result_data = result_data.stack("temporal_change").to_frame("data")
    return result_data


def clean_features(data: pd.DataFrame) -> pd.DataFrame:
    """Clean extracted features and drop features that did not produce any output (i.e., NaN output).

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with extracted features

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with extracted features and dropped NaN values

    """
    index_order = data.index.names
    data = data.unstack("condition").dropna(how="any").stack("condition")
    data = data.reorder_levels(index_order).sort_index()
    return data


def relative_to_baseline(df: pd.DataFrame, levels: list[str], test: str | None = "tug") -> pd.DataFrame:
    index_order = df.index.names
    columns = df.columns

    df = df.unstack(levels).droplevel(0, axis=1)
    subtract = df.loc[:, 0]  # trial 0
    if test == "gait":
        subtract["metro"] = subtract["pref"]
    df = df.subtract(subtract, axis=0)
    df = df.drop(0, axis=1)
    return pd.DataFrame(
        df.stack(levels).reorder_levels(index_order).sort_index(level="subject"),
        columns=columns,
    )


def condition_difference(df: pd.DataFrame) -> pd.DataFrame:
    df = df.unstack("condition")
    index_order = df.index.names

    df = df.diff(axis=1)
    df = df.droplevel(-1, axis=1)

    df = df.dropna(how="all", axis=1)

    return df.reorder_levels(index_order)
