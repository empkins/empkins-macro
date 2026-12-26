from collections.abc import Sequence
from inspect import getmembers, isfunction
from typing import TYPE_CHECKING, Any

import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.utils._participant_level import resolve_participant_level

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
    """Extract generic features.

    Thin wrapper around :class:`~empkins_macro.feature_extraction.MotionFeatureExtractor`.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data. It is not modified.
    feature_dict : dict
        Feature name -> parameter dict (or list of parameter dicts). It is not modified.
    system : str
        Motion capture system.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Features of all requested functions.

    Raises
    ------
    TypeError
        If ``data`` is not a DataFrame or an entry of ``feature_dict`` is not a mapping.
    ValueError
        If ``feature_dict`` is empty, a feature name or ``system`` is unknown.

    """
    from empkins_macro.feature_extraction._extractor import MotionFeatureExtractor

    return (
        MotionFeatureExtractor(feature_dict=feature_dict, feature_type="generic").extract(data, system=system).features_
    )


def extract_expert_features(
    data: pd.DataFrame,
    feature_dict: dict[str, dict[str, Any]],
    system: MOTION_CAPTURE_SYSTEM,
    sampling_rate: float | None = None,
) -> pd.DataFrame:
    """Extract expert (body posture) features.

    Thin wrapper around :class:`~empkins_macro.feature_extraction.MotionFeatureExtractor`.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data. It is not modified.
    feature_dict : dict
        Feature name -> parameter dict (or list of parameter dicts). It is not modified.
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

    Raises
    ------
    TypeError
        If ``data`` is not a DataFrame or an entry of ``feature_dict`` is not a mapping.
    ValueError
        If ``feature_dict`` is empty, a feature name or ``system`` is unknown, or the sampling rates conflict.

    Examples
    --------
    >>> extract_expert_features(data, feature_dict, system="xsens", sampling_rate=60)  # doctest: +SKIP

    """
    from empkins_macro.feature_extraction._extractor import MotionFeatureExtractor

    extractor = MotionFeatureExtractor(feature_dict=feature_dict, feature_type="expert")
    return extractor.extract(data, system=system, sampling_rate_hz=sampling_rate).features_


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


def relative_to_baseline(
    df: pd.DataFrame, levels: list[str], test: str | None = "tug", participant_level: str | None = None
) -> pd.DataFrame:
    """Compute features relative to the baseline trial (trial 0).

    Parameters
    ----------
    df : :class:`~pandas.DataFrame`
        dataframe with extracted features
    levels : list of str
        index levels that identify the trial (and, for ``test="gait"``, the walking speed)
    test : str, optional
        ``"tug"`` or ``"gait"``. For ``"gait"``, the baseline of the preferred speed is also used for ``metro``.
        Default: ``"tug"``
    participant_level : str, optional
        name of the index level with participant IDs, by which the result is sorted, or ``None`` to use the default
        name ``participant`` (the former name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        features relative to baseline, without the baseline trial

    """
    participant_level = resolve_participant_level(df.index.names, participant_level)
    index_order = df.index.names
    columns = df.columns

    df = df.unstack(levels).droplevel(0, axis=1)
    subtract = df.loc[:, 0]  # trial 0
    if test == "gait":
        subtract["metro"] = subtract["pref"]
    df = df.subtract(subtract, axis=0)
    df = df.drop(0, axis=1)
    return pd.DataFrame(
        df.stack(levels).reorder_levels(index_order).sort_index(level=participant_level),
        columns=columns,
    )


def condition_difference(df: pd.DataFrame) -> pd.DataFrame:
    df = df.unstack("condition")
    index_order = df.index.names

    df = df.diff(axis=1)
    df = df.droplevel(-1, axis=1)

    df = df.dropna(how="all", axis=1)

    return df.reorder_levels(index_order)
