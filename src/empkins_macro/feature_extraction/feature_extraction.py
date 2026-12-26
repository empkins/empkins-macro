from collections.abc import Sequence
from inspect import getmembers, isfunction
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
    data: pd.DataFrame,
    feature_dict: dict[str, dict[str, Any] | Sequence[dict[str, Any]]] | None = None,
    *,
    sampling_rate_hz: float,
) -> tuple[pd.DataFrame, "StrideDetection"]:
    """Extract aggregated spatio-temporal gait features.

    Runs :meth:`StrideDetection.extract <empkins_macro.feature_extraction.spatio_temporal.StrideDetection.extract>`
    and aggregates the per-stride gait parameters with generic feature functions.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Xsens data (see :class:`~empkins_macro.feature_extraction.spatio_temporal.StrideDetection`). It is not
        modified.
    feature_dict : dict, optional
        Generic feature name -> parameter dict (or list of parameter dicts) applied to the gait parameters. Defaults
        to the mean of all gait parameters.
    sampling_rate_hz : float
        Sampling rate of ``data`` in Hz (required, no default). A ``UserWarning`` is issued if the sample
        spacing of the time index (median and mean) deviates by more than 1 % from it.

    Returns
    -------
    tuple of (:class:`~pandas.DataFrame`, StrideDetection)
        Aggregated features (an empty frame with the usual index names if no stride was detected) and the executed
        stride detection.

    Raises
    ------
    ValueError
        If a feature name is unknown or the data/sampling rate are invalid (see ``StrideDetection.extract``).
    """
    from empkins_macro.feature_extraction import generic, spatio_temporal

    feature_funcs = {name: getattr(generic, name) for name in generic.__all__}
    if feature_dict is None:
        feature_dict = feature_dict_all
    for feature_name in feature_dict:
        if feature_name not in feature_funcs:
            raise ValueError(f"Unknown feature: {feature_name!r}")

    sd = spatio_temporal.StrideDetection().extract(data, sampling_rate_hz=sampling_rate_hz)
    if sd.features_.empty:
        index = pd.MultiIndex.from_arrays(
            [[]] * 6, names=["feature_type", "body_part", "channel", "type", "metric", "axis"]
        )
        return pd.DataFrame(index=index, columns=["data"], dtype=float), sd

    result_list = []
    for feature_name, param_list in feature_dict.items():
        if isinstance(param_list, dict):
            param_list = [param_list]
        for param_dict in param_list:
            result_list.append(feature_funcs[feature_name](data=sd.features_, system="xsens", **param_dict))

    result_data = pd.concat(result_list)
    result_data = pd.concat({"gait": result_data}, names=["feature_type"])
    result_data = result_data.sort_index()

    return result_data, sd


def extract_tug_features(data: pd.DataFrame, *, sampling_rate_hz: float) -> pd.DataFrame:
    """Extract Timed-Up-and-Go features.

    Thin wrapper around :class:`~empkins_macro.feature_extraction.tug.TUG`.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Xsens data (see :class:`~empkins_macro.feature_extraction.tug.TUG`). It is not modified.
    sampling_rate_hz : float
        Sampling rate of ``data`` in Hz (required, no default). A ``UserWarning`` is issued if the sample
        spacing of the time index (median and mean) deviates by more than 1 % from it.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Column ``data`` indexed by ``features``.

    Raises
    ------
    ValueError
        If the data/sampling rate are invalid or no TUG movement or standing transition is found.
    """
    from empkins_macro.feature_extraction.tug import TUG  # pylint: disable=import-outside-toplevel

    return TUG().extract(data, sampling_rate_hz=sampling_rate_hz).features_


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
