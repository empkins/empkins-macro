"""Functions to extract gait, TUG and temporal-change features and to post-process extracted features."""

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

from empkins_macro.feature_extraction._registry import GENERIC_FEATURES, calculate_generic
from empkins_macro.feature_extraction._utils import _groups_from_param_dict
from empkins_macro.feature_extraction.temporal_change import TemporalChangeFeatures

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


def extract_spatio_temporal_features(
    data: pd.DataFrame,
    feature_dict: dict[str, dict[str, Any] | Sequence[dict[str, Any]]] | None = None,
    *,
    sampling_rate_hz: float,
) -> tuple[pd.DataFrame, "StrideDetection"]:
    """Extract aggregated spatio-temporal gait features.

    Runs :meth:`StrideDetection.extract <empkins_macro.feature_extraction.spatio_temporal.StrideDetection.extract>`
    and aggregates the per-stride gait parameters with generic features.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Xsens data (see :class:`~empkins_macro.feature_extraction.spatio_temporal.StrideDetection`). It is not
        modified.
    feature_dict : dict, optional
        Name of a generic feature (see :class:`~empkins_macro.feature_extraction.GenericFeatures`) -> parameter dict (or
        list of parameter dicts) with the keys ``data_format`` (``"gait_features"``) and ``param_dict`` (gait parameter
        -> ``["TemporalFeatures"]`` or ``["SpatialFeatures"]``). Defaults to the mean of all gait parameters except
        ``max_orientation_change``. The parameters and their units are listed in the notes of ``StrideDetection``.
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
    from empkins_macro.feature_extraction import spatio_temporal

    if feature_dict is None:
        feature_dict = feature_dict_all
    for feature_name in feature_dict:
        if feature_name not in GENERIC_FEATURES:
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
        for params in param_list:
            result_list.append(_aggregate_gait_parameters(feature_name, sd.features_, **params))

    result_data = pd.concat(result_list)
    result_data = pd.concat({"gait": result_data}, names=["feature_type"])
    result_data = result_data.sort_index()

    return result_data, sd


def _aggregate_gait_parameters(
    name: str, data: pd.DataFrame, data_format: str, param_dict: dict[str, Any]
) -> pd.DataFrame:
    """Compute the generic feature ``name`` of the per-stride gait parameters selected by ``param_dict``."""
    groups = _groups_from_param_dict(data, data_format, param_dict, system="xsens")
    return calculate_generic(name, data, data_format, groups)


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
        Column ``data`` indexed by ``features``. The features and their units are listed in the notes of
        :class:`~empkins_macro.feature_extraction.tug.TUG`.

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
    index_name: str = "window_count",
) -> pd.DataFrame:
    """Describe how features change over consecutive windows.

    .. deprecated:: Unreleased
        Use :class:`~empkins_macro.feature_extraction.TemporalChangeFeatures` instead, which describes all features:
        ``TemporalChangeFeatures(feature_list, window_level=index_name).extract(data).features_.dropna()``. The class
        keeps results that are NaN, ``dropna()`` removes them like this function does.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Features in long format with the single column ``data``. One index level numbers the windows, all other levels
        identify the feature (and, e.g., the participant and condition).
    feature_list : list of str
        Names of the features: ``"max_min"``, ``"diff_head_tail"``, ``"average_decrease"``, ``"percent_decrease"``,
        ``"linefit_1d"``, ``"linefit_1d_half"``, ``"polyfit_2d"``, ``"polyfit_2d_half"``.
    index_name : str, optional
        Name of the index level with the windows. The windows are sorted by this level. Default: ``"window_count"``

    Returns
    -------
    :class:`~pandas.DataFrame`
        The column ``data``. The level ``index_name`` is replaced by the last index level ``temporal_change`` with the
        names of the results, e.g. ``linefit_a0``, ``linefit_a1`` or ``average_dec``. Results that are NaN are missing.

    Raises
    ------
    ValueError
        If a name in ``feature_list`` is unknown or listed twice, or ``data`` do not have the expected format.

    Examples
    --------
    >>> import pandas as pd
    >>> index = pd.MultiIndex.from_product([["mean"], range(4)], names=["metric", "window_count"])
    >>> features = pd.DataFrame({"data": [4.0, 3.0, 2.0, 1.0]}, index=index)
    >>> extract_temporal_features(features, ["max_min", "percent_decrease"])  # doctest: +NORMALIZE_WHITESPACE
                            data
    metric temporal_change
    mean   max_min          3.00
           percent_dec      0.75

    """
    warnings.warn(
        "`extract_temporal_features` is deprecated and will be removed in a future version. Use "
        "`TemporalChangeFeatures(feature_list, window_level=index_name).extract(data).features_` instead. The class keeps "
        "results that are NaN, add `.dropna()` to remove them as before.",
        DeprecationWarning,
        stacklevel=2,
    )
    if isinstance(data, pd.Series):
        data = data.to_frame("data")
    return TemporalChangeFeatures(feature_list, window_level=index_name).extract(data).features_.dropna()


def clean_features(data: pd.DataFrame) -> pd.DataFrame:
    """Drop features that are missing (NaN or no row) in at least one condition.

    Features can be NaN for a valid recording, e.g. the durations of ``static_periods`` if no period was detected. Such
    a feature is removed for all conditions, but only for this combination of the other index levels (e.g. participant).

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with extracted features and the index level ``condition``

    Returns
    -------
    :class:`~pandas.DataFrame`
        features that are available in all conditions, with a sorted index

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
    """Compute the difference between two conditions for every feature.

    The conditions are sorted by name, and the first one is subtracted from the second one: ``control`` and ``stress``
    give ``stress - control``. The order of the rows has no influence, but the names of the conditions determine the
    sign.

    Parameters
    ----------
    df : :class:`~pandas.DataFrame`
        Features with the index level ``condition`` and at least two further index levels. It should contain exactly two
        conditions: with more, the result has one column for every pair of neighboring conditions, and all these columns
        have the same name.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Differences without the index level ``condition``.

    """
    df = df.unstack("condition")
    index_order = df.index.names

    df = df.diff(axis=1)
    df = df.droplevel(-1, axis=1)

    df = df.dropna(how="all", axis=1)

    return df.reorder_levels(index_order)
