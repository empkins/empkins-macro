"""Public generic feature functions.

Each function is a thin wrapper around its specification in
:data:`empkins_macro.feature_extraction._registry.GENERIC_FEATURES`.
"""

from typing import Any

import pandas as pd

from empkins_macro.feature_extraction._registry import calculate_generic

# param_dict in the format: {"name-of-channel": [list-of-body-parts], ... }


def max_val(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the maximum value.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"max_val"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("max_val", data, data_format, param_dict, **kwargs)


def max_val_norm(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the maximum value of the Euclidean norm over all axes.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"max_val"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("max_val_norm", data, data_format, param_dict, **kwargs)


def abs_max(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the maximum absolute value.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"abs_max"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("abs_max", data, data_format, param_dict, **kwargs)


def abs_max_norm(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the maximum absolute value of the Euclidean norm over all axes.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"abs_max"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("abs_max_norm", data, data_format, param_dict, **kwargs)


def std(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the standard deviation.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"std"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("std", data, data_format, param_dict, **kwargs)


def std_norm(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the standard deviation of the Euclidean norm over all axes.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"std"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("std_norm", data, data_format, param_dict, **kwargs)


def mean(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the mean value.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"mean"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("mean", data, data_format, param_dict, **kwargs)


def mean_abs(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the mean of the absolute values.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"abs_mean"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("mean_abs", data, data_format, param_dict, **kwargs)


def mean_norm(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the mean of the Euclidean norm over all axes.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"mean"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("mean_norm", data, data_format, param_dict, **kwargs)


def cov(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the coefficient of variation.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"cov"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("cov", data, data_format, param_dict, **kwargs)


def cov_norm(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the coefficient of variation of the Euclidean norm over all axes.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"cov"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("cov_norm", data, data_format, param_dict, **kwargs)


def entropy(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the entropy.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"entropy"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("entropy", data, data_format, param_dict, **kwargs)


def entropy_norm(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the entropy of the Euclidean norm over all axes.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"entropy"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("entropy_norm", data, data_format, param_dict, **kwargs)


def zero_crossings(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the number of zero crossings.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"zero_crossing"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("zero_crossings", data, data_format, param_dict, **kwargs)


def mean_crossings_norm(
    data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any
) -> pd.DataFrame:
    """Compute the number of mean crossings of the Euclidean norm over all axes.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"mean_crossing"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("mean_crossings_norm", data, data_format, param_dict, **kwargs)


def abs_energy(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the absolute energy.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"abs_energy"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("abs_energy", data, data_format, param_dict, **kwargs)


def abs_energy_norm(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute the absolute energy of the Euclidean norm over all axes.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis``
        (``type`` and ``metric`` are ``"abs_energy"``) and the column ``data``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("abs_energy_norm", data, data_format, param_dict, **kwargs)


def fft_aggregated(data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any) -> pd.DataFrame:
    """Compute aggregated FFT statistics (centroid, variance, skew, kurtosis) per axis.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis`` and
        the column ``data``. ``type`` and ``metric`` are ``"fft_aggregated_<aggregate>"`` for the aggregates
        ``centroid``, ``variance``, ``skew`` and ``kurtosis``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("fft_aggregated", data, data_format, param_dict, **kwargs)


def fft_aggregated_nan_safe(
    data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any
) -> pd.DataFrame:
    """Compute aggregated FFT statistics per axis on the longest NaN-free section of the data.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis`` and
        the column ``data``. ``type`` and ``metric`` are ``"fft_aggregated_<aggregate>"`` for the aggregates
        ``centroid``, ``variance``, ``skew`` and ``kurtosis``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("fft_aggregated_nan_safe", data, data_format, param_dict, **kwargs)


def fft_aggregated_norm(
    data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any
) -> pd.DataFrame:
    """Compute aggregated FFT statistics (centroid, variance, skew, kurtosis) of the Euclidean norm.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis`` and
        the column ``data``. ``type`` and ``metric`` are ``"fft_aggregated_<aggregate>"`` for the aggregates
        ``centroid``, ``variance``, ``skew`` and ``kurtosis``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("fft_aggregated_norm", data, data_format, param_dict, **kwargs)


def fft_aggregated_norm_nan_safe(
    data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], **kwargs: Any
) -> pd.DataFrame:
    """Compute aggregated FFT statistics of the Euclidean norm on the longest NaN-free section of the data.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select from ``data``.
    param_dict : dict
        Maps channels to body parts or body-part groups, e.g. ``{"pos": ["Pelvis", "Head"]}``. The features of the
        body parts of one group are averaged.
    **kwargs
        Further arguments, in particular ``system`` (the motion capture system used to resolve body-part groups).

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis`` and
        the column ``data``. ``type`` and ``metric`` are ``"fft_aggregated_<aggregate>"`` for the aggregates
        ``centroid``, ``variance``, ``skew`` and ``kurtosis``.

    Raises
    ------
    ValueError
        If ``data_format``, a channel or a body part is missing in ``data``.

    """
    return calculate_generic("fft_aggregated_norm_nan_safe", data, data_format, param_dict, **kwargs)
