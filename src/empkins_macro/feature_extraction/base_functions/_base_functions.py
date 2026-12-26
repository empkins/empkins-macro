from collections.abc import Sequence

import numpy as np
import pandas as pd
from biopsykit.utils._datatype_validation_helper import _assert_len_list
from scipy import stats
from sklearn.preprocessing import minmax_scale
from tsfresh.feature_extraction.feature_calculators import number_crossing_m


def norm(data: pd.DataFrame) -> pd.DataFrame:
    out = np.linalg.norm(data, axis=1)
    return pd.DataFrame(out, columns=["norm"], index=data.index)


def euclidean_distance(
    data: pd.DataFrame,
    body_part: Sequence[str],
    data_format: str | None = "global_pose",
    channel: str | None = "pos_global",
) -> pd.DataFrame:
    """Compute the sample-wise Euclidean distance between two body parts.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion capture data.
    body_part : sequence of str
        The two body parts.
    data_format : str, optional
        Data format (column level) to use.
    channel : str, optional
        Channel (column level) to use.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Distance in the column ``"data"``. A sample in which any axis of either body part is NaN has the distance NaN.
        If an axis exists for only one of the body parts, all distances are NaN.
    """
    _assert_len_list(body_part, 2)
    # assert all(part in get_all_body_parts(system="xsens") for part in body_part)

    # compute axis-wise difference; an axis that is missing for one body part becomes NaN by the column alignment
    parts = [data.loc[:, pd.IndexSlice[data_format, [part], channel, :]] for part in body_part]
    first, second = (part.set_axis(part.columns.get_level_values("axis"), axis=1) for part in parts)
    data = second - first

    # distance = l2 norm
    distance = pd.DataFrame(np.linalg.norm(data, axis=1), index=data.index, columns=["data"])
    return distance


def max_val(data: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.max(data, axis=0))
    out.index = data.columns.get_level_values("axis")
    return out


def max_val_norm(data: pd.DataFrame) -> pd.Series:
    norm = np.linalg.norm(data, axis=1)
    out = np.max(norm, axis=0)
    return pd.Series([out], index=pd.Index(["norm"]))


def abs_max(data: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.max(np.abs(data), axis=0))
    out.index = data.columns.get_level_values("axis")
    return out


def abs_max_norm(data: pd.DataFrame) -> pd.Series:
    norm = np.linalg.norm(data, axis=1)
    out = np.max(np.abs(norm), axis=0)
    return pd.Series([out], index=pd.Index(["norm"]))


def std(data: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nanstd(data, axis=0))
    out.index = data.columns.get_level_values("axis")
    return out


def std_norm(data: pd.DataFrame) -> pd.Series:
    norm = np.linalg.norm(data, axis=1)
    out = np.nanstd(norm, axis=0)
    return pd.Series([out], index=pd.Index(["norm"]))


def mean(data: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nanmean(data, axis=0))
    out.index = data.columns.get_level_values("axis")
    return out


def mean_norm(data: pd.DataFrame) -> pd.Series:
    norm = np.linalg.norm(data, axis=1)
    out = np.nanmean(norm, axis=0)
    return pd.Series([out], index=pd.Index(["norm"]))


def mean_abs(data: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nanmean(np.abs(data), axis=0))
    out.index = data.columns.get_level_values("axis")
    return out


def cov(data: pd.DataFrame) -> pd.Series:
    out = np.std(data, axis=0) / np.nanmean(data, axis=0)
    out.index = data.columns.get_level_values("axis")
    return out


def cov_norm(data: pd.DataFrame) -> pd.Series:
    norm = np.linalg.norm(data, axis=1)
    out = np.std(norm, axis=0) / np.nanmean(norm, axis=0) if np.nanmean(norm, axis=0) != 0 else np.nan
    return pd.Series([out], index=pd.Index(["norm"]))


def entropy(data: pd.DataFrame) -> pd.Series:
    out = minmax_scale(data, axis=0)
    out = stats.entropy(out, axis=0) if np.nansum(out) != 0 else np.nan
    return pd.Series(out, index=data.columns.get_level_values(level=-1))


def entropy_norm(data: pd.DataFrame) -> pd.Series:
    norm = np.linalg.norm(
        data.dropna(), axis=1
    )  # TODO: is it okay to just drop nans when calculating entropy? I think it is.
    norm = minmax_scale(norm, axis=0)
    out = stats.entropy(norm, axis=0) if np.nansum(norm, axis=0) != 0 else np.nan
    return pd.Series([out], index=pd.Index(["norm"]))


def zero_crossings(data: pd.DataFrame) -> pd.Series:
    out = np.apply_along_axis(number_crossing_m, axis=0, arr=data, m=0)
    return pd.Series(out, index=data.columns.get_level_values(level=-1))


def mean_crossings_norm(data: pd.DataFrame) -> pd.Series:
    norm = np.linalg.norm(data, axis=1)
    out = number_crossing_m(norm, np.nanmean(norm, axis=0).squeeze())
    return pd.Series([out], index=pd.Index(["norm"]))


def abs_energy(data: pd.DataFrame) -> pd.Series:
    from tsfresh.feature_extraction.feature_calculators import abs_energy

    out = np.apply_along_axis(abs_energy, axis=0, arr=data.dropna())
    return pd.Series(out, index=data.columns.get_level_values(level=-1))


def abs_energy_norm(data: pd.DataFrame) -> pd.Series:
    from tsfresh.feature_extraction.feature_calculators import abs_energy

    norm = np.linalg.norm(data.dropna(), axis=1)
    out = abs_energy(norm)
    series = pd.Series([out], index=pd.Index(["norm"]))
    return series


def fft_aggregated(data: pd.DataFrame, param: str | Sequence[str] | None = None) -> pd.Series:
    """Compute one spectral aggregate per axis (column) of ``data``.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One column per axis.
    param : str or sequence of str, optional
        The single aggregate to compute (``"centroid"``, ``"variance"``, ``"skew"`` or ``"kurtosis"``).
        Defaults to ``"centroid"``.

    Returns
    -------
    :class:`~pandas.Series`
        One value per axis, indexed by the last column level. An axis yields NaN if it is empty, contains
        non-finite values, or is all zero.

    Raises
    ------
    ValueError
        If ``param`` does not select exactly one aggregate.

    """
    from tsfresh.feature_extraction.feature_calculators import fft_aggregated as calculate

    params = [param] if isinstance(param, str) else list(param if param is not None else ["centroid"])
    if len(params) != 1:
        raise ValueError(f"Select exactly one FFT aggregate per call, got {params!r}.")
    values = []
    for col in data:
        samples = data[col].to_numpy(dtype=float)
        if not len(samples) or not np.isfinite(samples).all() or not np.any(samples):
            values.append(np.nan)
        else:
            values.append(next(iter(calculate(samples, [{"aggtype": params[0]}])))[1])
    return pd.Series(values, index=data.columns.get_level_values(-1))


def _longest_complete_section(data: pd.DataFrame) -> pd.DataFrame:
    """Return the longest run of rows in which all columns are finite (empty frame if there is none)."""
    valid = np.isfinite(data.to_numpy(dtype=float)).all(axis=1)
    edges = np.diff(np.r_[False, valid, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        return data.iloc[:0]
    index = np.argmax(ends - starts)
    return data.iloc[starts[index] : ends[index]]


def fft_aggregated_nan_safe(data: pd.DataFrame, param: str | Sequence[str] | None = None) -> pd.Series:
    """Compute one spectral aggregate per axis on the longest section in which all axes are finite.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One column per axis. Rows with NaN or infinite values in any axis are excluded from the section.
    param : str or sequence of str, optional
        The single aggregate to compute (``"centroid"``, ``"variance"``, ``"skew"`` or ``"kurtosis"``).
        Defaults to ``"centroid"``.

    Returns
    -------
    :class:`~pandas.Series`
        One value per axis, indexed by the last column level. All values are NaN if there is no finite section.

    Raises
    ------
    ValueError
        If ``param`` does not select exactly one aggregate.

    See Also
    --------
    fft_aggregated : Aggregate without section selection.

    """
    return fft_aggregated(_longest_complete_section(data), param)


def fft_aggregated_norm(data: pd.DataFrame, param: str | Sequence[str] | None = None) -> pd.Series:
    """Compute one spectral aggregate of the Euclidean norm over all axes.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One column per axis.
    param : str or sequence of str, optional
        The single aggregate to compute (``"centroid"``, ``"variance"``, ``"skew"`` or ``"kurtosis"``).
        Defaults to ``"centroid"``.

    Returns
    -------
    :class:`~pandas.Series`
        A single value indexed by ``"norm"``. NaN if the norm is empty, not finite, or all zero.

    Raises
    ------
    ValueError
        If ``param`` does not select exactly one aggregate.

    """
    return fft_aggregated(norm(data), param)


def fft_aggregated_norm_nan_safe(data: pd.DataFrame, param: str | Sequence[str] | None = None) -> pd.Series:
    """Compute one spectral aggregate of the norm on the longest section in which all axes are finite.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        One column per axis. Rows with NaN or infinite values in any axis are excluded from the section.
    param : str or sequence of str, optional
        The single aggregate to compute (``"centroid"``, ``"variance"``, ``"skew"`` or ``"kurtosis"``).
        Defaults to ``"centroid"``.

    Returns
    -------
    :class:`~pandas.Series`
        A single value indexed by ``"norm"``. NaN if there is no finite section.

    Raises
    ------
    ValueError
        If ``param`` does not select exactly one aggregate.

    """
    return fft_aggregated_norm(_longest_complete_section(data), param)
