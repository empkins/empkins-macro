import sys
from collections.abc import Callable, Sequence
from typing import Any, get_args

import pandas as pd
from biopsykit.utils._datatype_validation_helper import _assert_has_columns_any_level
from empkins_io.sensors.motion_capture.body_parts import BODY_PART_GROUP, get_all_body_parts, get_body_parts_by_group
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.utils._types import str_t


def _prepare_motion_data(data: pd.DataFrame, system: str) -> pd.DataFrame:
    """Check the input of a motion feature algorithm and return a shallow copy with a time index in seconds.

    The values are shared with ``data`` (bit-identical results, no memory-layout change). Only the index of the copy is
    replaced, so the caller's data stay untouched. A :class:`~pandas.DatetimeIndex` is converted to seconds since the
    first sample, every other index is kept.

    Raises
    ------
    TypeError
        If ``data`` is not a DataFrame.
    ValueError
        If ``system`` is unknown.

    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if system not in get_args(MOTION_CAPTURE_SYSTEM):
        raise ValueError(f"Unknown motion capture system: {system!r}. Supported: {get_args(MOTION_CAPTURE_SYSTEM)}")
    work = data.copy(deep=False)
    if isinstance(work.index, pd.DatetimeIndex):
        if len(work):
            work.index = pd.Index((work.index - work.index[0]).total_seconds(), name=work.index.name)
        else:
            work.index = pd.Index([], dtype=float, name=work.index.name)
    return work


def _sanitize_multicolumn_input(
    data: pd.DataFrame, data_format: str, param_dict: dict[str, str_t], system: str
) -> dict[tuple, tuple]:
    """Validate ``param_dict`` against ``data`` and resolve it to column selectors.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with a column MultiIndex.
    data_format : str
        Data format that must be present in the columns.
    param_dict : dict
        Maps channels to body parts, body-part groups or lists of them.
    system : str
        Motion capture system, used to resolve body-part groups.

    Returns
    -------
    dict
        Maps ``(group label, channel)`` to ``(body parts, channel, slice(None))`` in the order of ``param_dict``.

    Raises
    ------
    biopsykit.utils.exceptions.ValidationError
        (a ``ValueError``) If the data format, a channel or a body part is missing in ``data``.

    """
    _assert_has_columns_any_level(data, [[data_format]])
    _assert_has_columns_any_level(data, [list(param_dict)])

    param_dict_out = {}
    for channel in param_dict:
        body_parts = param_dict[channel]
        if isinstance(body_parts, str):
            body_parts = [body_parts]
        body_part_dict = dict([_extract_body_part(system=system, body_parts=body_part) for body_part in body_parts])
        for key, body_parts in body_part_dict.items():
            _assert_has_columns_any_level(data, [body_parts])
            param_dict_out[(key, channel)] = tuple(body_parts)

    param_dict_out = {key: (param_dict_out[key], key[1], slice(None)) for key in param_dict_out}

    return param_dict_out


def _sanitize_output(
    data_dict: dict[tuple, pd.Series],
    type_name: str,
    index_names: Sequence[str],
    new_index_order: Sequence[str] | None = None,
    metric_name: str | None = None,
) -> pd.DataFrame:
    """Combine group results into a feature frame with the single value column ``data``.

    Parameters
    ----------
    data_dict : dict
        Maps ``(group label, channel)`` to a :class:`~pandas.Series` indexed by axis.
    type_name : str
        Value of the index level ``type``.
    index_names : sequence of str
        Names of the index levels, in the order of construction.
    new_index_order : sequence of str, optional
        Level order of the returned index. ``None`` keeps the construction order.
    metric_name : str, optional
        Value of the index level ``metric``. Defaults to ``type_name``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the column ``data``.

    """
    if metric_name is None:
        metric_name = type_name

    data = pd.concat(data_dict)
    data = pd.concat({type_name: data})
    data = pd.concat({metric_name: data})
    data.index = data.index.set_names(index_names)
    if new_index_order:
        data = data.reorder_levels(new_index_order)

    return pd.DataFrame(data, columns=["data"])


def _select_groups(
    data: pd.DataFrame,
    data_format: str,
    param_dict: dict[str, Any],
    system: MOTION_CAPTURE_SYSTEM,
    selection_cache: dict[tuple, dict[tuple, tuple]] | None = None,
) -> dict[tuple, tuple]:
    """Return the result of :func:`_sanitize_multicolumn_input`, stored in and read from ``selection_cache`` if given.

    The parameters and the use of the cache are described in :func:`_apply_func_per_group`.
    """
    if selection_cache is None:
        return _sanitize_multicolumn_input(data, data_format, param_dict, system)
    cache_key = (data_format, repr(param_dict), system)
    if cache_key not in selection_cache:
        selection_cache[cache_key] = _sanitize_multicolumn_input(data, data_format, param_dict, system)
    return selection_cache[cache_key]


def _apply_func_per_group(
    data: pd.DataFrame,
    data_format: str,
    func_name: Callable,
    param_dict: dict[str, Any],
    system: MOTION_CAPTURE_SYSTEM,
    *,
    selection_cache: dict[tuple, dict[tuple, tuple]] | None = None,
    **kwargs,
) -> dict[tuple, pd.Series]:
    """Apply ``func_name`` to every configured body-part group and average over the body parts of the group.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select.
    func_name : callable
        Calculator that maps the data of one body part and channel to a :class:`~pandas.Series` indexed by axis.
    param_dict : dict
        Maps channels to body parts or body-part groups, see :func:`_sanitize_multicolumn_input`.
    system : str
        Motion capture system, used to resolve body-part groups.
    selection_cache : dict, optional
        If given, the validated column selection is stored in and read from this dictionary, so that several features
        computed on the same ``data`` with the same ``data_format``, ``param_dict`` and ``system`` validate and resolve
        the selection only once. Only share one cache between calls that use the same ``data``. Neither the order of
        the groups nor the computed values depend on the cache.
    **kwargs
        Passed on to ``func_name``.

    Returns
    -------
    dict
        Maps ``(group label, channel)`` to the :class:`~pandas.Series` of group-averaged values. Groups whose
        computation raises a ``ValueError`` (e.g. empty slices) are reported on ``stderr`` and skipped.

    """
    col_idx_groups = _select_groups(data, data_format, param_dict, system, selection_cache)
    data = data.loc[:, data_format]

    return_dict = {}
    for key, col_idxs in col_idx_groups.items():
        data_slice = data.loc[:, col_idxs]
        try:
            res = data_slice.T.groupby(["body_part", "channel"]).apply(lambda df: func_name(df.T, **kwargs))
            res = res.T
            if data_slice.empty:
                raise ValueError("")
        except ValueError as e:
            # If the slice is empty, we get a ValueError. In this case, we skip the slice.
            print(
                f"Feature extraction error when computing {func_name.__name__} for col_idxs {col_idxs}, "
                f"skipping this slice: ",
                e,
                file=sys.stderr,
            )
            continue
        return_dict[key] = res.mean(axis=1)
    return return_dict


def _extract_body_part(system: MOTION_CAPTURE_SYSTEM, body_parts: str | Sequence[str]) -> tuple[str, Sequence[str]]:
    if body_parts is None:
        return "TotalBody", get_all_body_parts(system=system)
    if isinstance(body_parts, list) and len(body_parts) == 1:
        # unwrap singleton list
        body_parts = body_parts[0]
    if isinstance(body_parts, str):
        if body_parts in get_args(BODY_PART_GROUP):
            return body_parts, get_body_parts_by_group(system, body_parts)
        return body_parts, [body_parts]

    return "_".join(body_parts), body_parts
