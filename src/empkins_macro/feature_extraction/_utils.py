import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, get_args

import pandas as pd
from biopsykit.utils._datatype_validation_helper import _assert_has_columns_any_level
from empkins_io.sensors.motion_capture.body_parts import BODY_PART_GROUP, get_all_body_parts, get_body_parts_by_group
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM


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


def _groups_from_param_dict(
    data: pd.DataFrame, data_format: str, param_dict: dict[str, Any], system: MOTION_CAPTURE_SYSTEM
) -> dict[tuple[str, str], Sequence[str]]:
    """Resolve ``param_dict`` of the gait features to the groups for :func:`_apply_func_per_group`.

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
        Maps ``(group label, channel)`` to the body parts of the group in the order of ``param_dict``.

    Raises
    ------
    biopsykit.utils.exceptions.ValidationError
        (a ``ValueError``) If the data format, a channel or a body part is missing in ``data``.

    """
    groups = {}
    for channel, body_parts in param_dict.items():
        for element in [body_parts] if isinstance(body_parts, str) else body_parts:
            label, parts = _extract_body_part(system=system, body_parts=element)
            groups[(label, channel)] = parts
    _assert_groups_in_data(data, data_format, list(param_dict), groups.values())
    return groups


def _assert_groups_in_data(
    data: pd.DataFrame, data_format: str, channels: Sequence[str], groups: Iterable[Sequence[str]]
) -> None:
    """Raise a ``ValidationError`` if the data format, a channel or a body part of a group is missing in ``data``."""
    for names in ([data_format], channels, *groups):
        _assert_has_columns_any_level(data, [names])


def _assert_selection_in_data(
    data: pd.DataFrame, data_format: str, channels: Sequence[str], body_parts: Iterable[str]
) -> None:
    """Raise a ``ValueError`` if ``data`` does not contain every channel of every body part in ``data_format``.

    Otherwise, a group could silently be computed from the remaining body parts. The first three column levels are the
    data format, the body part, and the channel.
    """
    for name, value in (("data_format", data_format), *(("channel", channel) for channel in channels)):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a single name, got {value!r}.")
    if data.columns.nlevels < 3:
        raise ValueError("data must have the column levels data_format, body_part, channel, axis.")
    available = {tuple(column[:3]) for column in data.columns}
    formats = {column[0] for column in available}
    if data_format not in formats:
        raise ValueError(f"The data do not contain the data format {data_format!r}, available are {_names(formats)}.")
    available = {column[1:] for column in available if column[0] == data_format}
    body_parts = list(dict.fromkeys(body_parts))
    for description, selected, existing in (
        ("body part(s)", body_parts, {part for part, _ in available}),
        ("channel(s)", channels, {channel for _, channel in available}),
    ):
        missing = [name for name in selected if name not in existing]
        if missing:
            raise ValueError(
                f"The data format {data_format!r} does not contain the {description} {missing}, available are "
                f"{_names(existing)}."
            )
    missing = [(part, channel) for channel in channels for part in body_parts if (part, channel) not in available]
    if missing:
        raise ValueError(
            f"The data format {data_format!r} does not contain the following combinations of body part and channel: "
            f"{missing}."
        )


def _names(values: Iterable) -> list[str]:
    return sorted(str(value) for value in values)


def _sanitize_output(
    data_dict: dict[tuple, pd.Series],
    type_name: str,
    index_names: Sequence[str],
    new_index_order: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Combine group results into a feature frame with the single value column ``data``.

    Parameters
    ----------
    data_dict : dict
        Maps ``(group label, channel)`` to a :class:`~pandas.Series` indexed by axis.
    type_name : str
        Value of the index levels ``type`` and ``metric``.
    index_names : sequence of str
        Names of the index levels, in the order of construction.
    new_index_order : sequence of str, optional
        Level order of the returned index. ``None`` keeps the construction order.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the column ``data``.

    """
    data = pd.concat(data_dict)
    data = pd.concat({type_name: data})
    data = pd.concat({type_name: data})
    data.index = data.index.set_names(index_names)
    if new_index_order:
        data = data.reorder_levels(new_index_order)

    return pd.DataFrame(data, columns=["data"])


def _apply_func_per_group(
    data: pd.DataFrame,
    data_format: str,
    func_name: Callable,
    groups: Mapping[tuple[str, str], Sequence[str]],
    **kwargs,
) -> dict[tuple, pd.Series]:
    """Apply ``func_name`` to every body-part group and average over the body parts of the group.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select.
    func_name : callable
        Calculator that maps the data of one body part and channel to a :class:`~pandas.Series` indexed by axis.
    groups : dict
        Maps ``(group label, channel)`` to the body parts of the group, which must exist in ``data``.
    **kwargs
        Passed on to ``func_name``.

    Returns
    -------
    dict
        Maps ``(group label, channel)`` to the :class:`~pandas.Series` of group-averaged values, in the order of
        ``groups``. Groups whose computation raises a ``ValueError`` (e.g. empty slices) are reported on ``stderr`` and
        skipped.

    """
    data = data.loc[:, data_format]

    return_dict = {}
    for (label, channel), body_parts in groups.items():
        col_idxs = (tuple(body_parts), channel, slice(None))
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
        return_dict[(label, channel)] = res.mean(axis=1)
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
