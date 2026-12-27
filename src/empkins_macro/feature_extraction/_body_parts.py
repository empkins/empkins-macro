"""Resolution of the ``body_parts`` and ``pairs`` parameters of the motion features.

The rule is the same for all features: every element of the list gives its own result, and an inner list is one group.
"""

from collections.abc import Sequence
from typing import get_args

from empkins_io.sensors.motion_capture.body_parts import BODY_PART_GROUP, get_body_parts_by_group
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

__all__ = ["BodyParts", "resolve_body_parts", "resolve_pairs"]

BodyParts = Sequence[str | Sequence[str]]

_GROUP_NAMES: tuple[str, ...] = get_args(BODY_PART_GROUP)


def resolve_body_parts(body_parts: BodyParts, system: MOTION_CAPTURE_SYSTEM) -> list[tuple[str, list[str]]]:
    """Resolve ``body_parts`` to the output labels and the body parts in the data.

    Parameters
    ----------
    body_parts : list
        Every element is evaluated separately. An element is either the name of a body part (``"Head"``), the name of a
        body-part group (``"Trunk"``), or a list of body parts that form one group (``["LeftHand", "RightHand"]``).
    system : str
        Motion capture system, defines the body parts of the named groups.

    Returns
    -------
    list of tuple
        One pair ``(label, body parts)`` per element, in the same order. The label of a list is its names joined with
        ``_``, e.g. ``"LeftHand_RightHand"``.

    Raises
    ------
    TypeError
        If ``body_parts`` is not a list or an element is neither a name nor a list of names.
    ValueError
        If ``body_parts`` or a group is empty, a group contains the name of another group or a body part twice, the
        system does not define a named group, or two elements have the same label.

    """
    resolved = []
    for element in _as_list(body_parts, "body_parts", '["Head"]'):
        if isinstance(element, str):
            parts = _named_group(element, system) if element in _GROUP_NAMES else [element]
            resolved.append((element, parts))
        else:
            parts = _single_names(element, "a group in body_parts")
            resolved.append(("_".join(parts), parts))
    _assert_unique([label for label, _ in resolved], "body_parts")
    return resolved


def resolve_pairs(pairs: Sequence[Sequence[str]]) -> list[tuple[str, list[str]]]:
    """Resolve ``pairs`` to the output labels and the two body parts of every pair.

    Parameters
    ----------
    pairs : list of list of str
        Every element consists of two different body parts, e.g. ``[["LeftHand", "RightHand"], ["LeftHand", "Head"]]``.

    Returns
    -------
    list of tuple
        One pair ``(label, [first, second])`` per element, in the same order. The label is ``"<first>_<second>"``.

    Raises
    ------
    TypeError
        If ``pairs`` is not a list of lists of names.
    ValueError
        If ``pairs`` is empty, an element does not consist of two different body parts, contains the name of a body-part
        group, or is listed twice.

    """
    resolved = []
    for element in _as_list(pairs, "pairs", '[["LeftHand", "RightHand"]]'):
        if isinstance(element, str):
            raise TypeError(f'Every element of pairs must be a list of two body parts, got "{element}".')
        parts = _single_names(element, "a pair in pairs")
        if len(parts) != 2:
            raise ValueError(f"Every element of pairs must consist of two body parts, got {parts}.")
        resolved.append(("_".join(parts), parts))
    _assert_unique([label for label, _ in resolved], "pairs")
    return resolved


def _as_list(value: Sequence, name: str, example: str) -> list:
    """Return ``value`` as a list; a single name instead of a list is an error."""
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a list, e.g. {example}, got {value!r}.")
    if len(value) == 0:
        raise ValueError(f"{name} must not be empty.")
    return list(value)


def _single_names(element: Sequence[str], description: str) -> list[str]:
    """Return the names of single body parts in ``element``."""
    parts = _as_list(element, description, '["LeftHand", "RightHand"]')
    if not all(isinstance(part, str) for part in parts):
        raise TypeError(f"{description} must only contain names of body parts, got {parts}.")
    nested = [part for part in parts if part in _GROUP_NAMES]
    if nested:
        raise ValueError(
            f"{description} must only contain single body parts, but {parts} contains the group(s) {nested}. "
            "List the body parts individually, or use the group as an element of its own."
        )
    _assert_unique(parts, description)
    return parts


def _named_group(name: str, system: MOTION_CAPTURE_SYSTEM) -> list[str]:
    try:
        return list(get_body_parts_by_group(system, name))
    except KeyError:
        raise ValueError(f"The motion capture system {system!r} has no body-part group {name!r}.") from None


def _assert_unique(names: Sequence[str], description: str) -> None:
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{description} contains {duplicates} more than once.")
