"""Helper to determine the name of the index level that contains the participant IDs."""

import warnings
from collections.abc import Iterable, Hashable

DEFAULT_PARTICIPANT_LEVEL = "participant"
LEGACY_PARTICIPANT_LEVEL = "subject"


def resolve_participant_level(
    names: Iterable[Hashable], participant_level: str | None = None, *, stacklevel: int = 3
) -> str:
    """Determine the name of the index level with participant IDs.

    Parameters
    ----------
    names : iterable of str
        available index level names
    participant_level : str, optional
        name of the index level or ``None`` to use the default name ``participant``, or, if it is not available, the
        former name ``subject`` (deprecated)
    stacklevel : int, optional
        stack level of the deprecation warning. Default: 3 (caller of the calling function)

    Returns
    -------
    str
        name of the index level with participant IDs

    Raises
    ------
    ValueError
        if the index level does not exist

    """
    names = list(names)
    level = DEFAULT_PARTICIPANT_LEVEL if participant_level is None else participant_level
    if participant_level is None and level not in names and LEGACY_PARTICIPANT_LEVEL in names:
        warnings.warn(
            f"Using '{LEGACY_PARTICIPANT_LEVEL}' as default name of the participant index level is deprecated and will "
            f"be removed in a future version. Rename the level to '{DEFAULT_PARTICIPANT_LEVEL}' or pass "
            "`participant_level`.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        level = LEGACY_PARTICIPANT_LEVEL
    if level not in names:
        raise ValueError(
            f"No index level '{level}' in {names}. Specify the level with participant IDs with `participant_level`."
        )
    return level
