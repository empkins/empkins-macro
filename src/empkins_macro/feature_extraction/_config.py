"""Configuration format (YAML file or mapping) of :class:`~empkins_macro.feature_extraction.MotionFeatureSet`."""

import copy
import difflib
import inspect
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tpcp import Algorithm

from empkins_macro.feature_extraction._generic_features import GenericFeatures
from empkins_macro.feature_extraction.body_posture_expert import (
    AbsoluteMovement,
    BelowThreshold,
    EuclideanDistance,
    Flexion,
    RangeOfMotion,
    StaticPeriods,
)

# algorithms that can be used as "type"
_ALGORITHMS: dict[str, type[Algorithm]] = {
    algorithm.__name__: algorithm
    for algorithm in (
        AbsoluteMovement,
        BelowThreshold,
        EuclideanDistance,
        Flexion,
        GenericFeatures,
        RangeOfMotion,
        StaticPeriods,
    )
}

_TOP_LEVEL_KEYS = ("parameters", "features")
_EXTRACT_ARGUMENTS = ("sampling_rate", "sampling_rate_hz", "system")

_TAG = "tag:yaml.org,2002:"
# YAML 1.2 core schema. The order matters: every int also matches the float pattern.
_NUMBERS = (
    (f"{_TAG}int", re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$"), "-+0123456789"),
    (
        f"{_TAG}float",
        re.compile(
            r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
            r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
        ),
        "-+.0123456789",
    ),
)

_MAX_FLOW_LENGTH = 100


class _ConfigLoader(yaml.SafeLoader):
    """Safe loader with the scalars of YAML 1.2 (PyYAML implements 1.1) and without duplicate keys."""

    # Own table instead of the inherited one: no yes/no/on/off, no dates, no octal 010, no base 60 (1:30).
    yaml_implicit_resolvers = {}  # noqa: RUF012

    def compose_mapping_node(self, anchor: str | None) -> yaml.MappingNode:
        # Checked before "<<" is resolved, so overriding a merged key is not a duplicate.
        node = super().compose_mapping_node(anchor)
        first_lines = {}
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode):
                continue
            identity = (key.tag, key.value)
            if identity in first_lines:
                hint = ", use one '<<: [*a, *b]' to merge several mappings" if key.tag == f"{_TAG}merge" else ""
                raise yaml.MarkedYAMLError(
                    problem=f"the key {key.value!r} is already defined in line {first_lines[identity]}{hint}",
                    problem_mark=key.start_mark,
                )
            first_lines[identity] = key.start_mark.line + 1
        return node

    def _construct_int(self, node: yaml.ScalarNode) -> int:
        value = self.construct_scalar(node)
        return int(value, {"0o": 8, "0x": 16}.get(value[:2], 10))


for _tag, _pattern, _first in (
    (f"{_TAG}bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), "tTfF"),
    (f"{_TAG}null", re.compile(r"^(?:~|null|Null|NULL|)$"), ["~", "n", "N", ""]),
    (f"{_TAG}merge", re.compile(r"^<<$"), "<"),
    *_NUMBERS,
):
    _ConfigLoader.add_implicit_resolver(_tag, _pattern, list(_first))
_ConfigLoader.add_constructor(f"{_TAG}int", _ConfigLoader._construct_int)


class _ConfigDumper(yaml.SafeDumper):
    """Safe dumper without aliases and with short lists in one line."""

    def ignore_aliases(self, data: Any) -> bool:  # noqa: ARG002
        return True

    def _represent_list(self, data: list) -> yaml.SequenceNode:
        return self.represent_sequence(f"{_TAG}seq", data, flow_style=len(str(data)) <= _MAX_FLOW_LENGTH)


# In addition to the resolvers of YAML 1.1: strings such as "5e-5" are quoted for both versions.
for _tag, _pattern, _first in _NUMBERS:
    _ConfigDumper.add_implicit_resolver(_tag, _pattern, list(_first))
_ConfigDumper.add_representer(list, _ConfigDumper._represent_list)


def load_features(source: str | os.PathLike | Mapping[str, Any]) -> list[tuple[str, Algorithm]]:
    """Create the named algorithms described by a configuration.

    Parameters
    ----------
    source : str, path-like or mapping
        Path to a YAML file or the loaded content of such a file. A mapping is not modified.

    Returns
    -------
    list of tuple
        Pairs of name and algorithm in the order of the configuration.

    Raises
    ------
    ValueError
        If the configuration is not valid.
    """
    if isinstance(source, (str, os.PathLike)):
        where = f"{os.fspath(source)}: "
        config = _read_yaml(source)
    else:
        where = ""
        config = source
    if not isinstance(config, Mapping):
        raise ValueError(f"{where}The configuration must be a mapping with the key 'features', got {_kind(config)}.")  # noqa: TRY004
    unknown = [key for key in config if key not in _TOP_LEVEL_KEYS]
    if unknown:
        raise ValueError(f"{where}Unknown top-level keys {unknown}, allowed are {list(_TOP_LEVEL_KEYS)}.")
    entries = config.get("features")
    if entries is None or (isinstance(entries, Mapping) and not entries):
        raise ValueError(f"{where}'features' is missing or empty, at least one feature is required.")
    if not isinstance(entries, Mapping):
        raise ValueError(f"{where}'features' must map unique names to features, got {_kind(entries)}.")  # noqa: TRY004
    return [(name, _create_algorithm(name, entry, where)) for name, entry in entries.items()]


def dump_features(features: Iterable[tuple[str, Algorithm]], path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Describe named algorithms as a configuration, the inverse of :func:`load_features`.

    Parameters
    ----------
    features : iterable of tuple
        Pairs of a unique name and an algorithm.
    path : str or path-like, optional
        YAML file to write. An existing file is replaced.

    Returns
    -------
    dict
        The configuration, consisting of plain Python types only.

    Raises
    ------
    ValueError
        If the features cannot be described by a configuration. In this case, no file is written.
    """
    entries = {}
    for name, algorithm in features:
        _check_name(name, "")
        if name in entries:
            raise ValueError(f"The names of the features must be unique, got {name!r} twice.")
        type_name = type(algorithm).__name__
        if _ALGORITHMS.get(type_name) is not type(algorithm):
            raise ValueError(
                f"Feature {name!r}: {type_name} is not supported in a configuration, available are "
                f"{sorted(_ALGORITHMS)}."
            )
        entries[name] = {"type": type_name}
        for parameter in inspect.signature(type(algorithm)).parameters:
            entries[name][parameter] = _to_plain(
                getattr(algorithm, parameter), f"Feature {name!r}: The parameter {parameter!r}"
            )
    if not entries:
        raise ValueError("features must contain at least one (name, algorithm) pair.")
    config = {"features": entries}
    if path is not None:
        text = yaml.dump(
            config, Dumper=_ConfigDumper, sort_keys=False, allow_unicode=True, default_flow_style=False, width=120
        )
        Path(path).write_text(text, encoding="utf-8")
    return config


def _read_yaml(path: str | os.PathLike) -> Any:
    with Path(path).open("rb") as file:
        try:
            config = yaml.load(file, Loader=_ConfigLoader)
        except (yaml.YAMLError, ValueError) as e:
            raise ValueError(f"{os.fspath(path)}: The file is not valid YAML: {e}") from e
    if config is None:
        raise ValueError(f"{os.fspath(path)}: The file is empty.")
    return config


def _create_algorithm(name: Any, entry: Any, where: str) -> Algorithm:
    _check_name(name, where)
    where = f"{where}Feature {name!r}: "
    if not isinstance(entry, Mapping):
        raise ValueError(f"{where}The entry must be a mapping with 'type' and parameters, got {_kind(entry)}.")  # noqa: TRY004
    if "type" not in entry:
        raise ValueError(f"{where}'type' is missing, available are {sorted(_ALGORITHMS)}.")
    type_name = entry["type"]
    if not isinstance(type_name, str) or type_name not in _ALGORITHMS:
        raise ValueError(
            f"{where}Unknown type {type_name!r}{_suggestion(type_name, _ALGORITHMS)}, available are "
            f"{sorted(_ALGORITHMS)}."
        )
    algorithm = _ALGORITHMS[type_name]
    allowed = inspect.signature(algorithm).parameters
    # Every value is copied on its own, because YAML anchors make several entries share the same list.
    parameters = {key: copy.deepcopy(value) for key, value in entry.items() if key != "type"}
    for key in parameters:
        if key in allowed:
            continue
        if key in _EXTRACT_ARGUMENTS:
            raise ValueError(
                f"{where}{key!r} describes the recording and is not part of the configuration, pass it to extract, "
                "e.g. extract(data, system='xsens', sampling_rate_hz=60)."
            )
        raise ValueError(
            f"{where}Unknown parameter {key!r}{_suggestion(key, allowed)}, {type_name} has the parameters "
            f"{list(allowed)}."
        )
    missing = [key for key, p in allowed.items() if p.default is inspect.Parameter.empty and key not in parameters]
    if missing:
        raise ValueError(f"{where}Missing required parameters {missing} of {type_name}.")
    return algorithm(**parameters)


def _check_name(name: Any, where: str) -> None:
    """Allow only names that can be addressed by ``set_params(features__<name>__<parameter>=...)``."""
    if not isinstance(name, str):
        raise ValueError(f"{where}The name of a feature must be a string, got {name!r}. Put it in quotes.")  # noqa: TRY004
    if not name or "__" in name or name.endswith("_"):
        raise ValueError(
            f"{where}Invalid feature name {name!r}: it must not be empty, contain '__' or end with '_', because "
            "parameters are addressed as features__<name>__<parameter>."
        )


def _suggestion(name: Any, options: Iterable[str]) -> str:
    matches = difflib.get_close_matches(str(name), list(options), n=1)
    return f" (did you mean {matches[0]!r}?)" if matches else ""


def _kind(value: Any) -> str:
    return "nothing" if value is None else f"{type(value).__name__} {value!r}"


def _to_plain(value: Any, where: str) -> Any:
    """Convert to types that YAML can represent, as an independent copy."""
    if isinstance(value, (np.generic, np.ndarray)):
        value = value.tolist()
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_plain(item, where) for item in value]
    if isinstance(value, Mapping) and all(type(key) is str for key in value):
        return {key: _to_plain(item, where) for key, item in value.items()}
    raise ValueError(f"{where} contains a {type(value).__name__}, which is not supported in a configuration.")
