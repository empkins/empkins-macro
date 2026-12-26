"""The generic motion features as one tpcp algorithm."""

from collections.abc import Sequence

import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.feature_extraction._body_parts import BodyParts, _as_list, _assert_unique, resolve_body_parts
from empkins_macro.feature_extraction._registry import GENERIC_FEATURES, _NothingComputedError, calculate_generic
from empkins_macro.feature_extraction._utils import _select_groups
from empkins_macro.feature_extraction.body_posture_expert._base import BaseMotionFeature

__all__ = ["GenericFeatures"]


class GenericFeatures(BaseMotionFeature):
    """Generic (statistical and spectral) features of the motion of body parts.

    Every feature is computed for every channel and every element of ``body_parts``. Use one instance per combination,
    e.g. in a :class:`~empkins_macro.feature_extraction.MotionFeatureSet`, if the channels need different body parts.

    Parameters
    ----------
    features : list of str
        Names of the features, e.g. ``["mean_norm", "std_norm"]``. The names are those of the functions in
        :mod:`empkins_macro.feature_extraction.generic`: ``..._norm`` is computed from the Euclidean norm over all
        axes, the others for every axis.
    data_format : str
        Data format (column level) to use, e.g. ``"mvnx_segment"``.
    channels : list of str
        Channels (column level) to use, e.g. ``["vel", "acc"]``.
    body_parts : list
        Every element gives its own result: a body part (``"Head"``), a body-part group (``"Trunk"``), or a list of body
        parts that form one group (``["LeftHand", "RightHand"]``, label ``"LeftHand_RightHand"``). The features of a
        group are computed for every body part and averaged.

    Other Parameters
    ----------------
    data
        The motion data passed to :meth:`extract`.
    system
        The motion capture system passed to :meth:`extract`.
    sampling_rate_hz
        The sampling rate passed to :meth:`extract` (not used).

    Attributes
    ----------
    features_ : :class:`~pandas.DataFrame`
        Features with the sorted index levels ``feature_type`` (``"generic"``), ``body_part``, ``channel``, ``type``,
        ``metric``, ``axis`` and the value column ``data``. A combination of feature, channel, and element of
        ``body_parts`` that cannot be computed (e.g. ``entropy_norm`` without a complete sample) is reported on
        ``stderr`` and missing. :meth:`extract` raises a ``ValueError`` if nothing can be computed.

    Examples
    --------
    >>> generic = GenericFeatures(
    ...     ["mean_norm", "std_norm"],
    ...     data_format="mvnx_segment",
    ...     channels=["vel", "acc"],
    ...     body_parts=["Head", "Trunk", ["LeftHand", "RightHand"]],
    ... )
    >>> generic.extract(data, system="xsens").features_  # doctest: +SKIP

    """

    _feature_type = "generic"

    features: Sequence[str]
    data_format: str
    channels: Sequence[str]
    body_parts: BodyParts

    def __init__(
        self, features: Sequence[str], *, data_format: str, channels: Sequence[str], body_parts: BodyParts
    ) -> None:
        self.features = features
        self.data_format = data_format
        self.channels = channels
        self.body_parts = body_parts

    def _compute(self, data: pd.DataFrame, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None):  # noqa: ARG002
        features = _unique_names(self.features, "features", '["mean_norm"]')
        unknown = [name for name in features if name not in GENERIC_FEATURES]
        if unknown:
            raise ValueError(f"Unknown generic feature(s) {unknown}. Available: {sorted(GENERIC_FEATURES)}")
        channels = _unique_names(self.channels, "channels", '["vel"]')
        groups = resolve_body_parts(self.body_parts, system)

        elements = [element if isinstance(element, str) else list(element) for element in self.body_parts]
        param_dict = {channel: elements for channel in channels}
        selection_cache: dict[tuple, dict[tuple, tuple]] = {}
        _select_groups(data, self.data_format, param_dict, system, selection_cache)
        self._assert_all_combinations(data, channels, [part for _, parts in groups for part in parts])

        outputs: dict[str, pd.DataFrame] = {}
        for name in features:
            try:
                output = calculate_generic(
                    name, data, self.data_format, param_dict, system=system, selection_cache=selection_cache
                )
            except _NothingComputedError:  # the reasons are already reported on stderr
                continue
            for other, other_output in outputs.items():
                shared = output.index.intersection(other_output.index)
                if len(shared):
                    raise ValueError(
                        f"The features {other!r} and {name!r} have the same labels in the output, e.g. {shared[0]}. "
                        "Use only one of them per instance."
                    )
            outputs[name] = output
        if not outputs:
            raise ValueError(
                f"None of the features {features} could be computed for any of the selected body parts and channels "
                "(e.g. no samples or only missing values). The reasons are printed on stderr."
            )
        return pd.concat(list(outputs.values())).sort_index()

    def _assert_all_combinations(self, data: pd.DataFrame, channels: list[str], body_parts: list[str]) -> None:
        """Raise a ``ValueError`` if a body part does not have one of the channels.

        Otherwise, the mean of a group would silently be computed from the remaining body parts.
        """
        columns = data.loc[:, self.data_format].columns
        available = set(zip(columns.get_level_values("body_part"), columns.get_level_values("channel"), strict=True))
        missing = [(part, channel) for channel in channels for part in body_parts if (part, channel) not in available]
        if missing:
            raise ValueError(
                f"The data format {self.data_format!r} does not contain the following combinations of body part and "
                f"channel: {list(dict.fromkeys(missing))}."
            )


def _unique_names(value: Sequence[str], parameter: str, example: str) -> list[str]:
    """Return ``value`` as a list after checking that it is a nonempty list of different names."""
    names = _as_list(value, parameter, example)
    if not all(isinstance(name, str) for name in names):
        raise TypeError(f"{parameter} must only contain names, e.g. {example}, got {names}.")
    _assert_unique(names, parameter)
    return names
