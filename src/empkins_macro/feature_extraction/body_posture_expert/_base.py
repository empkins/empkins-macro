"""Base classes of the expert (body posture) features."""

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import ClassVar

import numpy as np
import pandas as pd
from biopsykit.utils.array_handling import bool_array_to_start_end_array
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import _AlgorithmWithResults
from empkins_macro.feature_extraction._body_parts import BodyParts, resolve_body_parts
from empkins_macro.feature_extraction._utils import _assert_selection_in_data, _prepare_motion_data
from empkins_macro.feature_extraction.body_posture_expert._utils import (
    _INDEX_LEVELS,
    _INDEX_LEVELS_OUT,
    _check_sampling_rate,
    _warn_if_index_mismatch,
    compute_params_from_start_end_time_array,
    start_end_array_indices_to_time,
)

__all__ = ["BaseMotionFeature"]


class BaseMotionFeature(_AlgorithmWithResults):
    """Base class for one motion feature (or one group of features that is computed together).

    Subclasses set ``_feature_name`` and implement :meth:`_compute`; :meth:`extract` handles the input checks, the
    result lifecycle, and the output format. Settings of the feature are constructor parameters, they are validated in
    :meth:`_compute` and never modified.

    Other Parameters
    ----------------
    data
        The motion data passed to :meth:`extract`.
    system
        The motion capture system passed to :meth:`extract`.
    sampling_rate_hz
        The sampling rate passed to :meth:`extract`.

    Attributes
    ----------
    features_ : :class:`~pandas.DataFrame`
        Features with the index levels ``feature_type`` (here ``"expert"``), ``body_part``, ``channel``, ``type``,
        ``metric``, ``axis`` and the value column ``data``. Several body parts are listed in the order of the parameter.

    """

    _action_methods = ("extract",)
    _feature_type: ClassVar[str] = "expert"
    _feature_name: ClassVar[str]

    data: pd.DataFrame
    system: MOTION_CAPTURE_SYSTEM
    sampling_rate_hz: float | None

    features_: pd.DataFrame

    @make_action_safe
    def extract(
        self, data: pd.DataFrame, *, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None = None
    ) -> Self:
        """Compute the feature.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            Motion capture data with the column levels ``data_format``, ``body_part``, ``channel``, ``axis``. It is not
            modified. The index contains the sample times in seconds; a :class:`~pandas.DatetimeIndex` is converted to
            seconds since the first sample (on an internal copy).
        system : str
            Motion capture system, used to resolve body-part groups such as ``"UpperExtremities"``.
        sampling_rate_hz : float, optional
            Sampling rate of ``data`` in Hz. Required by the features that detect periods (static periods, periods
            below a threshold), all others ignore it.

        Returns
        -------
        Self
            The instance with the results. Results of an earlier run are removed first; a failed run leaves none.

        Raises
        ------
        TypeError
            If ``data`` is not a DataFrame.
        ValueError
            If ``system`` is unknown, a parameter is invalid, or a required sampling rate is missing or invalid.

        """
        self._clear_results()
        self.data = data
        self.system = system
        self.sampling_rate_hz = sampling_rate_hz
        try:
            features = self._compute(_prepare_motion_data(data, system), system, sampling_rate_hz)
        except Exception:
            self._clear_results()
            raise
        self.features_ = pd.concat({self._feature_type: features}, names=["feature_type"])
        return self

    def _compute(
        self, data: pd.DataFrame, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None
    ) -> pd.DataFrame:
        """Compute the feature from the prepared data; return the (concatenated) results of :meth:`_feature_frame`."""
        raise NotImplementedError

    def _feature_frame(self, values: Mapping[str, float], *, body_part: str, channel: str, axis: str) -> pd.DataFrame:
        """Bring ``values`` (metric -> value) into the output format, without the ``feature_type`` level."""
        frame = pd.concat({(body_part, self._feature_name, channel, axis): pd.Series(values)}, names=_INDEX_LEVELS)
        return pd.DataFrame(frame.reorder_levels(_INDEX_LEVELS_OUT), columns=["data"])


class _BaseMotionEventFeature(BaseMotionFeature):
    """Base class for features that describe the periods in which a condition holds.

    Subclasses implement :meth:`_detect` and :meth:`_resolve`. The periods, their times, and the statistics are derived
    in the same way for all features.
    """

    data_format: str
    channel: str

    periods_: pd.DataFrame

    def _resolve(self, system: MOTION_CAPTURE_SYSTEM) -> list[tuple[str, list[str]]]:
        """Return the label and the body parts of every result."""
        raise NotImplementedError

    def _detect(
        self, data: pd.DataFrame, label: str, parts: Sequence[str], sampling_rate_hz: float
    ) -> tuple[np.ndarray | None, int | None]:
        """Return for every sample whether the condition holds (for all ``parts``) and the number of valid samples.

        The first value is ``None`` if the condition is undefined for this input (all features are NaN then). Count and
        ratio refer to the valid samples, or to the whole recording if the second value is ``None``.
        """
        raise NotImplementedError

    def _additional_values(self, label: str) -> dict[str, float]:  # noqa: ARG002
        """Return features that are listed before the period statistics."""
        return {}

    def _compute(
        self, data: pd.DataFrame, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None
    ) -> pd.DataFrame:
        if sampling_rate_hz is None:
            raise ValueError(f"{type(self).__name__} requires sampling_rate_hz.")
        sampling_rate_hz = _check_sampling_rate(sampling_rate_hz)
        elements = self._resolve(system)
        _assert_selection_in_data(
            data, self.data_format, [self.channel], [part for _, parts in elements for part in parts]
        )
        _warn_if_index_mismatch(data, sampling_rate_hz)  # once, not for every element
        periods, features = {}, []
        for label, parts in elements:
            mask, n_valid = self._detect(data, label, parts, sampling_rate_hz)
            bounds = bool_array_to_start_end_array(np.zeros(len(data), dtype=bool) if mask is None else mask)
            periods[label] = start_end_array_indices_to_time(data, bounds, sampling_rate_hz)
            statistics = compute_params_from_start_end_time_array(
                None if mask is None else periods[label], data, sampling_rate_hz, n_valid, check_index=False
            )
            values = {**self._additional_values(label), **statistics.to_dict()}
            features.append(self._feature_frame(values, body_part=label, channel=self.channel, axis="norm"))
        self.periods_ = pd.concat(periods, names=["body_part", "period"])
        return pd.concat(features)


def _resolve_joints(body_parts: BodyParts, system: MOTION_CAPTURE_SYSTEM) -> list[str]:
    """Return the names in ``body_parts`` or raise a ``ValueError`` if an element is a group."""
    resolved = resolve_body_parts(body_parts, system)
    for label, parts in resolved:
        if parts != [label]:
            raise ValueError(
                f"The feature is only defined for single joints, but {label!r} is a group ({', '.join(parts)}). "
                "List the joints individually, every element of body_parts gives its own result."
            )
    return [label for label, _ in resolved]


def _check_number(value: float, name: str) -> None:
    """Raise an error if a parameter is not a number, e.g. a quoted number in a configuration."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number, got {value!r} ({type(value).__name__}).")
    if np.isnan(value):
        raise ValueError(f"{name} must not be NaN.")
