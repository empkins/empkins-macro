"""The generic motion features as one tpcp algorithm."""

from collections.abc import Sequence

import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM

from empkins_macro.feature_extraction._body_parts import BodyParts, _as_list, _assert_unique, resolve_body_parts
from empkins_macro.feature_extraction._registry import GENERIC_FEATURES, _NothingComputedError, calculate_generic
from empkins_macro.feature_extraction._utils import _assert_selection_in_data
from empkins_macro.feature_extraction.body_posture_expert._base import BaseMotionFeature

__all__ = ["GenericFeatures"]


class GenericFeatures(BaseMotionFeature):
    """Generic (statistical and spectral) features of the motion of body parts.

    Every feature is computed for every channel and every element of ``body_parts``. Use one instance per combination,
    e.g. in a :class:`~empkins_macro.feature_extraction.MotionFeatureSet`, if the channels need different body parts.

    Parameters
    ----------
    features : list of str
        Names of the features, e.g. ``["mean_norm", "std_norm"]``, see the table in the notes.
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

    Notes
    -----
    The following features are available. Features ending in ``_norm`` or ``_norm_nan_safe`` are computed from the
    Euclidean norm over all axes (index level ``axis``: ``"norm"``), all others for every axis. The label is the value
    of the index levels ``type`` and ``metric``.

    ================================ ============================== ================================================
    Feature                          Label                          Description
    ================================ ============================== ================================================
    ``max_val``                      ``max_val``                    Maximum
    ``max_val_norm``                 ``max_val``                    Maximum of the norm
    ``abs_max``                      ``abs_max``                    Maximum of the absolute values
    ``abs_max_norm``                 ``abs_max``                    Same value as ``max_val_norm``
    ``std``                          ``std``                        Standard deviation
    ``std_norm``                     ``std``                        Standard deviation of the norm
    ``mean``                         ``mean``                       Mean
    ``mean_norm``                    ``mean``                       Mean of the norm
    ``mean_abs``                     ``abs_mean``                   Mean of the absolute values
    ``cov``                          ``cov``                        Coefficient of variation (std divided by mean)
    ``cov_norm``                     ``cov``                        Coefficient of variation of the norm
    ``entropy``                      ``entropy``                    Entropy of the values scaled to 0...1
    ``entropy_norm``                 ``entropy``                    Entropy of the norm scaled to 0...1
    ``zero_crossings``               ``zero_crossing``              Number of zero crossings
    ``mean_crossings_norm``          ``mean_crossing``              Number of times the norm crosses its mean
    ``abs_energy``                   ``abs_energy``                 Sum of the squared values
    ``abs_energy_norm``              ``abs_energy``                 Sum of the squared norm
    ``fft_aggregated``               ``fft_aggregated_<aggregate>`` Shape of the spectrum, see below
    ``fft_aggregated_norm``          ``fft_aggregated_<aggregate>`` Same for the norm
    ``fft_aggregated_nan_safe``      ``fft_aggregated_<aggregate>`` Same for the longest section without missing data
    ``fft_aggregated_norm_nan_safe`` ``fft_aggregated_<aggregate>`` Same for the norm of this section
    ================================ ============================== ================================================

    The FFT features give one row for each of the aggregates ``centroid``, ``variance``, ``skew`` and ``kurtosis`` of
    the absolute Fourier spectrum. The variants with and without ``_nan_safe`` have the same labels and cannot be
    combined in one instance.

    Missing samples (NaN) are not treated in the same way by all features. Interpolate them first if the features are to
    be compared with each other:

    - ``max_val``, ``abs_max``, ``mean``, ``mean_abs``, ``std`` and ``cov`` ignore them for every axis; ``mean_norm``
      and ``std_norm`` ignore samples with NaN in any axis.
    - ``entropy_norm``, ``abs_energy`` and ``abs_energy_norm`` remove samples with NaN in any axis. The energy is a sum
      and becomes smaller by this.
    - ``fft_aggregated_nan_safe`` and ``fft_aggregated_norm_nan_safe`` use the longest section without missing data.
    - ``entropy`` and ``fft_aggregated`` are NaN for every axis with a missing sample.
    - The norm features ``max_val_norm``, ``abs_max_norm``, ``cov_norm`` and ``fft_aggregated_norm`` are NaN if any axis
      has a missing sample.
    - ``zero_crossings`` (for every axis) and ``mean_crossings_norm`` (any axis) skip them: a gap counts as one crossing
      if the values before and after it are on different sides of the threshold.

    For a group, body parts whose result is NaN are left out of the average without a warning.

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
        body_parts = resolve_body_parts(self.body_parts, system)
        _assert_selection_in_data(data, self.data_format, channels, [part for _, parts in body_parts for part in parts])
        groups = {(label, channel): parts for channel in channels for label, parts in body_parts}

        outputs: dict[str, pd.DataFrame] = {}
        for name in features:
            try:
                output = calculate_generic(name, data, self.data_format, groups)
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


def _unique_names(value: Sequence[str], parameter: str, example: str) -> list[str]:
    """Return ``value`` as a list after checking that it is a nonempty list of different names."""
    names = _as_list(value, parameter, example)
    if not all(isinstance(name, str) for name in names):
        raise TypeError(f"{parameter} must only contain names, e.g. {example}, got {names}.")
    _assert_unique(names, parameter)
    return names
