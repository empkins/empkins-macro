"""Combination of several motion features."""

import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM
from tpcp import Algorithm, make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import _AlgorithmWithResults

_FEATURE_INDEX = ["feature_type", "body_part", "channel", "type", "metric", "axis"]


class MotionFeatureSet(_AlgorithmWithResults):
    """Extract several motion features from the same recording.

    Every entry has a name, so its parameters can be read and changed individually, e.g. with
    ``set_params(features__static_hands__threshold=1e-4)``.

    Parameters
    ----------
    features : list of tuple
        Pairs of a unique name and an algorithm. Supported are the expert features of
        :mod:`empkins_macro.feature_extraction.body_posture_expert` (e.g. ``StaticPeriods``),
        :class:`~empkins_macro.feature_extraction.MotionFeatureExtractor`, and every other algorithm with the action
        ``extract(data, *, system, sampling_rate_hz)`` and a result ``features_`` in the same format.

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
    algorithms_ : dict
        The algorithms with their results by name, e.g. ``algorithms_["static_hands"].periods_``. The algorithms in
        ``features`` themselves are not changed.
    features_ : :class:`~pandas.DataFrame`
        The features of all entries, sorted by the index levels ``feature_type``, ``body_part``, ``channel``, ``type``,
        ``metric`` and ``axis``. The names of the entries are not part of the index.

    Examples
    --------
    >>> from empkins_macro.feature_extraction.body_posture_expert import StaticPeriods
    >>> static_head = StaticPeriods(body_parts=["Head"], data_format="mvnx_segment")
    >>> feature_set = MotionFeatureSet([("static_head", static_head)])
    >>> feature_set.extract(data, system="xsens", sampling_rate_hz=60).features_  # doctest: +SKIP

    Compare several thresholds:

    >>> from sklearn.model_selection import ParameterGrid
    >>> for params in ParameterGrid({"features__static_head__threshold": [1e-5, 1e-4]}):  # doctest: +SKIP
    ...     feature_set.clone().set_params(**params).extract(data, system="xsens", sampling_rate_hz=60)

    """

    _action_methods = ("extract",)
    _composite_params = ("features",)

    features: list[tuple[str, Algorithm]]

    data: pd.DataFrame
    system: MOTION_CAPTURE_SYSTEM
    sampling_rate_hz: float | None

    algorithms_: dict[str, Algorithm]
    features_: pd.DataFrame

    def __init__(self, features: list[tuple[str, Algorithm]]) -> None:
        self.features = features

    @make_action_safe
    def extract(
        self, data: pd.DataFrame, *, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None = None
    ) -> Self:
        """Extract all features.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            Motion capture data. It is not modified.
        system : str
            Motion capture system.
        sampling_rate_hz : float, optional
            Sampling rate of ``data`` in Hz, passed to every algorithm. Required if one of them needs it.

        Returns
        -------
        Self
            The instance with ``algorithms_`` and ``features_``. A failed run leaves no results.

        Raises
        ------
        ValueError
            If ``features`` is empty, a name is used twice, two entries compute the same feature (same index), or one of
            the algorithms raises it.

        """
        self._clear_results()
        self.data = data
        self.system = system
        self.sampling_rate_hz = sampling_rate_hz
        if not self.features:
            raise ValueError("features must contain at least one (name, algorithm) pair.")
        names = [name for name, _ in self.features]
        if len(set(names)) != len(names):
            raise ValueError(f"The names of the features must be unique, got {names}.")

        algorithms, outputs = {}, {}
        for name, template in self.features:
            algorithm = template.clone().extract(data, system=system, sampling_rate_hz=sampling_rate_hz)
            output = algorithm.features_
            if list(output.index.names) != _FEATURE_INDEX:
                raise ValueError(f"features_ of {name!r} must have the index levels {_FEATURE_INDEX}.")
            for other, other_output in outputs.items():
                shared = output.index.intersection(other_output.index)
                if len(shared):
                    raise ValueError(
                        f"{name!r} and {other!r} compute the same feature, e.g. {shared[0]}. "
                        "To compare parameters, run the feature set once per setting with set_params."
                    )
            algorithms[name], outputs[name] = algorithm, output

        self.algorithms_ = algorithms
        self.features_ = pd.concat(list(outputs.values())).sort_index()
        return self
