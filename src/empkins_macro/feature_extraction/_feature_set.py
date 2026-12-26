"""Combination of several motion features."""

import os
from collections.abc import Mapping
from typing import Any

import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM
from tpcp import Algorithm, make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import _AlgorithmWithResults
from empkins_macro.feature_extraction._config import dump_features, load_features

_FEATURE_INDEX = ["feature_type", "body_part", "channel", "type", "metric", "axis"]


class MotionFeatureSet(_AlgorithmWithResults):
    """Extract several motion features from the same recording.

    Every entry has a name, so its parameters can be read and changed individually, e.g. with
    ``set_params(features__static_hands__threshold=1e-4)``. A feature set can be read from and written to a
    configuration file, see :meth:`from_config` and :meth:`to_config`.

    Parameters
    ----------
    features : list of tuple
        Pairs of a unique name and an algorithm. Supported are the expert features of
        :mod:`empkins_macro.feature_extraction.body_posture_expert` (e.g. ``StaticPeriods``), the generic features
        (:class:`~empkins_macro.feature_extraction.GenericFeatures`), and every other algorithm with the action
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
    >>> from empkins_macro.feature_extraction import GenericFeatures
    >>> from empkins_macro.feature_extraction.body_posture_expert import StaticPeriods
    >>> static_head = StaticPeriods(body_parts=["Head"], data_format="mvnx_segment")
    >>> velocity = GenericFeatures(["mean_norm"], data_format="mvnx_segment", channels=["vel"], body_parts=["Head"])
    >>> feature_set = MotionFeatureSet([("static_head", static_head), ("velocity", velocity)])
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

    @classmethod
    def from_config(cls, source: str | os.PathLike | Mapping[str, Any]) -> Self:
        """Create a feature set from a configuration.

        A configuration has the following top-level keys:

        - ``features`` (required): maps the unique name of every feature to an entry. ``type`` is the class name of the
          algorithm, all other keys are its constructor parameters. The order is kept.
        - ``parameters`` (optional): a place to define YAML anchors for values that are used several times. Its content
          is ignored.

        Files are read according to YAML 1.2: ``5e-5`` is a number, only ``true`` and ``false`` are booleans (``yes``,
        ``no``, ``on``, ``off`` and dates are strings), and defining a key twice is an error. Parameters inserted with
        ``<<`` can be overridden.

        Parameters
        ----------
        source : str, path-like or mapping
            Path to a YAML file or the already loaded content. A mapping is not modified and not shared with the
            created algorithms. Prefer passing the path: other YAML loaders can read numbers like ``5e-5`` as strings.

        Returns
        -------
        Self
            The feature set.

        Raises
        ------
        ValueError
            If the configuration is not valid. The message names the feature and the file.

        See Also
        --------
        to_config : Write the configuration of a feature set.

        Examples
        --------
        Content of ``features.yaml``:

        .. code-block:: yaml

            parameters:
              static: &static
                type: StaticPeriods
                data_format: mvnx_segment
                body_parts: [Head, [LeftHand, RightHand]]
            features:
              static_vel:
                <<: *static
                channel: vel
                threshold: 5e-5  # m^2/s^2
              static_gyr:
                <<: *static
                channel: gyr
                threshold: 5

        >>> feature_set = MotionFeatureSet.from_config("features.yaml")  # doctest: +SKIP
        >>> feature_set.extract(data, system="xsens", sampling_rate_hz=60).features_  # doctest: +SKIP

        """
        return cls(load_features(source))

    def to_config(self, path: str | os.PathLike | None = None) -> dict[str, Any]:
        """Describe the feature set as a configuration for :meth:`from_config`.

        All parameters are written explicitly, including defaults. Results are not part of the configuration.

        Parameters
        ----------
        path : str or path-like, optional
            YAML file to write (UTF-8). An existing file is replaced. By default, no file is written.

        Returns
        -------
        dict
            The configuration, consisting of plain Python types only: numpy values are converted, tuples become lists.

        Raises
        ------
        ValueError
            If ``features`` is empty or contains a duplicate or invalid name, an algorithm that is not supported in
            configurations (e.g. an own algorithm), or a parameter value without representation in YAML. In this case,
            no file is written.

        See Also
        --------
        from_config : Create a feature set from a configuration.

        Examples
        --------
        >>> config = feature_set.to_config("features.yaml")  # doctest: +SKIP
        >>> MotionFeatureSet.from_config("features.yaml").to_config() == config  # doctest: +SKIP
        True

        """
        return dump_features(self.features, path)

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
            the algorithms raises it (the message starts with the name of the feature then).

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
            try:
                algorithm = template.clone().extract(data, system=system, sampling_rate_hz=sampling_rate_hz)
            except TypeError as e:
                raise TypeError(f"Feature {name!r}: {e}") from e
            except ValueError as e:
                raise ValueError(f"Feature {name!r}: {e}") from e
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
