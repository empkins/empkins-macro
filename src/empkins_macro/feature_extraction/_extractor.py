"""Dictionary-configured motion feature extraction."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from inspect import signature
from typing import Any, Literal, get_args

import pandas as pd
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM
from tpcp import Algorithm, make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._registry import GENERIC_FEATURES, calculate_generic

FEATURE_TYPE = Literal["generic", "expert"]


class MotionFeatureExtractor(Algorithm):
    """Extract motion features configured by a feature dictionary.

    The extractor only orchestrates: every entry of ``feature_dict`` is dispatched to the public feature function of
    the same name (:mod:`empkins_macro.feature_extraction.generic` or
    :mod:`empkins_macro.feature_extraction.body_posture_expert`) and the results are concatenated. No feature is
    computed differently than by calling the function directly.

    Parameters
    ----------
    feature_dict : dict
        Maps feature names to either one parameter dictionary or a non-empty sequence of parameter dictionaries.
        It is a single tpcp parameter, replace it as a whole with ``set_params(feature_dict=...)``. It is never
        modified. An empty dictionary is invalid.
    feature_type : {"generic", "expert"}
        Which feature set the names in ``feature_dict`` refer to.

    Attributes
    ----------
    features_ : :class:`~pandas.DataFrame`
        Features of all configured functions with the index levels ``feature_type``, ``body_part``, ``channel``,
        ``type``, ``metric``, ``axis`` and the value column ``data``. Only available after :meth:`extract`; it is
        removed at the start of every run, so it never holds results of a previous or failed run.

    Examples
    --------
    >>> config = {"mean": {"data_format": "mvnx_segment", "param_dict": {"pos": ["Pelvis"]}}}
    >>> MotionFeatureExtractor(feature_dict=config).extract(data, system="xsens").features_  # doctest: +SKIP

    """

    _action_methods = "extract"

    feature_dict: dict[str, Mapping[str, Any] | Sequence[Mapping[str, Any]]]
    feature_type: FEATURE_TYPE

    features_: pd.DataFrame

    def __init__(
        self,
        *,
        feature_dict: dict[str, Mapping[str, Any] | Sequence[Mapping[str, Any]]],
        feature_type: FEATURE_TYPE = "generic",
    ) -> None:
        self.feature_dict = feature_dict
        self.feature_type = feature_type

    @make_action_safe
    def extract(
        self, data: pd.DataFrame, *, system: MOTION_CAPTURE_SYSTEM, sampling_rate_hz: float | None = None
    ) -> Self:
        """Compute the configured features.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            Motion capture data. It is not modified. A :class:`~pandas.DatetimeIndex` is converted to seconds since
            the first sample (on an internal copy).
        system : str
            Motion capture system, one of ``typing.get_args(MOTION_CAPTURE_SYSTEM)``.
        sampling_rate_hz : float, optional
            Sampling rate of ``data`` in Hz. It is passed to every feature function that has a ``sampling_rate``
            parameter (for the expert features ``static_periods``, ``below_threshold`` and ``euclidean_distance``)
            unless the parameter dictionary of the feature contains it already. There is no default: if neither this
            argument nor the parameter dictionary provides it for such a feature, the function raises a
            ``TypeError``. If both are given and differ, a ``ValueError`` is raised. Features without a
            ``sampling_rate`` parameter (all generic features) ignore it.

        Returns
        -------
        Self
            The instance with the result in :attr:`features_`.

        Raises
        ------
        TypeError
            If ``data`` is not a DataFrame or an entry of ``feature_dict`` is not a mapping.
        ValueError
            If ``feature_dict`` is empty or not a mapping, ``feature_type`` or ``system`` is unknown, a feature name
            is unknown, or the sampling rates conflict.

        """
        if hasattr(self, "features_"):
            del self.features_
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if not isinstance(self.feature_dict, Mapping) or not self.feature_dict:
            raise ValueError("feature_dict must be a nonempty mapping")
        if self.feature_type not in get_args(FEATURE_TYPE):
            raise ValueError(f"feature_type must be one of {get_args(FEATURE_TYPE)}, got {self.feature_type!r}")
        if system not in get_args(MOTION_CAPTURE_SYSTEM):
            raise ValueError(f"Unknown motion capture system: {system!r}. Supported: {get_args(MOTION_CAPTURE_SYSTEM)}")

        registry = self._registry()
        # Validated column selections are shared by all generic features of this run (same data, same parameters).
        selection_cache: dict[tuple, dict[tuple, tuple]] = {}
        # Shallow copy: the values are shared (bit-identical results, no memory-layout change); only the index of the
        # copy is replaced, so the caller's data stay untouched.
        work = data.copy(deep=False)
        if isinstance(work.index, pd.DatetimeIndex):
            if len(work):
                work.index = pd.Index((work.index - work.index[0]).total_seconds(), name=work.index.name)
            else:
                work.index = pd.Index([], dtype=float, name=work.index.name)

        outputs = []
        for name, params in deepcopy(self.feature_dict).items():
            if name not in registry:
                raise ValueError(f"Unknown {self.feature_type} feature: {name!r}")
            entries = [params] if isinstance(params, Mapping) else params
            if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)) or not entries:
                raise ValueError(f"Feature {name!r} requires a parameter dictionary or nonempty list")
            for entry in entries:
                if not isinstance(entry, Mapping):
                    raise TypeError(f"Parameters for {name!r} must be mappings")
                outputs.append(self._compute(registry, name, work, system, entry, sampling_rate_hz, selection_cache))

        features = pd.concat({self.feature_type: pd.concat(outputs)}, names=["feature_type"]).sort_index()
        self.features_ = features
        return self

    def _compute(
        self,
        registry: Mapping[str, Any],
        name: str,
        data: pd.DataFrame,
        system: MOTION_CAPTURE_SYSTEM,
        params: Mapping[str, Any],
        sampling_rate_hz: float | None,
        selection_cache: dict[tuple, dict[tuple, tuple]],
    ) -> pd.DataFrame:
        """Compute one feature with one parameter dictionary through the generic registry or the expert functions."""
        if self.feature_type == "generic":
            return calculate_generic(name, data, system=system, selection_cache=selection_cache, **params)
        func = registry[name]
        return func(data=data, system=system, **self._with_sampling_rate(func, name, params, sampling_rate_hz))

    def _registry(self) -> Mapping[str, Any]:
        """Return the available features of the configured feature type by name.

        For generic features this is the central specification registry (the public functions are thin wrappers of
        it), for expert features the public functions of :mod:`empkins_macro.feature_extraction.body_posture_expert`.
        """
        if self.feature_type == "generic":
            return GENERIC_FEATURES
        from empkins_macro.feature_extraction import body_posture_expert as module

        return {name: getattr(module, name) for name in module.__all__}

    @staticmethod
    def _with_sampling_rate(
        func: Callable[..., pd.DataFrame], name: str, params: Mapping[str, Any], sampling_rate_hz: float | None
    ) -> dict[str, Any]:
        """Return a copy of ``params`` with ``sampling_rate`` injected if ``func`` accepts it."""
        params = dict(params)
        if sampling_rate_hz is not None and "sampling_rate" in signature(func).parameters:
            if params.get("sampling_rate", sampling_rate_hz) != sampling_rate_hz:
                raise ValueError(
                    f"Conflicting sampling rates for '{name}': sampling_rate_hz={sampling_rate_hz} was passed "
                    f"to extract(), but the parameter dict contains sampling_rate={params['sampling_rate']}."
                )
            params["sampling_rate"] = sampling_rate_hz
        return params
