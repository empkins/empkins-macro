"""Single source of truth for the generic feature specifications.

Every generic feature is described once by a :class:`FeatureSpec` (calculator, output label, aggregates). The public
functions in :mod:`empkins_macro.feature_extraction.generic` and :class:`MotionFeatureExtractor` both execute a
feature through :func:`calculate_generic`, so there is exactly one execution and output path.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from empkins_macro.feature_extraction import base_functions
from empkins_macro.feature_extraction._utils import _apply_func_per_group, _sanitize_output

_INDEX_LEVELS: Sequence[str] = ["metric", "type", "body_part", "channel", "axis"]
_INDEX_LEVELS_OUT: Sequence[str] = ["body_part", "channel", "type", "metric", "axis"]
_FFT_AGGREGATES: tuple[str, ...] = ("centroid", "variance", "skew", "kurtosis")


class _NothingComputedError(ValueError):
    """A feature could not be computed for any of the selected groups and channels."""


@dataclass(frozen=True)
class FeatureSpec:
    """Specification of one generic feature.

    Attributes
    ----------
    calculator : callable
        Function from :mod:`empkins_macro.feature_extraction.base_functions` that computes the feature for the data of
        one body part and channel.
    label : str
        Value of the index levels ``type`` and ``metric`` of the output. If ``aggregates`` is set, it is a prefix and
        the output labels are ``<label>_<aggregate>``.
    aggregates : tuple of str
        If not empty, the calculator is evaluated once per aggregate (passed as ``param``).

    """

    calculator: Callable[..., pd.Series]
    label: str
    aggregates: tuple[str, ...] = ()


GENERIC_FEATURES: dict[str, FeatureSpec] = {
    "max_val": FeatureSpec(base_functions.max_val, "max_val"),
    "max_val_norm": FeatureSpec(base_functions.max_val_norm, "max_val"),
    "abs_max": FeatureSpec(base_functions.abs_max, "abs_max"),
    "abs_max_norm": FeatureSpec(base_functions.abs_max_norm, "abs_max"),
    "std": FeatureSpec(base_functions.std, "std"),
    "std_norm": FeatureSpec(base_functions.std_norm, "std"),
    "mean": FeatureSpec(base_functions.mean, "mean"),
    "mean_abs": FeatureSpec(base_functions.mean_abs, "abs_mean"),
    "mean_norm": FeatureSpec(base_functions.mean_norm, "mean"),
    "cov": FeatureSpec(base_functions.cov, "cov"),
    "cov_norm": FeatureSpec(base_functions.cov_norm, "cov"),
    "entropy": FeatureSpec(base_functions.entropy, "entropy"),
    "entropy_norm": FeatureSpec(base_functions.entropy_norm, "entropy"),
    "zero_crossings": FeatureSpec(base_functions.zero_crossings, "zero_crossing"),
    "mean_crossings_norm": FeatureSpec(base_functions.mean_crossings_norm, "mean_crossing"),
    "abs_energy": FeatureSpec(base_functions.abs_energy, "abs_energy"),
    "abs_energy_norm": FeatureSpec(base_functions.abs_energy_norm, "abs_energy"),
    "fft_aggregated": FeatureSpec(base_functions.fft_aggregated, "fft_aggregated", _FFT_AGGREGATES),
    "fft_aggregated_nan_safe": FeatureSpec(base_functions.fft_aggregated_nan_safe, "fft_aggregated", _FFT_AGGREGATES),
    "fft_aggregated_norm": FeatureSpec(base_functions.fft_aggregated_norm, "fft_aggregated", _FFT_AGGREGATES),
    "fft_aggregated_norm_nan_safe": FeatureSpec(
        base_functions.fft_aggregated_norm_nan_safe, "fft_aggregated", _FFT_AGGREGATES
    ),
}


def calculate_generic(
    name: str,
    data: pd.DataFrame,
    data_format: str,
    param_dict: dict[str, Any],
    *,
    selection_cache: dict[tuple, dict[tuple, tuple]] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Compute one generic feature from its specification.

    Parameters
    ----------
    name : str
        Key of :data:`GENERIC_FEATURES`.
    data : :class:`~pandas.DataFrame`
        Motion data with the column levels ``data_format``, ``body_part``, ``channel`` and ``axis``.
    data_format : str
        Data format to select.
    param_dict : dict
        Maps channels to body parts or body-part groups.
    selection_cache : dict, optional
        Cache for the validated column selection, see
        :func:`~empkins_macro.feature_extraction._utils._apply_func_per_group`.
    **kwargs
        Passed on to the group application, e.g. ``system``.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Feature frame with the index levels ``body_part``, ``channel``, ``type``, ``metric``, ``axis`` and the
        column ``data``.

    Raises
    ------
    ValueError
        If ``name`` is not a generic feature, the selection is invalid for ``data``, or the feature could not be
        computed for any of the selected groups and channels.

    """
    if name not in GENERIC_FEATURES:
        raise ValueError(f"Unknown generic feature: {name!r}. Available: {sorted(GENERIC_FEATURES)}")
    spec = GENERIC_FEATURES[name]
    results = []
    for aggregate in spec.aggregates or (None,):
        options = dict(kwargs)
        if aggregate is not None:
            options["param"] = aggregate
        values = _apply_func_per_group(
            data, data_format, spec.calculator, param_dict, selection_cache=selection_cache, **options
        )
        if not values:
            raise _NothingComputedError(
                f"The generic feature {name!r} could not be computed for any of the selected body parts and channels "
                "(e.g. no samples or only missing values). The reasons are printed on stderr."
            )
        label = spec.label if aggregate is None else f"{spec.label}_{aggregate}"
        results.append(_sanitize_output(values, label, _INDEX_LEVELS, _INDEX_LEVELS_OUT))
    return pd.concat(results) if len(results) > 1 else results[0]
