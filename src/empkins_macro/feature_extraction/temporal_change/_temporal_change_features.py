"""The temporal-change features as one tpcp algorithm."""

from collections.abc import Callable, Sequence

import pandas as pd
from tpcp import make_action_safe
from typing_extensions import Self

from empkins_macro.feature_extraction._base_algorithm import _AlgorithmWithResults
from empkins_macro.feature_extraction._generic_features import _unique_names
from empkins_macro.feature_extraction.temporal_change._temporal_change import (
    average_decrease,
    diff_head_tail,
    linefit_1d,
    linefit_1d_half,
    max_min,
    percent_decrease,
    polyfit_2d,
    polyfit_2d_half,
)

__all__ = ["TemporalChangeFeatures"]

TEMPORAL_CHANGE_FEATURES: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "max_min": max_min,
    "diff_head_tail": diff_head_tail,
    "average_decrease": average_decrease,
    "percent_decrease": percent_decrease,
    "linefit_1d": linefit_1d,
    "linefit_1d_half": linefit_1d_half,
    "polyfit_2d": polyfit_2d,
    "polyfit_2d_half": polyfit_2d_half,
}


class TemporalChangeFeatures(_AlgorithmWithResults):
    """Features that describe how other features change over consecutive windows.

    The input are features that were computed for consecutive windows of a recording, e.g. with a
    :class:`~empkins_macro.feature_extraction.MotionFeatureSet`. Every combination of the other index levels (feature,
    body part, participant, condition, ...) is one series of windows and gives its own results.

    Parameters
    ----------
    features : list of str
        Names of the temporal-change features, e.g. ``["linefit_1d", "max_min"]``, see the table in the notes.
    window_level : str
        Name of the index level that numbers the windows. The windows are sorted by this level.

    Other Parameters
    ----------------
    data
        The features per window passed to :meth:`extract`.

    Attributes
    ----------
    features_ : :class:`~pandas.DataFrame`
        The column ``data``, sorted by the index levels of the input without ``window_level``. The additional last level
        ``temporal_change`` contains the labels in the order of ``features``. Results that cannot be computed are NaN.

    Notes
    -----
    The following features are available. The label is the value of the index level ``temporal_change``.

    ==================== ================================ ==========================================================
    Feature              Label                            Description
    ==================== ================================ ==========================================================
    ``max_min``          ``max_min``                      Maximum minus minimum
    ``diff_head_tail``   ``diff_head_tail``               Mean of the first 3 minus mean of the last 3 windows,
                                                          positive for a decrease
    ``average_decrease`` ``average_dec``                  Mean difference between consecutive windows, negative for a
                                                          decrease
    ``percent_decrease`` ``percent_dec``                  Range relative to the maximum, ``(max - min) / max``, as a
                                                          fraction and independent of the direction
    ``linefit_1d``       ``linefit_a0``, ``_a1``          Intercept and slope per window of a straight line
    ``linefit_1d_half``  ``linefit_a0_half``, ...         Same for the first half of the windows
    ``polyfit_2d``       ``polyfit_2d_a0``, ``_a1``,      Coefficients of a second-order polynomial, ``aN`` belongs
                         ``_a2``                          to ``x**N``
    ``polyfit_2d_half``  ``polyfit_2d_a0_half``, ...      Same for the first half of the windows
    ==================== ================================ ==========================================================

    - The fits use the position of the window (0, 1, 2, ...) as ``x``, not the value of ``window_level``. A window that
      is missing for all series does not leave a gap.
    - A window that is missing for only some of the series is treated like a NaN value. The fits are NaN if a value is
      missing or infinite, all other features ignore missing values. ``diff_head_tail`` always uses the first and last 3
      windows of the whole input. Hence, extract the features separately for conditions with different numbers of
      windows.
    - A fit needs at least as many windows as coefficients, otherwise it is not unique and numpy issues a
      ``RankWarning``. For the variants with ``_half``, these are 3 (line) and 5 windows (polynomial) in total.

    Examples
    --------
    >>> import pandas as pd
    >>> index = pd.MultiIndex.from_product([["mean"], range(4)], names=["metric", "window_count"])
    >>> windows = pd.DataFrame({"data": [4.0, 3.0, 2.0, 1.0]}, index=index)
    >>> algorithm = TemporalChangeFeatures(["max_min", "percent_decrease"])
    >>> algorithm.extract(windows).features_  # doctest: +NORMALIZE_WHITESPACE
                            data
    metric temporal_change
    mean   max_min          3.00
           percent_dec      0.75

    """

    _action_methods = ("extract",)

    features: Sequence[str]
    window_level: str

    data: pd.DataFrame

    features_: pd.DataFrame

    def __init__(self, features: Sequence[str], *, window_level: str = "window_count") -> None:
        self.features = features
        self.window_level = window_level

    @make_action_safe
    def extract(self, data: pd.DataFrame) -> Self:
        """Compute the temporal-change features.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            Features in long format with a single value column. One index level (``window_level``) numbers the windows,
            all other levels identify the series. The data are not modified.

        Returns
        -------
        Self
            The instance with ``features_``. Results of an earlier run are removed first; a failed run leaves none.

        Raises
        ------
        TypeError
            If ``data`` is not a DataFrame or ``features`` is not a list of names.
        ValueError
            If a feature is unknown or listed twice, or ``data`` do not have the expected format (one value column, the
            level ``window_level`` and at least one other level, one value per series and window).

        """
        self._clear_results()
        self.data = data
        features = _unique_names(self.features, "features", '["linefit_1d"]')
        unknown = [name for name in features if name not in TEMPORAL_CHANGE_FEATURES]
        if unknown:
            raise ValueError(
                f"Unknown temporal-change feature(s) {unknown}. Available: {sorted(TEMPORAL_CHANGE_FEATURES)}"
            )
        windows = _to_wide_format(data, self.window_level)
        results = pd.concat([TEMPORAL_CHANGE_FEATURES[name](windows) for name in features], axis=1)
        results.columns.name = "temporal_change"
        self.features_ = results.stack(future_stack=True).to_frame("data")  # future_stack: keep NaN
        return self


def _to_wide_format(data: pd.DataFrame, window_level: str) -> pd.DataFrame:
    """Return one row per series and one column per window, both sorted."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pandas DataFrame, got {type(data).__name__}.")
    if len(data.columns) != 1:
        raise ValueError(f"data must be in long format with a single value column, got {list(data.columns)}.")
    levels = list(data.index.names)
    if window_level not in levels:
        raise ValueError(f"data have no index level {window_level!r} with the windows, available are {levels}.")
    if len(levels) == 1:
        raise ValueError(f"data must have at least one index level in addition to {window_level!r}.")
    duplicates = data.index[data.index.duplicated()]
    if len(duplicates):
        raise ValueError(f"data must have one value per series and window, but {duplicates[0]} occurs more than once.")
    # unstack uses the internal order of the level, which is not sorted e.g. after pd.concat with unsorted keys
    return data.iloc[:, 0].unstack(window_level).sort_index(axis=1).sort_index()
