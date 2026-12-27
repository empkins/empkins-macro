"""Features that describe how a value changes over consecutive windows."""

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
from empkins_macro.feature_extraction.temporal_change._temporal_change_features import TemporalChangeFeatures

__all__ = [
    "TemporalChangeFeatures",
    "average_decrease",
    "diff_head_tail",
    "linefit_1d",
    "linefit_1d_half",
    "max_min",
    "percent_decrease",
    "polyfit_2d",
    "polyfit_2d_half",
]
