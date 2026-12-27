"""Synthetic motion data and configurations of the expert-feature regression tests.

The configurations are shared with ``data/make_expert_reference.py`` and therefore use the arguments of the feature
functions of commit ``174c9b2`` (``body_part``, ``overlap_percent``, ...), which no longer exist. The tests translate them
to the parameters of the algorithms.
"""

import numpy as np
import pandas as pd

SAMPLING_RATE = 60.0
N_SAMPLES = 600
SEGMENTS = ["Pelvis", "Head", "LeftHand", "RightHand"]
JOINTS = ["jL5S1", "jT1C7"]
NAMES = ["data_format", "body_part", "channel", "axis"]


def make_motion() -> pd.DataFrame:
    """Xsens-like data: 10 s of smooth random movement with common rest phases, one of them up to the last sample."""
    rng = np.random.default_rng(11)
    time = np.arange(N_SAMPLES) / SAMPLING_RATE
    active = np.ones(N_SAMPLES)
    active[60:200] = 0
    active[480:] = 0
    data = {}
    for i, part in enumerate(SEGMENTS):
        phase = rng.uniform(0, 2 * np.pi, size=3)
        for axis, name in enumerate("xyz"):
            wave = np.sin(2 * np.pi * (0.3 + 0.1 * i) * time + phase[axis])
            own_rest = np.where((time > 5) & (time < 5 + 0.4 * i), 0, 1)  # rest phases differ between body parts
            noise = rng.normal(scale=0.05, size=N_SAMPLES)
            data[("mvnx_segment", part, "vel", name)] = (wave + noise) * active * own_rest
            data[("mvnx_segment", part, "pos", name)] = 0.1 * i + 0.3 * wave
    for part in JOINTS:
        for name in "xyz":
            data[("mvnx_joint", part, "ang", name)] = 20 * np.sin(2 * np.pi * 0.2 * time + rng.uniform(0, 6))
    frame = pd.DataFrame(data, index=pd.Index(time, name="t"))
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=NAMES)
    return frame


def make_nan_motion() -> pd.DataFrame:
    """Like :func:`make_motion`, with missing samples in the hand data."""
    data = make_motion()
    data.loc[data.index[300:310], [c for c in data.columns if c[1] == "LeftHand"]] = np.nan
    return data


def make_datetime_motion() -> pd.DataFrame:
    """Like :func:`make_motion`, with a :class:`~pandas.DatetimeIndex`."""
    data = make_motion()
    data.index = (pd.Timestamp("2024-01-01") + pd.to_timedelta(data.index, unit="s")).rename("t")
    return data


def make_undefined_motion() -> pd.DataFrame:
    """Like :func:`make_motion`, but the head does not move at all and the left hand is missing completely."""
    data = make_motion()
    data[[c for c in data.columns if c[1:3] == ("Head", "vel")]] = 0.0
    data[[c for c in data.columns if c[1] == "LeftHand"]] = np.nan
    return data


DATA = {
    "regular": make_motion,
    "nan": make_nan_motion,
    "datetime": make_datetime_motion,
    "undefined": make_undefined_motion,
}

_HANDS = ["LeftHand", "RightHand"]
_VEL = {"data_format": "mvnx_segment", "channel": "vel"}
_POS = {"data_format": "mvnx_segment", "channel": "pos"}
_ANG = {"data_format": "mvnx_joint", "channel": "ang"}

# case -> (data, former feature function, its keyword arguments)
CASES = {
    "static_single": ("regular", "static_periods", {**_VEL, "body_part": "Head"}),
    "static_multi": (
        "regular",
        "static_periods",
        {**_VEL, "body_part": _HANDS, "window_sec": 0.5, "threshold": 5e-5},
    ),
    "static_overlap_percent": ("regular", "static_periods", {**_VEL, "body_part": _HANDS, "overlap_percent": 25}),
    "static_none": ("regular", "static_periods", {**_VEL, "body_part": "Head", "threshold": -1.0}),
    "static_suffix": ("regular", "static_periods", {**_VEL, "body_part": ["Head"], "suffix": True}),
    "static_axis_label": ("regular", "static_periods", {**_VEL, "body_part": "Head", "axis": "xyz"}),
    "static_nan": ("nan", "static_periods", {**_VEL, "body_part": _HANDS}),
    "static_datetime": ("datetime", "static_periods", {**_VEL, "body_part": _HANDS}),
    "below_single": ("regular", "below_threshold", {**_VEL, "body_part": "Head"}),
    "below_multi": ("regular", "below_threshold", {**_VEL, "body_part": _HANDS, "threshold": 0.3}),
    "below_none": ("regular", "below_threshold", {**_VEL, "body_part": "Head", "threshold": 0.0}),
    "below_suffix": ("regular", "below_threshold", {**_VEL, "body_part": "Head", "threshold": 0.2, "suffix": True}),
    "below_nan": ("nan", "below_threshold", {**_VEL, "body_part": _HANDS}),
    "below_zero_signal": ("undefined", "below_threshold", {**_VEL, "body_part": "Head"}),
    "below_all_nan": ("undefined", "below_threshold", {**_VEL, "body_part": _HANDS}),
    "below_datetime": ("datetime", "below_threshold", {**_VEL, "body_part": "Head"}),
    "euclid": ("regular", "euclidean_distance", {**_POS, "body_part": _HANDS, "distance_thres": 0.4}),
    "euclid_none": ("regular", "euclidean_distance", {**_POS, "body_part": _HANDS, "distance_thres": 0.0}),
    "euclid_suffix": (
        "regular",
        "euclidean_distance",
        {**_POS, "body_part": ["LeftHand", "Head"], "distance_thres": 0.4, "min_distance_cutoff": 3, "suffix": True},
    ),
    "euclid_nan": ("nan", "euclidean_distance", {**_POS, "body_part": _HANDS, "distance_thres": 0.4}),
    "euclid_all_nan": ("undefined", "euclidean_distance", {**_POS, "body_part": _HANDS, "distance_thres": 0.4}),
    "flexion": ("regular", "flexion", {**_ANG, "body_part": ["jL5S1"], "axis": "y"}),
    "range_of_motion": ("regular", "range_of_motion", {**_ANG, "body_part": ["jT1C7"]}),
    "absolute_single": ("regular", "absolute_movement", {"body_part": "Head"}),
    "absolute_multi": ("regular", "absolute_movement", {"body_part": _HANDS}),
    "absolute_datetime": ("datetime", "absolute_movement", {"body_part": ["Pelvis"]}),
}

EVENT_FEATURES = ("static_periods", "below_threshold", "euclidean_distance")


def function_kwargs(feature: str, params: dict) -> dict:
    """Arguments of the former feature function: the configured ones plus the sampling rate of the event features."""
    return {**params, "sampling_rate": SAMPLING_RATE} if feature in EVENT_FEATURES else dict(params)
