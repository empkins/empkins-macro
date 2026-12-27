"""Deterministic synthetic Xsens-like motion for the gait/TUG tests and the main reference generator."""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

MVNX_QUAT = ("q0", "q1", "q2", "q3")  # column names of the MVNX reader, scalar first (wxyz)
PARTS = ("LeftFoot", "RightFoot", "Pelvis", "T8", "Head", "LeftUpperLeg", "RightUpperLeg")
JOINTS = ("jLeftKnee", "jRightKnee", "jLeftElbow", "jRightElbow")


def synthetic_motion(
    walking: bool = True,
    count: int = 600,
    fs: float = 60,
    pause: tuple[float, float] | None = None,
    quat_axes: tuple[str, str, str, str] = MVNX_QUAT,
    vertical_velocity: float = 0.0,
    period: float = 1.0,
    turn: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Walk along x with alternating feet (``period`` s per stride); the feet stand still during ``pause`` (s).

    As in real gait, the toe of the front foot points up (initial contact) and the toe of the rear foot points down
    (terminal contact). During ``turn`` (s), all segments rotate by 90 degrees to the left (orientations only).
    Every foot lands at its peak in front of the other one and leaves the floor 10 % of the stride after its peak
    behind it, so swing and stance are 40 % and 60 % of the stride. The heel leaves the floor before the toe.
    Orientations with the default ``quat_axes`` are stored like in MVNX files (scalar first), otherwise by axis name.
    """
    t = np.arange(count) / fs
    envelope = np.ones(count)
    if pause is not None:
        envelope[(t >= pause[0]) & (t < pause[1])] = 0.0
    phase = np.sin(2 * np.pi * t / period) * envelope
    yaw = np.zeros(count) if turn is None else np.interp(t, turn, (0, 90))
    data = {}
    for part in PARTS:
        direction = -1 if part == "RightFoot" else 1
        moving_foot = part in ("LeftFoot", "RightFoot") and walking
        position = np.c_[0.3 * t + (direction * 0.5 * phase if moving_foot else t * 0), t * 0, t * 0]
        velocity = np.c_[np.full(count, 0.3 if walking else 0.0) * envelope, t * 0, t * 0 + vertical_velocity]
        pitch = (  # rotation around y, positive if the x axis points downwards
            -direction * 30 * phase if moving_foot else (np.linspace(-30, 30, count) if "UpperLeg" in part else t * 0)
        )
        if part in ("T8", "Head"):
            pitch = np.linspace(25, -5, count)  # leaning forward first, then slightly backward
        orientation = Rotation.from_euler("ZY", np.c_[yaw, pitch], degrees=True).as_quat()
        orientation = orientation[:, ["xyzw".index(axis) for axis in ("wxyz" if quat_axes == MVNX_QUAT else quat_axes)]]
        for channel, values, axes in (
            ("pos", position, "xyz"),
            ("vel", velocity, "xyz"),
            ("ori", orientation, quat_axes),
        ):
            for index, axis in enumerate(axes):
                data[("mvnx_segment", part, channel, axis)] = values[:, index]
    for part in JOINTS:
        for axis in "xyz":
            data[("mvnx_joint", part, "ang", axis)] = np.sin(t) * 10 + (1 if "Left" in part else 2)
    for side, offset in (("left", 0.0), ("right", 0.5)):
        landing = 0.25 + offset - 0.5 / (fs * period)  # at the nearest sample
        since_landing = np.round(t / period - landing, 9) % 1  # part of the stride
        for part, start, end in (("heel", 0.0, 0.4), ("toe", 0.1, 0.6)):
            on_floor = (since_landing >= start) & (since_landing < end)
            data[("foot_contact", "FootContacts", side, part)] = (on_floor | (envelope == 0) | (not walking)) * 1.0
    result = pd.DataFrame(data, index=pd.Index(t, name="t"))
    result.columns.names = ["data_format", "body_part", "channel", "axis"]
    return result


def tug_with_still_start() -> pd.DataFrame:
    """Standing for 2 s, then walking: the TUG interval does not start at the first sample."""
    return synthetic_motion(count=900, pause=(0, 2.0))


GAIT_CASES = {
    "single_bout": lambda: (synthetic_motion(), 60),
    "single_bout_100hz": lambda: (synthetic_motion(count=1000, fs=100), 100),
    "period_1p07": lambda: (synthetic_motion(count=900, period=1.07), 60),
    "two_bouts": lambda: (synthetic_motion(count=1200, pause=(7.0, 9.0)), 60),
    "turn": lambda: (synthetic_motion(count=1200, turn=(8.0, 11.0)), 60),
}
TUG_CASES = {
    "walk": lambda: (synthetic_motion(), 60),
    "still_start": lambda: (tug_with_still_start(), 60),
}
