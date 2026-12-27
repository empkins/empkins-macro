"""Synthetic recordings for the example notebooks.

The data have the same structure as real recordings (Xsens MVNX files read with empkins-io, Zebris COP data), but they
are simulated and always the same. Do not use them to draw conclusions about real movements.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

__all__ = ["get_cop_example", "get_gait_example", "get_motion_example", "get_tug_example"]

_COLUMN_LEVELS = ["data_format", "body_part", "channel", "axis"]
_SWING = 0.38  # part of the stride without contact to the floor


def get_motion_example(duration_sec: float = 60, sampling_rate_hz: float = 60) -> pd.DataFrame:
    """Simulate a standing person who gestures, rests in between, and moves less and less.

    Parameters
    ----------
    duration_sec : float
        Duration of the recording in seconds.
    sampling_rate_hz : float
        Sampling rate in Hz.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Position (m) and velocity (m/s) of the head, chest, and hands. The index is the time in seconds.

    """
    rng = np.random.default_rng(1)
    time = np.arange(int(duration_sec * sampling_rate_hz)) / sampling_rate_hz
    fatigue = 0.35 + 0.65 * np.exp(-time / 120)
    # hands are folded for 5 s of every 30 s
    folded = _smooth_box(time % 30, 19, 24)
    rest = {"Head": [(8, 13)], "T8": [(8, 14)], "LeftHand": [(7, 13), (19, 24)], "RightHand": [(9, 15), (19, 24)]}
    base = {
        "Head": (0.05, 0, 1.65),
        "T8": (0, 0, 1.35),
        "LeftHand": (0.3, 0.25 - 0.2 * folded, 1.1),
        "RightHand": (0.3, -0.25 + 0.2 * folded, 1.1),
    }
    amplitude = {"Head": 0.02, "T8": 0.012, "LeftHand": 0.08, "RightHand": 0.11}

    data = {}
    for part, phases in rest.items():
        active = 1 - np.max([_smooth_box(time % 30, start, end) for start, end in phases], axis=0)
        for axis, offset in zip("xyz", base[part], strict=True):
            noise = gaussian_filter1d(rng.normal(size=len(time)), 0.2 * sampling_rate_hz, mode="wrap")
            position = offset + amplitude[part] * fatigue * active * noise / noise.std()
            data[("mvnx_segment", part, "pos", axis)] = position
            velocity = np.gradient(position, time) + rng.normal(scale=0.002, size=len(time))
            data[("mvnx_segment", part, "vel", axis)] = velocity
    return _to_frame(data, time)


def get_gait_example(duration_sec: float = 20, sampling_rate_hz: float = 60) -> pd.DataFrame:
    """Simulate a person who walks straight ahead and bends the right knee less than the left one.

    Parameters
    ----------
    duration_sec : float
        Duration of the recording in seconds.
    sampling_rate_hz : float
        Sampling rate in Hz.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Segment data (position, velocity, orientation), joint angles, and foot contacts. The index is the time in
        seconds.

    """
    rng = np.random.default_rng(2)
    time = np.arange(int(duration_sec * sampling_rate_hz)) / sampling_rate_hz
    speed = 1.2 + 0.08 * np.sin(2 * np.pi * time / 9) + gaussian_filter1d(rng.normal(size=len(time)), 40)
    distance = np.cumsum(speed * _smooth_box(time, 1, duration_sec - 1)) / sampling_rate_hz
    path = np.column_stack([distance, np.zeros_like(distance), np.zeros_like(distance)])
    steps = np.arange(1, duration_sec - 1.5, 0.55)
    data = _walking_segments(time, path, steps, height=np.ones_like(time), stride_time_sec=1.1)

    for side, landings, knee in (("Left", steps[::2], 62), ("Right", steps[1::2], 54)):
        phase = np.interp(time, landings, np.arange(len(landings))) % 1
        knee_curve = PchipInterpolator([0, 0.15, 0.4, 0.73, 1], [5, 18, 5, knee, 5])(phase)
        elbow_curve = 25 + 10 * np.cos(2 * np.pi * (phase - 0.5))
        for joint, curve in ((f"j{side}Knee", knee_curve), (f"j{side}Elbow", elbow_curve)):
            angle = curve * (1 + gaussian_filter1d(rng.normal(size=len(time)), 40) * 0.5)
            for axis, values in zip("xyz", (0 * time, 0 * time, angle), strict=True):
                data[("mvnx_joint", joint, "ang", axis)] = values
    return _to_frame(data, time)


def get_tug_example(sampling_rate_hz: float = 60) -> pd.DataFrame:
    """Simulate a Timed-Up-and-Go test: stand up, walk 3 m, turn, walk back, turn, and sit down.

    Parameters
    ----------
    sampling_rate_hz : float
        Sampling rate in Hz.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Segment data (position, velocity, orientation) and foot contacts. The index is the time in seconds. The movement
        starts after 2 s and ends after 14 s.

    """
    time = np.arange(int(16 * sampling_rate_hz)) / sampling_rate_hz
    standing = _smooth_box(time, 2.75, 13.25, width=1.5)
    walking = _smooth_box(time, 3.4, 12.6, width=0.8)
    distance = np.cumsum(walking) / np.sum(walking) * (6 + np.pi / 2)
    path = _there_and_back(distance)
    steps = np.arange(3.5, 12.8, 0.55)
    data = _walking_segments(time, path, steps, height=0.6 + 0.4 * standing, stride_time_sec=1.1)

    # the thigh is horizontal while sitting (x axis upwards) and swings while walking
    for number, side in enumerate(("Left", "Right")):
        swing = 18 * walking * np.sin(2 * np.pi * (time - steps[0]) / 1.1 + number * np.pi)
        _add_orientation(data, f"{side}UpperLeg", path[:, 2], 90 * (1 - standing) + swing)
    _add_orientation(data, "T8", path[:, 2], -35 * _bump(time, 2.7, 0.4) - 25 * _bump(time, 13.2, 0.4) - 5 * walking)
    _add_orientation(data, "Head", path[:, 2], -20 * _bump(time, 2.7, 0.4) - 8 * walking)
    return _to_frame(data, time)


def get_cop_example(duration_sec: float = 120, sampling_rate_hz: float = 100) -> pd.DataFrame:
    """Simulate the center of pressure (COP) of a person who stands quietly.

    The sway consists of a counterclockwise rotation (0.2 Hz, radius 4 mm), a clockwise rotation (0.4 Hz, radius 2 mm),
    a slow shift backwards, and measurement noise.

    Parameters
    ----------
    duration_sec : float
        Duration of the recording in seconds.
    sampling_rate_hz : float
        Sampling rate in Hz.

    Returns
    -------
    :class:`~pandas.DataFrame`
        The mediolateral (``x``, positive to the right) and anteroposterior (``y``, positive to the front) COP in mm.
        The index is the time in seconds.

    """
    rng = np.random.default_rng(3)
    time = np.arange(int(duration_sec * sampling_rate_hz)) / sampling_rate_hz
    counterclockwise = 4 * np.exp(2j * np.pi * 0.2 * time)
    clockwise = 2 * np.exp(-2j * np.pi * 0.4 * time)
    sway = counterclockwise + clockwise - 6j * time / duration_sec
    for sigma_sec, scale in ((0.3, 1.0), (0, 0.3)):
        noise = rng.normal(size=(2, len(time)))
        if sigma_sec:
            noise = gaussian_filter1d(noise, sigma_sec * sampling_rate_hz)
        sway = sway + scale * (noise[0] / noise[0].std() + 1j * noise[1] / noise[1].std())
    return pd.DataFrame({"x": sway.real, "y": sway.imag}, index=pd.Index(time, name="t"))


def _to_frame(data: dict, time: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(data, index=pd.Index(time, name="t"))
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=_COLUMN_LEVELS)
    return frame


def _smooth_box(time: np.ndarray, start: float, end: float, width: float = 1) -> np.ndarray:
    """Return a signal that rises from 0 to 1 around ``start`` and falls around ``end`` within ``width`` seconds."""
    rise, fall = (np.clip((time - edge) / width + 0.5, 0, 1) for edge in (start, end))
    return _smooth_step(rise) - _smooth_step(fall)


def _smooth_step(x: np.ndarray) -> np.ndarray:
    """Minimum-jerk transition from 0 to 1."""
    return x**3 * (10 - 15 * x + 6 * x**2)


def _bump(time: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-(((time - center) / width) ** 2))


def _there_and_back(distance: np.ndarray, length: float = 3, radius: float = 0.25) -> np.ndarray:
    """Return x, y, and heading (rad) on a way of 3 m, a half circle, the way back, and another half circle."""
    half_circle = np.pi * radius
    corners = np.cumsum([length, half_circle, length, half_circle])
    x, y, heading = (np.zeros_like(distance) for _ in range(3))
    first = distance <= corners[0]
    x[first] = distance[first]
    turn = (distance > corners[0]) & (distance <= corners[1])
    angle = (distance[turn] - corners[0]) / radius
    x[turn], y[turn], heading[turn] = length + radius * np.sin(angle), radius * (1 - np.cos(angle)), angle
    back = (distance > corners[1]) & (distance <= corners[2])
    x[back], y[back], heading[back] = length - (distance[back] - corners[1]), 2 * radius, np.pi
    last = distance > corners[2]
    angle = (distance[last] - corners[2]) / radius
    x[last], y[last], heading[last] = -radius * np.sin(angle), radius * (1 + np.cos(angle)), np.pi + angle
    return np.column_stack([x, y, heading])


def _add_orientation(data: dict, part: str, heading: np.ndarray, pitch_deg: np.ndarray) -> None:
    """Add the orientation as in MVNX files (scalar first); a positive pitch lifts the front (x axis) of the segment."""
    angles = np.column_stack([np.rad2deg(heading), -pitch_deg])
    quaternion = Rotation.from_euler("ZY", angles, degrees=True).as_quat()
    for number, column in enumerate((3, 0, 1, 2)):
        data[("mvnx_segment", part, "ori", f"q{number}")] = quaternion[:, column]


def _add_position(data: dict, part: str, time: np.ndarray, position: np.ndarray) -> None:
    for channel, values in (("pos", position), ("vel", np.gradient(position, time, axis=0))):
        for axis, name in enumerate("xyz"):
            data[("mvnx_segment", part, channel, name)] = values[:, axis]


def _walking_segments(
    time: np.ndarray, path: np.ndarray, steps: np.ndarray, height: np.ndarray, stride_time_sec: float
) -> dict:
    """Return pelvis, chest, head, and feet for a body on ``path`` (x, y, heading) with alternating foot contacts."""
    data = {}
    for part, level in (("Pelvis", 0.95), ("T8", 1.35), ("Head", 1.65)):
        _add_position(data, part, time, np.column_stack([path[:, :2], level * height]))
        _add_orientation(data, part, path[:, 2], np.zeros_like(time))
    for part, landings, lateral in (("LeftFoot", steps[::2], 0.1), ("RightFoot", steps[1::2], -0.1)):
        position, heading, pitch = _foot(time, path, landings, lateral, stride_time_sec)
        _add_position(data, part, time, position)
        _add_orientation(data, part, heading, pitch)
        _add_foot_contact(data, part, time, landings, stride_time_sec)
    return data


def _add_foot_contact(data: dict, part: str, time: np.ndarray, landings: np.ndarray, stride_time_sec: float) -> None:
    """Add the contacts as in MVNX files: the foot lands on the heel, and the toe leaves the floor last."""
    heel, toe = np.ones_like(time), np.ones_like(time)
    for landing in landings:
        phase = np.round((time - landing) / stride_time_sec, 9)
        heel[(phase >= -0.55) & (phase < 0)] = 0
        toe[(phase >= -_SWING) & (phase < 0.12)] = 0
    for name, contact in (("heel", heel), ("toe", toe)):
        data[("foot_contact", "FootContacts", part.removesuffix("Foot").lower(), name)] = contact


def _foot(
    time: np.ndarray, path: np.ndarray, landings: np.ndarray, lateral: float, stride_time_sec: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return position, heading, and pitch of a foot that stands still between the swing phases before ``landings``."""
    swing_sec = _SWING * stride_time_sec
    ahead = np.interp(landings + 0.25 * stride_time_sec, time, np.arange(len(time))).astype(int)
    targets = np.vstack([path[0], path[ahead]])
    offset = lateral * np.column_stack([-np.sin(targets[:, 2]), np.cos(targets[:, 2])])
    places = np.column_stack([targets[:, :2] + offset, targets[:, 2]])

    pose, lift, pitch = np.tile(places[0], (len(time), 1)), np.zeros_like(time), np.zeros_like(time)
    for number, landing in enumerate(landings):
        progress = np.clip((time - landing + swing_sec) / swing_sec, 0, 1)
        pose += (places[number + 1] - places[number]) * _smooth_step(progress)[:, None]
        lift += 0.1 * np.sin(np.pi * progress) ** 2
        # the heel lifts before the swing, and the foot lands on the heel
        moving = places[number + 1, :2] - places[number, :2]
        size = min(np.linalg.norm(moving) / 0.6, 1)
        shape = PchipInterpolator([-0.75, -0.55, -0.38, -0.25, -0.1, 0, 0.12, 0.2], [0, -12, -45, -25, 12, 18, 0, 0])
        inside = (time > landing - 0.75 * stride_time_sec) & (time < landing + 0.2 * stride_time_sec)
        pitch[inside] += size * shape((time[inside] - landing) / stride_time_sec)
    # the ankle moves slightly forward while the foot rolls, so the foot is slowest in the middle of the stance
    roll = np.interp(pitch, [-45, 0, 18], [0.04, 0, -0.02])
    position = np.column_stack(
        [pose[:, 0] + roll * np.cos(pose[:, 2]), pose[:, 1] + roll * np.sin(pose[:, 2]), 0.08 + lift]
    )
    return position, pose[:, 2], pitch
