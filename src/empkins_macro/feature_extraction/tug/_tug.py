"""Timed-up-and-go (TUG) features of Xsens (MVNX) data as a tpcp algorithm."""

import numbers

import numpy as np
import pandas as pd

try:
    from gaitmap.utils.rotations import find_unsigned_3d_angle
except ImportError as e:
    raise ImportError("gaitmap is not installed. Please install gaitmap manually!") from e
from scipy.ndimage import find_objects, label
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation
from tpcp import make_action_safe
from typing_extensions import Self
from empkins_macro.feature_extraction._base_algorithm import _AlgorithmWithResults
from empkins_macro.feature_extraction._orientation import QuaternionOrder, as_xyzw
from empkins_macro.feature_extraction._time_index import warn_if_rate_mismatch


class TUG(_AlgorithmWithResults):
    r"""Detect the Timed-Up-and-Go movement and compute its features.

    The constructor only stores parameters; :meth:`extract` does the work, returns ``self`` and stores the results in
    attributes with a trailing underscore. Results of earlier runs are removed at the start of every run and after a
    failed run.

    Parameters
    ----------
    movement_threshold : float
        Threshold (m/s) of the smoothed T8 velocity norm; the longest interval above it is the TUG.
    smoothing_window_samples : int
        Length (samples) of the rolling mean that smooths the T8 velocity norm. Must be a positive ``int``.
    stride_threshold_m : float
        Minimum distance between both feet (meters) for a step peak.
    quaternion_order : {"xyzw", "wxyz"}
        Order of orientation columns that are not named ``x``, ``y``, ``z``, ``w`` (e.g. ``q0`` ... ``q3`` of the
        MVNX reader). Which order is correct for these columns is not verified yet, see
        `issue #5 <https://github.com/empkins/empkins-macro/issues/5>`_.

    Attributes
    ----------
    data_ : pd.DataFrame
        Input cut to the TUG interval (a ``DatetimeIndex`` is converted to seconds since the first sample).
    sampling_rate_hz_ : float
        Sampling rate passed to :meth:`extract`.
    start_, end_ : float
        Start and end time (seconds) of the TUG.
    features_ : pd.DataFrame
        Column ``data`` indexed by ``features``: ``tug_time``, ``time_to_stand_up``, ``first_step_length``,
        ``Head_min_angle``, ``Head_mean_angle``, ``T8_min_angle``, ``T8_mean_angle``, ``num_strides``. See the notes.

    Notes
    -----
    ================================== ==== ======================================================================
    Feature                            Unit Description
    ================================== ==== ======================================================================
    ``tug_time``                       s    Duration of the TUG interval, ``end_ - start_``
    ``time_to_stand_up``               s    Time from ``start_`` until the angle (see below) of the first upper
                                            leg changes its sign, i.e. until the thigh is upright
    ``first_step_length``              m    Displacement of the feet from ``start_`` to the second peak of the
                                            distance between both feet (the larger value of both feet)
    ``Head_min/mean_angle``            deg  Minimum and mean angle of the head
    ``T8_min/mean_angle``              deg  Minimum and mean angle of the chest (T8)
    ``num_strides``                    \-   Number of peaks of the distance between both feet. Every step gives one
                                            peak, so despite the name these are steps, not strides
    ================================== ==== ======================================================================

    The angles are measured between the ``x`` axis of the segment and the horizontal plane and are positive if the axis
    points downwards. The units require positions in meters, as in Xsens data.
    """

    movement_threshold: float
    smoothing_window_samples: int
    stride_threshold_m: float
    quaternion_order: QuaternionOrder

    data_: pd.DataFrame
    sampling_rate_hz_: float
    start_: float
    end_: float
    features_: pd.DataFrame

    _action_methods = ("extract",)

    def __init__(
        self,
        *,
        movement_threshold: float = 0.05,
        smoothing_window_samples: int = 20,
        stride_threshold_m: float = 0.4,
        quaternion_order: QuaternionOrder = "xyzw",
    ) -> None:
        self.movement_threshold = movement_threshold
        self.smoothing_window_samples = smoothing_window_samples
        self.stride_threshold_m = stride_threshold_m
        self.quaternion_order = quaternion_order

    @make_action_safe
    def extract(self, data: pd.DataFrame, *, sampling_rate_hz: float) -> Self:
        """Detect the TUG interval and calculate its features.

        Parameters
        ----------
        data : pd.DataFrame
            Xsens data with ``mvnx_segment`` columns for ``T8``, ``Head``, ``LeftUpperLeg``, ``RightUpperLeg``,
            ``LeftFoot`` and ``RightFoot`` (channels ``pos``, ``vel``, ``ori``). The index must be strictly
            increasing time in seconds (or a ``DatetimeIndex``); a ``UserWarning`` is issued if its sample
            spacing (median and mean) deviates by more than 1 % from ``1 / sampling_rate_hz``. The data are not
            modified.
        sampling_rate_hz : float
            Sampling rate of ``data`` in Hz.

        Returns
        -------
        Self
            The instance with ``data_``, ``sampling_rate_hz_``, ``start_``, ``end_`` and ``features_``.

        Raises
        ------
        TypeError
            If ``data`` is not a data frame.
        ValueError
            If the sampling rate, parameters or time index are invalid, no movement interval is found, or a feature
            cannot be computed (no standing transition, fewer than two step peaks). No result remains in that case.
        """
        self._clear_results()
        try:
            self._validate_and_store(data, sampling_rate_hz)
            self._extract_tug_times(self.movement_threshold, self.smoothing_window_samples)
            self._extract_tug_features()
        except Exception:
            self._clear_results()
            raise
        return self

    def _validate_and_store(self, data: pd.DataFrame, sampling_rate_hz: float) -> None:
        if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be finite and positive")
        if (
            not isinstance(self.smoothing_window_samples, numbers.Integral)
            or isinstance(self.smoothing_window_samples, bool)
            or self.smoothing_window_samples < 1
            or self.movement_threshold < 0
            or self.stride_threshold_m < 0
        ):
            raise ValueError("Invalid TUG thresholds or smoothing window")
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        work = data.copy(deep=True)
        if isinstance(work.index, pd.DatetimeIndex) and len(work):
            work.index = pd.Index((work.index - work.index[0]).total_seconds(), name="t")
        if work.empty or not work.index.is_unique or not work.index.is_monotonic_increasing:
            raise ValueError("TUG input requires a strictly increasing time index")
        if not np.isfinite(work.index.to_numpy(dtype=float)).all():
            raise ValueError("TUG time index must be finite seconds")
        warn_if_rate_mismatch(work, sampling_rate_hz)
        self.sampling_rate_hz_ = sampling_rate_hz
        self.data_ = work

    def _extract_tug_times(self, thres: float, window_size: int) -> None:
        # get velocity norm of chest
        t8_norm = (
            self.data_["mvnx_segment"]["T8"]["vel"]
            .apply(np.linalg.norm, axis=1)
            .rolling(window_size)  # smooth a little
            .mean()
        )

        # get possible tug regions
        regions = find_objects(label(t8_norm > thres)[0])

        # longest region is the TUG
        regs = [t8_norm.iloc[r[0]] for r in regions]
        lengths = [len(r) for r in regs]

        if not lengths:
            raise ValueError("No TUG movement interval detected")
        tug = regs[np.argmax(lengths)]

        self.start_ = tug.index[0]
        self.end_ = tug.index[-1]

        # cut data to valid region
        self.data_ = self.data_[self.start_ : self.end_]

    def _extract_tug_features(self) -> None:
        """Calculate ``features_`` of the TUG interval found by :meth:`_extract_tug_times`."""
        features = [
            self._calc_tug_time(),
            self._calc_time_to_stand_up(),
            self._calc_first_step_length(),
            self._calc_min_angle(body_part="Head"),
            self._calc_mean_angle(body_part="Head"),
            self._calc_min_angle(body_part="T8"),
            self._calc_mean_angle(body_part="T8"),
            self._calc_number_of_strides(),
        ]
        result = pd.DataFrame(pd.concat(features), columns=["data"])
        result.index.name = "features"
        self.features_ = result

    def _calc_tug_time(self) -> pd.Series:
        return pd.Series(self.end_ - self.start_, ["tug_time"])

    def _calc_time_to_stand_up(self) -> pd.Series:
        left_fa = _get_floor_angle(self.data_["mvnx_segment"]["LeftUpperLeg"]["ori"], self.quaternion_order)
        right_fa = _get_floor_angle(self.data_["mvnx_segment"]["RightUpperLeg"]["ori"], self.quaternion_order)

        if not len(zero_crossings(left_fa)) or not len(zero_crossings(right_fa)):
            raise ValueError("Standing transition requires a floor-angle crossing for both legs")
        # first time that leg to floor angle is 0
        left_stand_up_time = left_fa.index[zero_crossings(left_fa)][0] - self.start_
        right_stand_up_time = right_fa.index[zero_crossings(right_fa)][0] - self.start_

        return pd.Series(min(left_stand_up_time, right_stand_up_time), ["time_to_stand_up"])

    def _calc_first_step_length(self) -> pd.Series:
        left_pos = self.data_["mvnx_segment"]["LeftFoot"]["pos"]
        right_pos = self.data_["mvnx_segment"]["RightFoot"]["pos"]

        peak_times = get_strides(self.data_, self.stride_threshold_m)

        if len(peak_times) < 2:
            raise ValueError("At least two step peaks are required for first-step length")
        first_step_end = peak_times.index[1]
        # index 1 is the end of the first step

        left_len = left_pos.loc[first_step_end] - left_pos.loc[self.start_]
        left_len = np.linalg.norm(left_len)

        right_len = right_pos.loc[first_step_end] - right_pos.loc[self.start_]
        right_len = np.linalg.norm(right_len)

        # max between left and right
        return pd.Series(max(left_len, right_len), ["first_step_length"])

    def _calc_mean_angle(self, body_part: str) -> pd.Series:
        angle = _get_floor_angle(
            data=self.data_["mvnx_segment"][body_part]["ori"], quaternion_order=self.quaternion_order
        )

        return pd.Series(angle.mean(), [f"{body_part}_mean_angle"])

    def _calc_min_angle(self, body_part: str) -> pd.Series:
        angle = _get_floor_angle(
            data=self.data_["mvnx_segment"][body_part]["ori"], quaternion_order=self.quaternion_order
        )

        return pd.Series(angle.min(), [f"{body_part}_min_angle"])

    def _calc_number_of_strides(self) -> pd.Series:
        return pd.Series(len(get_strides(self.data_, self.stride_threshold_m)), ["num_strides"])


def _get_floor_angle(data: pd.DataFrame, quaternion_order: QuaternionOrder = "xyzw") -> pd.Series:
    forward = pd.DataFrame(
        Rotation.from_quat(as_xyzw(data, quaternion_order)).apply([1, 0, 0]),
        columns=list("xyz"),
        index=data.index,
    )
    floor_angle = np.rad2deg(find_unsigned_3d_angle(forward.to_numpy(), np.array([0, 0, 1]))) - 90
    return pd.Series(floor_angle, index=forward.index)


def zero_crossings(df: pd.Series) -> np.ndarray:
    """Return the positions of the last samples before a sign change."""
    return np.where(np.diff(np.signbit(df)))[0]


def get_strides(data: pd.DataFrame, thres: float) -> pd.Series:
    """Return the peaks of the distance between both feet above ``thres`` (meters), one per step, by time."""
    left_pos = data["mvnx_segment"]["LeftFoot"]["pos"]
    right_pos = data["mvnx_segment"]["RightFoot"]["pos"]

    diff = left_pos - right_pos
    eucl = diff.apply(np.linalg.norm, axis=1)

    peaks, _ = find_peaks(eucl, height=thres, prominence=0.1)

    peak_times = eucl.iloc[peaks]

    return peak_times
