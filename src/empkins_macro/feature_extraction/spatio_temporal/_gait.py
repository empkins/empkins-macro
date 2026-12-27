"""Stride detection and spatio-temporal gait features of Xsens (MVNX) data as a tpcp algorithm."""

import numpy as np
import pandas as pd

try:
    from gaitmap.parameters import SpatialParameterCalculation, TemporalParameterCalculation
    from gaitmap.utils.rotations import find_angle_between_orientations
except ImportError as e:
    raise ImportError("gaitmap is not installed. Please install gaitmap manually!") from e

from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation
from tpcp import make_action_safe
from typing_extensions import Self
from empkins_macro.feature_extraction._base_algorithm import _AlgorithmWithResults
from empkins_macro.feature_extraction._orientation import QuaternionOrder, as_xyzw, x_axis_elevation_deg
from empkins_macro.feature_extraction._time_index import warn_if_index_gaps, warn_if_rate_mismatch


class StrideDetection(_AlgorithmWithResults):
    """Detect strides and compute spatio-temporal gait parameters.

    The computation runs in explicit actions (the constructor only stores parameters):

    - :meth:`detect` only finds the strides and walking bouts of both feet,
    - :meth:`extract` also computes the gait parameters of the detected strides.

    Both actions return ``self``; results are stored in attributes with a trailing underscore and are removed at the
    start of every action (also after a failed run).

    Parameters
    ----------
    turning_threshold_deg : float
        Strides whose absolute hip turning angle is not below this threshold (degrees) are dropped.
    max_stride_time_sec : float
        Strides that last this long (seconds) or longer are dropped. Must be positive.
    event_distance_m : float
        Minimum distance between both feet (meters) of a stride event (peak height).
    event_prominence_m : float
        Minimum prominence (meters) of the foot-distance peaks.
    quaternion_order : {"xyzw", "wxyz"}
        Order of orientation columns that are not named ``x``, ``y``, ``z``, ``w`` (e.g. ``q0`` ... ``q3`` of the
        MVNX reader). MVNX files store the scalar first (``"wxyz"``).

    Attributes
    ----------
    data_ : pd.DataFrame
        Copy of the input (a ``DatetimeIndex`` converted to seconds since the first sample).
    sampling_rate_hz_ : float
        Sampling rate passed to :meth:`detect`.
    stride_events_ : dict of pd.DataFrame
        Cleaned stride events of the ``"left"`` and ``"right"`` foot (index: stride id, columns ``start``, ``end``,
        ``tc``, ``ic``, ``min_vel``, ``pre_ic``, ``hip_turn``; times in seconds). Empty if no stride was found.
        ``tc`` is the first sample without foot contact, ``ic`` and ``pre_ic`` are the first samples with contact.
    walking_bouts_ : dict of pd.DataFrame
        Start and end (seconds) of the walking bouts of each foot. Empty if no stride was found.
    features_ : pd.DataFrame
        Gait parameters per stride (index ``side``, ``s_id``; columns ``data_format``, ``body_part``, ``channel``,
        ``axis``). Empty (with the same index/column names) if a foot has no stride. See the notes for the parameters.

    Notes
    -----
    Steps are found at the peaks of the distance between both feet. A stride starts and ends at the minimum foot velocity
    during stance. The initial and terminal contacts (IC, TC) are taken from the foot contacts that Xsens stores in the
    MVNX file (heel or toe on the floor). Contacts that are lost for a few samples during stance are ignored; strides
    whose contact does not change before and after the middle of the swing are dropped. The column level ``channel`` of ``features_``
    contains the following parameters. Those marked with * are calculated by gaitmap
    (:class:`~gaitmap.parameters.TemporalParameterCalculation`,
    :class:`~gaitmap.parameters.SpatialParameterCalculation`).

    ============================ =========== =====================================================================
    Parameter                    Unit        Description
    ============================ =========== =====================================================================
    ``TemporalFeatures``
    ``stride_time`` *            s           Time between two consecutive ICs of the same foot
    ``swing_time`` *             s           Time from TC to the next IC
    ``stance_time`` *            s           ``stride_time - swing_time``
    ``SpatialFeatures``
    ``stride_length`` *          m           Distance in the floor plane between start and end of the stride
    ``gait_velocity`` *          m/s         ``stride_length / stride_time``
    ``cadence``                  strides/min ``60 * gait_velocity / stride_length`` (strides, not steps)
    ``arc_length`` *             m           Length of the path of the foot
    ``ic_angle``, ``tc_angle`` * deg         Angle between foot and floor at IC and TC, positive if the toe is up
    ``turning_angle`` *          deg         Rotation of the foot around the vertical axis, positive to the left
    ``max_orientation_change`` * deg         Maximum change of the foot angle in the sagittal plane
    ``max_sensor_lift`` *        m           Maximum height of the foot segment relative to the start of the stride
    ``max_lateral_excursion`` *  m           Maximum lateral distance to the line from start to end of the stride
    ``max/min_knee_flexion``     deg         Maximum and minimum ``z`` angle of the knee of the same side
    ``max/min_arm_flexion``      deg         Maximum and minimum ``z`` angle of the elbow of the same side
    ============================ =========== =====================================================================

    The units require positions in meters and joint angles in degrees, as in Xsens data.
    """

    turning_threshold_deg: float
    max_stride_time_sec: float
    event_distance_m: float
    event_prominence_m: float
    quaternion_order: QuaternionOrder

    data_: pd.DataFrame
    sampling_rate_hz_: float
    stride_events_: dict[str, pd.DataFrame]
    walking_bouts_: dict[str, pd.DataFrame]
    features_: pd.DataFrame

    _action_methods = ("detect", "extract")

    def __init__(
        self,
        *,
        turning_threshold_deg: float = 5.0,
        max_stride_time_sec: float = 2.0,
        event_distance_m: float = 0.4,
        event_prominence_m: float = 0.2,
        quaternion_order: QuaternionOrder = "wxyz",
    ) -> None:
        self.turning_threshold_deg = turning_threshold_deg
        self.max_stride_time_sec = max_stride_time_sec
        self.event_distance_m = event_distance_m
        self.event_prominence_m = event_prominence_m
        self.quaternion_order = quaternion_order

    @make_action_safe
    def detect(self, data: pd.DataFrame, *, sampling_rate_hz: float) -> Self:
        """Detect the strides and walking bouts of both feet.

        Parameters
        ----------
        data : pd.DataFrame
            Xsens data with the columns ``mvnx_segment`` (segments ``LeftFoot``, ``RightFoot``, ``Pelvis``;
            channels ``pos``, ``vel``, ``ori``), ``mvnx_joint`` (knee and elbow angles) and ``foot_contact`` (contacts
            of ``heel`` and ``toe`` of both feet, as in the MVNX reader). The index must be strictly increasing time in
            seconds (or a ``DatetimeIndex``); a ``UserWarning`` is issued if its sample
            spacing (median and mean) deviates by more than 1 % from ``1 / sampling_rate_hz``. The data are not
            modified.
        sampling_rate_hz : float
            Sampling rate of ``data`` in Hz.

        Returns
        -------
        Self
            The instance with ``data_``, ``sampling_rate_hz_``, ``stride_events_`` and ``walking_bouts_``.

        Raises
        ------
        TypeError
            If ``data`` is not a data frame.
        ValueError
            If the sampling rate, thresholds, time index or quaternions are invalid or the foot contacts are missing.
        """
        self._clear_results()
        try:
            self._validate_and_store(data, sampling_rate_hz)
            self._stride_detection()
            self._clean_min_vel_event_list(self.turning_threshold_deg, self.max_stride_time_sec)
        except Exception:
            self._clear_results()
            raise
        return self

    @make_action_safe
    def extract(self, data: pd.DataFrame, *, sampling_rate_hz: float) -> Self:
        """Detect strides and calculate the spatio-temporal features (:meth:`detect` + features).

        Parameters
        ----------
        data : pd.DataFrame
            See :meth:`detect`.
        sampling_rate_hz : float
            Sampling rate of ``data`` in Hz.

        Returns
        -------
        Self
            The instance with all results of :meth:`detect` and ``features_`` (empty if a foot has no stride). If the
            run fails, no result remains. A ``UserWarning`` is issued if the time index has gaps (largest step > 1.5
            sample periods): ``gait_velocity`` and ``cadence`` are derived from sample counts and would be biased.
        """
        try:
            self.detect(data, sampling_rate_hz=sampling_rate_hz)
            self._calc_spatio_temporal_features()
        except Exception:
            self._clear_results()
            raise
        return self

    @property
    def gait_data(self) -> pd.DataFrame:
        """Data of the walking bouts (currently those of the left foot)."""
        return _cut_data(self.data_, self.walking_bouts_["left"])  # for now only the left bouts

    @property
    def joint_data(self) -> pd.DataFrame:
        """Joint data of the (time-index normalized) input."""
        return self.data_["mvnx_joint"]

    @property
    def segment_data(self) -> pd.DataFrame:
        """Segment data of the (time-index normalized) input."""
        return self.data_["mvnx_segment"]

    def _calc_spatio_temporal_features(self) -> None:
        """Calculate ``features_`` of the strides found by :meth:`detect` (empty if a foot has no stride)."""
        warn_if_index_gaps(self.data_.index, self.sampling_rate_hz_)
        self.features_ = self._spatio_temporal_features(self.sampling_rate_hz_)

    def _validate_and_store(self, data: pd.DataFrame, sampling_rate_hz: float) -> None:
        if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be finite and positive")
        if (
            self.max_stride_time_sec <= 0
            or self.turning_threshold_deg < 0
            or self.event_distance_m < 0
            or self.event_prominence_m < 0
        ):
            raise ValueError("Gait thresholds must be nonnegative and max_stride_time_sec positive")
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        work = data.copy(deep=True)
        if isinstance(work.index, pd.DatetimeIndex) and len(work):
            work.index = pd.Index((work.index - work.index[0]).total_seconds(), name="t")
        if work.empty or not work.index.is_monotonic_increasing or not work.index.is_unique:
            raise ValueError("Gait input must contain samples with a strictly increasing time index")
        if not np.isfinite(work.index.to_numpy(dtype=float)).all():
            raise ValueError("Gait time index must be finite seconds")
        warn_if_rate_mismatch(work, sampling_rate_hz)
        self.sampling_rate_hz_ = sampling_rate_hz
        self.data_ = work

    def _spatio_temporal_features(self, sampling_rate: float) -> pd.DataFrame:
        if any(events.empty for events in self.stride_events_.values()):
            return pd.DataFrame(
                index=pd.MultiIndex.from_arrays([[], []], names=["side", "s_id"]),
                columns=pd.MultiIndex.from_arrays(
                    [[], [], [], []], names=["data_format", "body_part", "channel", "axis"]
                ),
                dtype=float,
            )
        temporal_paras = TemporalParameterCalculation()
        temporal_paras = temporal_paras.calculate(
            stride_event_list=self.stride_events_,
            sampling_rate_hz=1,  # calculations were done in seconds not samples
        )

        temporal_features = pd.concat(temporal_paras.parameters_, names=["side", "s_id"])

        columns = pd.MultiIndex.from_product(
            [["gait_features"], ["TemporalFeatures"], temporal_features.columns, ["0"]],
            names=["data_format", "body_part", "channel", "axis"],
        )

        temporal_features.columns = columns

        # convert to match gaitmap definition
        df_left = _convert_position_and_orientation(
            self.segment_data["LeftFoot"][["pos", "ori"]],
            self.stride_events_["left"],
            self.walking_bouts_["left"],
            quaternion_order=self.quaternion_order,
        )
        df_right = _convert_position_and_orientation(
            self.segment_data["RightFoot"][["pos", "ori"]],
            self.stride_events_["right"],
            self.walking_bouts_["right"],
            quaternion_order=self.quaternion_order,
        )

        # match to sampling rate
        matched_stride_events = self.stride_events_.copy()
        matched_stride_events["left"] = _times_to_positions(self.stride_events_["left"], self.data_.index)
        matched_stride_events["right"] = _times_to_positions(self.stride_events_["right"], self.data_.index)

        spatial_paras_l = SpatialParameterCalculation()
        spatial_paras_l = spatial_paras_l.calculate(
            stride_event_list=matched_stride_events["left"],
            positions=df_left["pos"],
            orientations=df_left["ori"],
            sampling_rate_hz=sampling_rate,
        )

        spatial_paras_r = SpatialParameterCalculation()
        spatial_paras_r = spatial_paras_r.calculate(
            stride_event_list=matched_stride_events["right"],
            positions=df_right["pos"],
            orientations=df_right["ori"],
            sampling_rate_hz=sampling_rate,
        )

        paramater_df_l = spatial_paras_l.parameters_
        paramater_df_r = spatial_paras_r.parameters_

        paramater_df_l = paramater_df_l.join(_calc_cadence(paramater_df_l))
        paramater_df_r = paramater_df_r.join(_calc_cadence(paramater_df_r))

        paramater_df_l = paramater_df_l.join(
            _calc_max_knee_flexion(self.joint_data["jLeftKnee"]["ang"], self.stride_events_["left"]),
        )
        paramater_df_r = paramater_df_r.join(
            _calc_max_knee_flexion(self.joint_data["jRightKnee"]["ang"], self.stride_events_["right"])
        )

        paramater_df_l = paramater_df_l.join(
            _calc_min_knee_flexion(self.joint_data["jLeftKnee"]["ang"], self.stride_events_["left"]),
        )
        paramater_df_r = paramater_df_r.join(
            _calc_min_knee_flexion(self.joint_data["jRightKnee"]["ang"], self.stride_events_["right"])
        )

        paramater_df_l = paramater_df_l.join(
            _calc_max_arm_flexion(self.joint_data["jLeftElbow"]["ang"], self.stride_events_["left"]),
        )
        paramater_df_r = paramater_df_r.join(
            _calc_max_arm_flexion(self.joint_data["jRightElbow"]["ang"], self.stride_events_["right"])
        )

        paramater_df_l = paramater_df_l.join(
            _calc_min_arm_flexion(self.joint_data["jLeftElbow"]["ang"], self.stride_events_["left"]),
        )
        paramater_df_r = paramater_df_r.join(
            _calc_min_arm_flexion(self.joint_data["jRightElbow"]["ang"], self.stride_events_["right"])
        )

        spatial_features = pd.concat(
            {
                "left": paramater_df_l,
                "right": paramater_df_r,
            },
            names=["side", "s_id"],
        )

        columns = pd.MultiIndex.from_product(
            [["gait_features"], ["SpatialFeatures"], spatial_features.columns, ["0"]],
            names=["data_format", "body_part", "channel", "axis"],
        )

        spatial_features.columns = columns

        return spatial_features.join(temporal_features)

    def _stride_detection(self) -> None:
        stride_event_times = {
            "left": _get_stride_events_new(
                self.segment_data, "left", self.event_distance_m, self.event_prominence_m, self.quaternion_order
            ),
            "right": _get_stride_events_new(
                self.segment_data, "right", self.event_distance_m, self.event_prominence_m, self.quaternion_order
            ),
        }

        stride_event_times = {
            "left": _find_matching_stride_events(stride_event_times["left"]),
            "right": _find_matching_stride_events(stride_event_times["right"]),
        }

        min_vel = {
            "left": _get_min_vel(stride_event_times["left"], self.segment_data["LeftFoot"]),
            "right": _get_min_vel(stride_event_times["right"], self.segment_data["RightFoot"]),
        }

        # the peaks only separate the steps: both feet have the same peak, the contacts of each foot differ
        for side, events in stride_event_times.items():
            stride_event_times[side] = _use_foot_contacts(events, _get_foot_contact(self.data_, side))

        min_vel_event_list = {
            "left": _build_min_vel_event_list(stride_event_times["left"], min_vel["left"]),
            "right": _build_min_vel_event_list(stride_event_times["right"], min_vel["right"]),
        }

        self.stride_events_ = min_vel_event_list

    def _clean_min_vel_event_list(self, turning_thres: float = 5, max_stride_time: float = 2) -> None:
        cleaned, bouts = {}, {}
        for side, events in self.stride_events_.items():
            events = events.dropna()
            in_order = (events.pre_ic <= events.start) & (events.start < events.tc) & (events.ic <= events.end)
            events = events[in_order]
            if not events.empty:
                converted = _convert_position_and_orientation(
                    self.segment_data["Pelvis"],
                    events,
                    _get_gait_sequence(events),
                    quaternion_order=self.quaternion_order,
                )
                events = events.assign(hip_turn=_calc_hip_turning_angle(converted["ori"]))
                events = events[
                    (events.hip_turn.abs() < turning_thres) & ((events.end - events.start) < max_stride_time)
                ]
            cleaned[side] = events
            bouts[side] = _get_gait_sequence(events)
        self.stride_events_ = cleaned
        self.walking_bouts_ = bouts


def _convert_position_and_orientation(
    data: pd.DataFrame,
    min_vel_event_list: pd.DataFrame,
    sequence_list: pd.DataFrame,
    quaternion_order: QuaternionOrder = "wxyz",
) -> pd.DataFrame:
    """Convert data to match gaitmap definition.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe from Xsens system
    min_vel_event_list : :class:`~pandas.DataFrame`
        dataframe with segmented steps, according to gaitmap definition
    sequence_list : :class:`~pandas.DataFrame`
        Walking bouts. Unused; kept to leave the signature unchanged.
    quaternion_order : {"xyzw", "wxyz"}
        Order of unnamed orientation columns.

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with renamed columns and new index

    """
    cleaned_data = _cut_data(data, min_vel_event_list)

    # construct index
    s_id = []
    sample = []

    min_vel_event_list = min_vel_event_list.copy()
    min_vel_event_list["num_samples"] = [
        len(data.loc[start:end])
        for start, end in zip(min_vel_event_list["start"], min_vel_event_list["end"], strict=False)
    ]

    for idx, row in min_vel_event_list.iterrows():
        s_id.append(np.full(int(row["num_samples"]), idx))
        sample.append(np.arange(0, int(row["num_samples"])))

    s_id = np.concatenate(s_id)
    sample = np.concatenate(sample)

    multi_index = pd.MultiIndex.from_arrays((s_id, sample), names=["s_id", "sample"])

    if len(cleaned_data) != len(multi_index):
        raise ValueError(f"Length of index ({len(multi_index)}) and data ({len(cleaned_data)}) does not match!")

    cleaned_data = cleaned_data.set_index(multi_index)
    positions = pd.DataFrame(
        cleaned_data["pos"].to_numpy(), columns=["pos_x", "pos_y", "pos_z"], index=cleaned_data.index
    )
    orientations = pd.DataFrame(
        as_xyzw(cleaned_data["ori"], quaternion_order), columns=["q_x", "q_y", "q_z", "q_w"], index=cleaned_data.index
    )
    cleaned_data = pd.concat({"pos": positions, "ori": orientations}, axis=1)

    return cleaned_data


def _cut_data(data: pd.DataFrame, sequence_list: pd.DataFrame) -> pd.DataFrame:
    parts = [data.loc[start:end] for start, end in zip(sequence_list["start"], sequence_list["end"], strict=False)]
    return pd.concat(parts) if parts else data.iloc[:0].copy()


def _calc_max_knee_flexion(joint_angle: pd.DataFrame, min_vel_event_list: pd.DataFrame) -> pd.DataFrame:
    angle = pd.DataFrame(
        [
            joint_angle[start:end]["z"].max()
            for start, end in zip(min_vel_event_list["start"], min_vel_event_list["end"], strict=False)
        ],
        index=min_vel_event_list.index,
        columns=["max_knee_flexion"],
    )

    return angle


def _calc_min_knee_flexion(joint_angle: pd.DataFrame, min_vel_event_list: pd.DataFrame) -> pd.DataFrame:
    angle = pd.DataFrame(
        [
            joint_angle[start:end]["z"].min()
            for start, end in zip(min_vel_event_list["start"], min_vel_event_list["end"], strict=False)
        ],
        index=min_vel_event_list.index,
        columns=["min_knee_flexion"],
    )

    return angle


def _calc_max_arm_flexion(joint_angle: pd.DataFrame, min_vel_event_list: pd.DataFrame) -> pd.DataFrame:
    angle = pd.DataFrame(
        [
            joint_angle[start:end]["z"].max()
            for start, end in zip(min_vel_event_list["start"], min_vel_event_list["end"], strict=False)
        ],
        index=min_vel_event_list.index,
        columns=["max_arm_flexion"],
    )

    return angle


def _calc_min_arm_flexion(joint_angle: pd.DataFrame, min_vel_event_list: pd.DataFrame) -> pd.DataFrame:
    angle = pd.DataFrame(
        [
            joint_angle[start:end]["z"].min()
            for start, end in zip(min_vel_event_list["start"], min_vel_event_list["end"], strict=False)
        ],
        index=min_vel_event_list.index,
        columns=["min_arm_flexion"],
    )

    return angle


def _calc_hip_turning_angle(orientations: pd.DataFrame) -> pd.Series:
    start = orientations.groupby(level="s_id").first()
    end = orientations.groupby(level="s_id").last()
    angles = pd.Series(
        np.rad2deg(
            find_angle_between_orientations(
                Rotation.from_quat(end.to_numpy()),
                Rotation.from_quat(start.to_numpy()),
                np.asarray([0, 0, 1]),
            )
        ),
        index=start.index,
    )

    return angles


# deprecated
def _get_stride_events(foot_contacts: pd.DataFrame) -> pd.DataFrame:
    # change from 1 (contact to ground) to 0 (no ground contact) is possible initial contact (ic)
    diff_heel = np.ediff1d(foot_contacts["heel"], to_end=0)
    diff_heel = pd.DataFrame(diff_heel)
    diff_heel.index = foot_contacts.index
    ic = diff_heel == 1
    ic.columns = ["ic"]

    diff_toe = np.ediff1d(foot_contacts["toe"], to_end=0)
    diff_toe = pd.DataFrame(diff_toe)
    diff_toe.index = foot_contacts.index
    tc = diff_toe == -1
    tc.columns = ["tc"]

    return ic.join(tc)


def _get_stride_events_new(
    data: pd.DataFrame,
    side: str,
    distance_threshold: float = 0.4,
    prominence: float = 0.2,
    quaternion_order: QuaternionOrder = "wxyz",
) -> pd.DataFrame:
    # maximum distance between feet is a possible stride event: ic of the foot with the toe up (front foot, angle > 0),
    # tc of the foot with the toe down (rear foot, angle < 0)
    dist = (data["LeftFoot"]["pos"] - data["RightFoot"]["pos"]).apply(np.linalg.norm, axis=1)

    data_one_foot = data["LeftFoot"] if side == "left" else data["RightFoot"]

    foot_angle = x_axis_elevation_deg(data_one_foot["ori"], quaternion_order)

    peaks, _ = find_peaks(dist, height=distance_threshold, prominence=prominence)

    angle_at_event = foot_angle.iloc[peaks]

    tc = pd.Series(angle_at_event[angle_at_event < 0].index)
    ic = pd.Series(angle_at_event[angle_at_event >= 0].index)

    return pd.concat((ic, tc), keys=["ic", "tc"], axis=1)


def _get_foot_contact(data: pd.DataFrame, side: str) -> pd.Series:
    """Return whether the heel or the toe of a foot is on the floor."""
    columns = [("foot_contact", "FootContacts", side, part) for part in ("heel", "toe")]
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"The initial and terminal contacts require the MVNX foot contacts, missing: {missing}")
    contact = data[columns]
    if contact.isna().to_numpy().any():
        raise ValueError("Foot contacts must not contain missing values")
    return (contact > 0).any(axis=1)


def _use_foot_contacts(stride_events: pd.DataFrame, contact: pd.Series) -> pd.DataFrame:
    """Replace the foot-distance peaks around every swing by the contact changes of the foot.

    ``tc`` is the last loss of contact before the middle between both peaks and ``ic`` is the first contact after it.
    This skips short interruptions of the contact during stance. NaN if there is no contact change up to the peaks of
    the neighboring swings.
    """
    change = np.diff(contact.to_numpy().astype(int))
    times = contact.index.to_numpy()[1:]
    lost, gained = times[change == -1], times[change == 1]
    previous_ic = stride_events["ic"].shift(1).fillna(-np.inf)
    next_tc = stride_events["tc"].shift(-1).fillna(np.inf)
    events = []
    for tc, ic, lower, upper in zip(stride_events["tc"], stride_events["ic"], previous_ic, next_tc, strict=True):
        middle = (tc + ic) / 2  # NaN without ic: no event is found
        before = lost[(lost > lower) & (lost <= middle)]
        after = gained[(gained > middle) & (gained < upper)]
        events.append((before[-1] if len(before) else np.nan, after[0] if len(after) else np.nan))
    return pd.DataFrame(events, columns=["tc", "ic"], index=stride_events.index, dtype=float)


def _calc_cadence(df: pd.DataFrame) -> pd.Series:
    return pd.Series(df["gait_velocity"] / df["stride_length"] * 60, name="cadence")


def _clean_stride_events(segment_data: pd.DataFrame, stride_events: pd.DataFrame, thres: float = 50) -> pd.DataFrame:
    # change of contact is no stride event when gyr norm is low
    mask_gyr = segment_data["gyr"].apply(np.linalg.norm, axis=1) > thres

    ic_cleaned = pd.DataFrame(stride_events["ic"] & mask_gyr)
    ic_cleaned.columns = ["ic"]
    tc_cleaned = pd.DataFrame(stride_events["tc"] & mask_gyr)
    tc_cleaned.columns = ["tc"]
    stride_events = ic_cleaned.join(tc_cleaned)

    return stride_events


def _times_to_positions(events: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """Convert event times (index labels, seconds) to sample positions in ``index``.

    All events are labels of the time index (peaks, ``idxmin`` results and shifted copies of them), so their sample
    position is looked up in the index instead of calculating ``time * sampling_rate``. This is exact for any
    timestamps, including rounded or jittered ones (e.g. integer milliseconds / 1000 of the MVNX reader). On a regular
    grid starting at 0 it is identical to ``time * sampling_rate``. NaN stays NaN.

    Raises
    ------
    ValueError
        If an event time is not a label of ``index`` (should not happen).
    """
    columns = ["start", "end", "tc", "ic", "min_vel", "pre_ic"]
    times = events[columns]
    positions = pd.DataFrame(np.nan, index=times.index, columns=columns)
    for column in columns:
        valid = times[column].notna()
        found = index.get_indexer(times.loc[valid, column])
        if (found < 0).any():
            raise ValueError(f"Stride event times of {column!r} are not part of the time index")
        positions.loc[valid, column] = found.astype(float)
    return positions


def _find_matching_stride_events(stride_events: pd.DataFrame) -> pd.DataFrame:
    """Pair every tc with the first ic before the next tc (NaN if there is none)."""
    tc = stride_events["tc"].dropna().sort_values().to_numpy()
    ic = stride_events["ic"].dropna().sort_values().to_numpy()
    # first ic between this tc and the next tc; the last tc has no successor and therefore no ic (as before)
    ends = np.append(tc[1:], np.nan)[: len(tc)]
    pairs = []
    for start, end in zip(tc, ends, strict=True):
        inside = ic[(ic > start) & (ic < end)]
        pairs.append((start, inside[0] if len(inside) else np.nan))
    return pd.DataFrame(pairs, columns=["tc", "ic"], dtype=float)


def _get_stride_event_times(stride_events_cleaned: pd.DataFrame) -> pd.DataFrame:
    # ic_times = stride_events_cleaned["ic"]
    # ic_times = pd.DataFrame(ic_times[ic_times].index)
    # ic_times.columns = ["ic"]

    # tc_times = stride_events_cleaned["tc"]
    # tc_times = pd.DataFrame(tc_times[tc_times].index)
    # tc_times.columns = ["tc"]

    # stride_event_times = ic_times.combine_first(tc_times)

    stride_event_times = _find_matching_stride_events(stride_events_cleaned)

    return stride_event_times


def _get_min_vel(stride_events_cleaned: pd.DataFrame, segment_data: pd.DataFrame) -> pd.DataFrame:
    min_vel_list = []
    gyr_norm = segment_data["vel"].apply(np.linalg.norm, axis=1)

    # shift ic by 1 to get the matching ic and tc times
    stride_events_cleaned = stride_events_cleaned.copy()
    stride_events_cleaned["ic"] = stride_events_cleaned["ic"].shift(1)

    # drop first row
    stride_events_cleaned = stride_events_cleaned.iloc[1:, :]

    for ic, tc in zip(stride_events_cleaned["ic"], stride_events_cleaned["tc"], strict=False):
        if np.isnan(ic) or np.isnan(tc) or (tc - ic) < 0:
            min_vel_list.append(float("nan"))
        else:
            min_vel_list.append(gyr_norm.loc[ic:tc].idxmin())

    return pd.DataFrame(min_vel_list, columns=["min_vel"])


def _build_min_vel_event_list(stride_events_cleaned: pd.DataFrame, min_vel_events: pd.DataFrame) -> pd.DataFrame:
    min_vel_event_list = stride_events_cleaned.join(min_vel_events)
    min_vel_event_list["end"] = min_vel_event_list["min_vel"]
    # min_vel is min_vel(-1)
    min_vel_event_list["min_vel"] = min_vel_event_list["min_vel"].shift(1)
    # start = min_vel
    min_vel_event_list["start"] = min_vel_event_list["min_vel"]
    # pre_ic is ic(-1)
    min_vel_event_list["pre_ic"] = min_vel_event_list["ic"].shift(1)

    # drop first and last row
    min_vel_event_list = min_vel_event_list.iloc[1:-1, :]
    min_vel_event_list.index = np.arange(0, len(min_vel_event_list))
    min_vel_event_list.index.name = "s_id"

    return min_vel_event_list


def _get_gait_sequence(min_vel_events: pd.DataFrame) -> pd.DataFrame:
    """Group consecutive stride IDs; no detected strides means no walking bouts."""
    if min_vel_events.empty:
        return pd.DataFrame(columns=["start", "end"], dtype=float)
    split = np.flatnonzero(np.diff(min_vel_events.index.to_numpy()) != 1) + 1
    groups = np.split(np.arange(len(min_vel_events)), split)
    return pd.DataFrame(
        [(min_vel_events.iloc[g[0]]["start"], min_vel_events.iloc[g[-1]]["end"]) for g in groups],
        columns=["start", "end"],
    )
