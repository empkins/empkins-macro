"""tpcp contract and edge cases of the gait (``StrideDetection``) and ``TUG`` actions."""

import warnings
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from tpcp import get_results

from empkins_macro.feature_extraction import BaseAlgorithm, extract_spatio_temporal_features, extract_tug_features
from empkins_macro.feature_extraction._orientation import as_xyzw, x_axis_elevation_deg
from empkins_macro.feature_extraction.body_posture_gait import torso_bounce
from empkins_macro.feature_extraction.spatio_temporal import StrideDetection
from empkins_macro.feature_extraction.spatio_temporal._gait import _cut_data
from empkins_macro.feature_extraction.tug import TUG
from tests._gait_cases import synthetic_motion

ALGORITHMS = [StrideDetection, lambda: TUG(smoothing_window_samples=1)]


def test_gait_empty_steps_have_explicit_empty_results():
    algo = StrideDetection()
    assert get_results(algo) == {}
    algo.extract(synthetic_motion(walking=False), sampling_rate_hz=60)
    assert algo.features_.empty
    assert algo.features_.index.names == ["side", "s_id"]
    assert algo.features_.columns.names == ["data_format", "body_part", "channel", "axis"]
    assert all(frame.empty for frame in algo.stride_events_.values())
    assert all(frame.empty for frame in algo.walking_bouts_.values())
    assert get_results(algo.clone()) == {}


def test_gait_nonempty_executes_returns_self_and_preserves_input():
    data = synthetic_motion()
    original = data.copy(deep=True)
    algo = StrideDetection()
    assert algo.extract(data, sampling_rate_hz=60) is algo
    assert not algo.features_.empty
    assert algo.features_.columns.names == ["data_format", "body_part", "channel", "axis"]
    first = algo.features_.copy()
    algo.extract(data, sampling_rate_hz=60)
    pd.testing.assert_frame_equal(first, algo.features_)
    pd.testing.assert_frame_equal(original, data)
    with pytest.raises(ValueError, match="sampling_rate"):
        algo.extract(data, sampling_rate_hz=0)
    assert get_results(algo) == {}


def test_gait_results_use_trailing_underscore_and_parameters_are_untouched():
    algo = StrideDetection(turning_threshold_deg=7.0, quaternion_order="wxyz")
    params = algo.get_params()
    algo.extract(synthetic_motion(), sampling_rate_hz=60)
    assert algo.get_params() == params
    assert set(get_results(algo)) >= {"data_", "sampling_rate_hz_", "stride_events_", "walking_bouts_", "features_"}
    assert not hasattr(algo, "features")
    clone = algo.clone()
    assert clone.get_params() == params
    assert get_results(clone) == {}


def test_gait_detect_only_finds_events_and_extract_adds_features():
    data = synthetic_motion(count=1000, fs=100)
    detected = StrideDetection().detect(data, sampling_rate_hz=100)
    assert not hasattr(detected, "features_")
    extracted = StrideDetection().extract(data, sampling_rate_hz=100)
    for side in ("left", "right"):
        pd.testing.assert_frame_equal(detected.stride_events_[side], extracted.stride_events_[side])
        pd.testing.assert_frame_equal(detected.walking_bouts_[side], extracted.walking_bouts_[side])
    assert not extracted.features_.empty
    # detect after extract starts a new run: the features of the earlier run are gone
    extracted.detect(data, sampling_rate_hz=100)
    assert not hasattr(extracted, "features_")


@pytest.mark.parametrize(
    ("make", "actions", "removed"),
    [
        (StrideDetection, ("detect", "extract"), "calc_spatio_temporal_features"),
        (TUG, ("extract",), "extract_tug_features"),
    ],
)
def test_only_documented_actions_are_public(make, actions, removed):
    assert make._action_methods == actions
    assert not hasattr(make, removed)


def test_failed_gait_run_leaves_no_state_of_an_earlier_run():
    algo = StrideDetection().extract(synthetic_motion(), sampling_rate_hz=60)
    assert get_results(algo)
    broken = synthetic_motion().drop(columns=[("mvnx_segment", "Pelvis", "ori", "q0")])
    with pytest.raises(ValueError, match="four axes"):
        algo.extract(broken, sampling_rate_hz=60)
    assert get_results(algo) == {}
    fresh = StrideDetection()
    with pytest.raises(ValueError, match="four axes"):
        fresh.detect(broken, sampling_rate_hz=60)
    assert get_results(fresh) == {}


@pytest.mark.parametrize("make", ALGORITHMS)
@pytest.mark.parametrize("index", [pd.Index([], dtype=float), pd.DatetimeIndex([])])
def test_empty_input_has_clear_failure_and_no_results(make, index):
    algo = make()
    with pytest.raises(ValueError, match="time index"):
        algo.extract(pd.DataFrame(index=index), sampling_rate_hz=60)
    assert get_results(algo) == {}


@pytest.mark.parametrize("make", ALGORITHMS)
def test_invalid_inputs_are_rejected(make):
    data = synthetic_motion()
    algo = make()
    with pytest.raises(TypeError, match="DataFrame"):
        algo.extract(data.to_numpy(), sampling_rate_hz=60)
    for rate in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="sampling_rate_hz"):
            algo.extract(data, sampling_rate_hz=rate)
    with pytest.raises(ValueError, match="strictly increasing"):
        algo.extract(data.iloc[::-1], sampling_rate_hz=60)
    assert get_results(algo) == {}


@pytest.mark.parametrize("make", ALGORITHMS)
def test_datetime_index_is_converted_without_modifying_the_input(make):
    data = synthetic_motion()
    expected = make().extract(data, sampling_rate_hz=60)
    stamped = data.copy()
    # nanosecond timestamps: times * rate are integer samples only up to rounding noise (see _seconds_to_samples)
    stamped.index = pd.to_datetime(np.round(data.index.to_numpy() * 1e9).astype("int64") + 1_700_000_000_000_000_000)
    original = stamped.copy(deep=True)
    actual = make().extract(stamped, sampling_rate_hz=60)
    pd.testing.assert_frame_equal(stamped, original)
    pd.testing.assert_frame_equal(actual.features_.reset_index(drop=True), expected.features_.reset_index(drop=True))


def test_invalid_gait_parameters_raise():
    for params in ({"max_stride_time_sec": 0}, {"turning_threshold_deg": -1}, {"event_distance_m": -1}):
        with pytest.raises(ValueError, match="thresholds"):
            StrideDetection(**params).extract(synthetic_motion(), sampling_rate_hz=60)
    for params in ({"smoothing_window_samples": 0}, {"smoothing_window_samples": 2.0}, {"movement_threshold": -1}):
        with pytest.raises(ValueError, match="Invalid TUG"):
            TUG(**params).extract(synthetic_motion(), sampling_rate_hz=60)


def test_tug_no_motion_fails_clearly_without_results():
    algo = TUG(smoothing_window_samples=1)
    assert get_results(algo) == {}
    with pytest.raises(ValueError, match="No TUG"):
        algo.extract(synthetic_motion(walking=False), sampling_rate_hz=60)
    assert get_results(algo) == {}


def test_tug_valid_synthetic_transition_and_rerun():
    data = synthetic_motion()
    original = data.copy(deep=True)
    algo = TUG(smoothing_window_samples=1)
    assert algo.extract(data, sampling_rate_hz=60) is algo
    assert algo.features_.loc["tug_time", "data"] == pytest.approx(data.index[-1])
    assert algo.features_.loc["num_strides", "data"] > 0
    assert algo.start_ == data.index[0]
    assert algo.end_ == data.index[-1]
    pd.testing.assert_frame_equal(original, data)
    assert get_results(algo.clone()) == {}
    with pytest.raises(ValueError, match="No TUG"):
        algo.extract(synthetic_motion(walking=False), sampling_rate_hz=60)
    assert get_results(algo) == {}


def test_tug_results_and_parameters():
    algo = TUG(stride_threshold_m=0.5)
    params = algo.get_params()
    algo.extract(synthetic_motion(), sampling_rate_hz=60)
    assert algo.get_params() == params
    assert set(get_results(algo)) >= {"data_", "sampling_rate_hz_", "start_", "end_", "features_"}
    assert not any(hasattr(algo, name) for name in ("features", "start", "end", "data"))


def test_tug_missing_standing_transition_or_steps_fail_without_results():
    data = synthetic_motion()
    for part in ("LeftUpperLeg", "RightUpperLeg"):  # constant floor angle: no zero crossing
        data[[("mvnx_segment", part, "ori", c) for c in ("q0", "q1", "q2", "q3")]] = [1, 0, 0, 0]
    algo = TUG()
    with pytest.raises(ValueError, match="Standing transition"):
        algo.extract(data, sampling_rate_hz=60)
    assert get_results(algo) == {}
    with pytest.raises(ValueError, match="two step peaks"):
        TUG(stride_threshold_m=5.0).extract(synthetic_motion(), sampling_rate_hz=60)


def test_tug_failed_rerun_leaves_no_results_of_the_earlier_run():
    algo = TUG().extract(synthetic_motion(), sampling_rate_hz=60)
    assert "features_" in get_results(algo)
    algo.set_params(stride_threshold_m=5.0)
    with pytest.raises(ValueError, match="two step peaks"):
        algo.extract(synthetic_motion(), sampling_rate_hz=60)
    assert get_results(algo) == {}


@pytest.mark.parametrize("make", [StrideDetection, TUG])
def test_gait_and_tug_do_not_follow_the_cop_apply_contract(make):
    assert not issubclass(make, BaseAlgorithm)
    assert "apply" not in make._action_methods


def test_base_algorithm_contract_is_unchanged():
    assert BaseAlgorithm._action_methods == ("apply",)
    assert BaseAlgorithm.__mro__[1].__name__ == "_AlgorithmWithResults"

    class Dummy(BaseAlgorithm):
        def apply(self, data, *, sampling_rate_hz=None):
            self._clear_results()
            self.output_ = data
            self.other_ = 1
            return self

    dummy = Dummy().apply(pd.DataFrame())
    assert set(get_results(dummy)) == {"output_", "other_"}
    dummy._clear_results()
    assert get_results(dummy) == {}


def test_quaternion_order_and_named_axes():
    data = synthetic_motion()
    named = synthetic_motion(quat_axes=("x", "y", "z", "w"))
    reordered = synthetic_motion(quat_axes=("z", "w", "x", "y"))  # other column order, selected by name
    first = StrideDetection().extract(data, sampling_rate_hz=60).features_
    by_name = StrideDetection().extract(named, sampling_rate_hz=60).features_
    pd.testing.assert_frame_equal(first, by_name)
    pd.testing.assert_frame_equal(first, StrideDetection().extract(reordered, sampling_rate_hz=60).features_)
    # xyzw columns (w last) given positionally
    xyzw = data.copy()
    for part in ("LeftFoot", "RightFoot", "Pelvis"):
        c = [("mvnx_segment", part, "ori", q) for q in ("q0", "q1", "q2", "q3")]
        xyzw[c] = data[c].to_numpy()[:, [1, 2, 3, 0]]
    with_order = StrideDetection(quaternion_order="xyzw").extract(xyzw, sampling_rate_hz=60).features_
    pd.testing.assert_frame_equal(first, with_order, check_exact=False, rtol=1e-12)


def test_mvnx_orientations_are_scalar_first_by_default():
    assert StrideDetection().quaternion_order == TUG().quaternion_order == "wxyz"
    # identity (reference pose of every MVNX file), then toe up by 30 degrees and 90 degrees to the left
    toe_up = [np.cos(np.pi / 12), 0, -np.sin(np.pi / 12), 0]
    left = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    frame = pd.DataFrame([[1, 0, 0, 0], toe_up, left], columns=["q0", "q1", "q2", "q3"], index=[0.0, 0.1, 0.2])
    angle = x_axis_elevation_deg(frame)
    np.testing.assert_allclose(angle, [0, 30, 0], atol=1e-12)
    assert angle.index.equals(frame.index)


@pytest.mark.parametrize("quat_axes", [("q0", "q1", "q2", "q3"), ("x", "y", "z", "w")])
def test_initial_contact_belongs_to_the_front_foot_with_the_toe_up(quat_axes):
    data = synthetic_motion(quat_axes=quat_axes)
    algo = StrideDetection().extract(data, sampling_rate_hz=60)
    x = {side: data["mvnx_segment", f"{side}Foot", "pos", "x"] for side in ("Left", "Right")}
    for side, other in (("Left", "Right"), ("Right", "Left")):
        events = algo.stride_events_[side.lower()]
        assert (x[side].loc[events["ic"]] > x[other].loc[events["ic"]]).all()
        assert (x[side].loc[events["tc"]] < x[other].loc[events["tc"]]).all()
    spatial = algo.features_["gait_features", "SpatialFeatures"]
    np.testing.assert_allclose(spatial["ic_angle", "0"], 30, atol=1e-6)
    # the foot leaves the floor 10 % of the stride after its peak
    np.testing.assert_allclose(spatial["tc_angle", "0"], -30 * np.cos(0.2 * np.pi), atol=1e-6)


@pytest.mark.parametrize(("count", "fs"), [(900, 60), (1500, 100)])
def test_stance_is_longer_than_swing(count, fs):
    """Simulated: 40 % swing and 60 % stance, i.e. 10 % double support after every landing."""
    algo = StrideDetection().extract(synthetic_motion(count=count, fs=fs), sampling_rate_hz=fs)
    temporal = algo.features_["gait_features", "TemporalFeatures"].droplevel("axis", axis=1)
    np.testing.assert_allclose(temporal["stride_time"], 1.0, atol=1e-9)
    np.testing.assert_allclose(temporal["swing_time"], 0.4, atol=1e-9)
    np.testing.assert_allclose(temporal["stance_time"], 0.6, atol=1e-9)


def _contact(side, part):
    return ("foot_contact", "FootContacts", side, part)


def test_events_are_the_contact_changes_of_heel_or_toe():
    data = synthetic_motion()
    algo = StrideDetection().detect(data, sampling_rate_hz=60)
    for side in ("left", "right"):
        contact = data[[_contact(side, "heel"), _contact(side, "toe")]].any(axis=1)
        before = contact.shift(1)
        events = algo.stride_events_[side]
        for landing in ("ic", "pre_ic"):
            assert contact.loc[events[landing]].all()
            assert not before.loc[events[landing]].any()
        assert not contact.loc[events["tc"]].any()
        assert before.loc[events["tc"]].all()


def test_short_interruptions_of_the_contact_during_stance_are_ignored():
    data = synthetic_motion()
    expected = StrideDetection().extract(data, sampling_rate_hz=60)
    flicker = data.copy()
    for landing in expected.stride_events_["left"]["ic"]:  # no contact for two samples, 0.15 s after landing
        rows = (data.index > landing + 0.14) & (data.index < landing + 0.18)
        assert rows.sum() == 2
        flicker.loc[rows, [_contact("left", "heel"), _contact("left", "toe")]] = 0.0
    actual = StrideDetection().extract(flicker, sampling_rate_hz=60)
    pd.testing.assert_frame_equal(actual.features_, expected.features_)


def test_strides_without_a_contact_change_are_dropped():
    data = synthetic_motion()
    expected = StrideDetection().detect(data, sampling_rate_hz=60).stride_events_
    stride = expected["left"].iloc[3]
    dragged = data.copy()
    dragged.loc[stride["start"] : stride["end"], _contact("left", "toe")] = 1.0  # the toe never leaves the floor
    actual = StrideDetection().detect(dragged, sampling_rate_hz=60).stride_events_
    assert 3 not in actual["left"].index
    pd.testing.assert_frame_equal(actual["right"], expected["right"])
    unaffected = expected["left"].drop(index=[3, 4])  # the next stride has no preceding initial contact
    pd.testing.assert_frame_equal(actual["left"], unaffected)


def test_missing_foot_contacts_fail_clearly_without_results():
    data = synthetic_motion()
    algo = StrideDetection().detect(data, sampling_rate_hz=60)
    with pytest.raises(ValueError, match="require the MVNX foot contacts"):
        algo.detect(data.drop(columns="foot_contact", level="data_format"), sampling_rate_hz=60)
    assert get_results(algo) == {}
    data.loc[data.index[5], _contact("left", "toe")] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        algo.detect(data, sampling_rate_hz=60)


def test_tug_angles_are_negative_if_the_person_leans_forward():
    features = TUG(smoothing_window_samples=1).extract(synthetic_motion(), sampling_rate_hz=60).features_["data"]
    for part in ("Head", "T8"):  # simulated: from 25 degrees forward to 5 degrees backward
        assert features[f"{part}_min_angle"] == pytest.approx(-25)
        assert features[f"{part}_mean_angle"] == pytest.approx(-10)


def test_as_xyzw_validation():
    frame = pd.DataFrame([[0, 0, 0, 1.0]], columns=["q0", "q1", "q2", "q3"])
    np.testing.assert_array_equal(as_xyzw(frame), [[0, 0, 1.0, 0]])
    np.testing.assert_array_equal(as_xyzw(frame, "xyzw"), [[0, 0, 0, 1.0]])
    named = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=list("wzyx"))
    np.testing.assert_array_equal(as_xyzw(named), [[4.0, 3.0, 2.0, 1.0]])
    with pytest.raises(ValueError, match="four axes"):
        as_xyzw(frame.iloc[:, :3])
    with pytest.raises(ValueError, match="four axes"):
        as_xyzw(frame, "abcd")
    with pytest.raises(ValueError, match="finite and nonzero"):
        as_xyzw(frame * 0)
    with pytest.raises(ValueError, match="finite and nonzero"):
        as_xyzw(frame.assign(q0=np.nan))


def test_cut_data_is_inclusive_concatenates_and_handles_empty_sequences():
    data = pd.DataFrame({"a": np.arange(10.0)}, index=np.arange(10) / 10)
    cut = _cut_data(data, pd.DataFrame({"start": [0.1, 0.6], "end": [0.3, 0.7]}))
    assert list(cut["a"]) == [1, 2, 3, 6, 7]
    empty = _cut_data(data, pd.DataFrame({"start": [], "end": []}))
    assert empty.empty
    assert list(empty.columns) == ["a"]


def test_gait_data_property_returns_walking_bouts():
    algo = StrideDetection().extract(synthetic_motion(), sampling_rate_hz=60)
    bouts = algo.walking_bouts_["left"]
    gait = algo.gait_data
    assert gait.index[0] == bouts["start"].iloc[0]
    assert gait.index[-1] == bouts["end"].iloc[-1]
    assert algo.joint_data.columns.nlevels == 3


def test_high_level_empty_gait_schema():
    features, executed = extract_spatio_temporal_features(synthetic_motion(walking=False), sampling_rate_hz=60)
    assert features.empty
    assert features.index.names == ["feature_type", "body_part", "channel", "type", "metric", "axis"]
    assert executed.features_.empty


def test_high_level_gait_aggregates_stride_features_and_validates_names():
    data = synthetic_motion()
    features, executed = extract_spatio_temporal_features(data, sampling_rate_hz=60)
    expected = executed.features_.mean()
    aggregated = features["data"].droplevel(["feature_type", "type", "metric"])
    assert len(aggregated) == 16  # all entries of param_dict_gait_all
    for (body_part, channel, axis), value in aggregated.items():
        assert expected.loc[("gait_features", body_part, channel, axis)] == pytest.approx(value, rel=1e-12)
    with pytest.raises(ValueError, match="Unknown feature"):
        extract_spatio_temporal_features(data, {"no_such_feature": {}}, sampling_rate_hz=60)


def test_high_level_gait_with_own_feature_dict():
    """All forms of ``feature_dict``: one or several parameter dicts, body parts as string, list, or nested list."""
    feature_dict = {
        "std": [
            {"data_format": "gait_features", "param_dict": {"cadence": "SpatialFeatures"}},
            {"data_format": "gait_features", "param_dict": {"stride_time": [["TemporalFeatures"]]}},
        ],
        "mean_abs": {"data_format": "gait_features", "param_dict": {"ic_angle": ["SpatialFeatures"]}},
    }
    original = deepcopy(feature_dict)
    features, executed = extract_spatio_temporal_features(synthetic_motion(), feature_dict, sampling_rate_hz=60)
    strides = executed.features_["gait_features"]
    expected = {
        ("gait", "SpatialFeatures", "cadence", "std", "std", "0"): strides["SpatialFeatures", "cadence", "0"].std(
            ddof=0
        ),
        ("gait", "SpatialFeatures", "ic_angle", "abs_mean", "abs_mean", "0"): (
            strides["SpatialFeatures", "ic_angle", "0"].abs().mean()
        ),
        ("gait", "TemporalFeatures", "stride_time", "std", "std", "0"): (
            strides["TemporalFeatures", "stride_time", "0"].std(ddof=0)
        ),
    }
    assert features.index.tolist() == list(expected)
    np.testing.assert_allclose(features["data"], list(expected.values()), rtol=1e-9, atol=1e-12)
    assert feature_dict == original


@pytest.mark.parametrize(
    "params",
    [
        {"data_format": "nope", "param_dict": {"cadence": ["SpatialFeatures"]}},
        {"data_format": "gait_features", "param_dict": {"nope": ["SpatialFeatures"]}},
        {"data_format": "gait_features", "param_dict": {"cadence": ["nope"]}},
    ],
    ids=["data_format", "channel", "body_part"],
)
def test_high_level_gait_rejects_a_selection_that_is_missing_in_the_data(params):
    with pytest.raises(ValueError, match="expected to have the following columns.*nope"):
        extract_spatio_temporal_features(synthetic_motion(), {"mean": params}, sampling_rate_hz=60)


def test_high_level_tug():
    data = synthetic_motion()
    features = extract_tug_features(data, sampling_rate_hz=60)
    direct = TUG().extract(data, sampling_rate_hz=60).features_
    pd.testing.assert_frame_equal(features, direct)
    assert features.index.name == "features"


def test_torso_bounce_is_importable_and_returns_mean_vertical_velocity():
    data = synthetic_motion(vertical_velocity=0.25)
    out = torso_bounce(data, "mvnx_segment", {"vel": "T8"})
    assert out.index.names == ["body_part", "channel", "type", "metric", "axis"]
    assert out["data"].iloc[0] == pytest.approx(0.25)
    assert out.index[0][:4] == ("T8", "vel", "torso_bounce", "torso_bounce")


def test_torso_bounce_of_a_group_is_the_mean_of_its_body_parts():
    data = synthetic_motion(vertical_velocity=0.25)
    data["mvnx_segment", "Head", "vel", "z"] = 0.75
    out = torso_bounce(data, "mvnx_segment", {"vel": ["T8", ["T8", "Head"], "Head"]})["data"]
    assert out.index.get_level_values("body_part").tolist() == ["T8", "T8_Head", "Head"]
    assert out.tolist() == pytest.approx([0.25, 0.5, 0.75])
    with pytest.raises(ValueError, match="nope"):
        torso_bounce(data, "mvnx_segment", {"vel": "nope"})


def test_sampling_rate_is_required_in_the_high_level_functions():
    data = synthetic_motion()
    with pytest.raises(TypeError, match="sampling_rate_hz"):
        extract_spatio_temporal_features(data)
    with pytest.raises(TypeError, match="sampling_rate_hz"):
        extract_tug_features(data)


@pytest.mark.parametrize("make", ALGORITHMS)
def test_median_spacing_mismatch_warns_but_runs(make):
    data = synthetic_motion()
    with pytest.warns(UserWarning, match="sample spacing"):
        make().detect(data, sampling_rate_hz=100) if make is StrideDetection else make().extract(
            data, sampling_rate_hz=100
        )


def _rounded_ms(data):
    """Timestamps rounded to milliseconds: 60 Hz becomes a mix of 16 and 17 ms steps."""
    rounded = data.copy()
    rounded.index = pd.Index(np.round(data.index.to_numpy() * 1000) / 1000, name="t")
    return rounded


def test_rounded_millisecond_timestamps_do_not_warn(recwarn):
    data = _rounded_ms(synthetic_motion())
    diffs = np.unique(np.round(np.diff(data.index.to_numpy()) * 1000))
    assert set(diffs) == {16.0, 17.0}
    StrideDetection().detect(data, sampling_rate_hz=60)
    TUG().extract(data, sampling_rate_hz=60)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("rate", [60, 120, 240])
def test_millisecond_rounded_index_and_non_commensurable_period_give_plausible_features(rate, recwarn):
    """Real MVNX data: index = integer ms / 1000, stride period not a whole number of milliseconds or samples."""
    data = _rounded_ms(synthetic_motion(count=15 * rate, fs=rate, period=1.07))
    algo = StrideDetection().extract(data, sampling_rate_hz=rate)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
    for side in ("left", "right"):
        assert len(algo.stride_events_[side]) >= 10
    stride_time = algo.features_[("gait_features", "TemporalFeatures", "stride_time", "0")]
    np.testing.assert_allclose(stride_time.to_numpy(), 1.07, atol=1 / rate + 0.0025)  # events lie on samples
    assert abs(stride_time.mean() - 1.07) < 0.01
    assert np.isfinite(algo.features_[("gait_features", "SpatialFeatures", "stride_length", "0")]).all()
    features, _ = extract_spatio_temporal_features(data, sampling_rate_hz=rate)
    assert not features.empty


def test_jittered_timestamps_run_without_warning():
    data = synthetic_motion(period=1.07)
    jitter = 0.0007 * ((np.arange(len(data)) * 7) % 5 - 2)  # deterministic, +-1.4 ms, index stays increasing
    data.index = pd.Index(data.index.to_numpy() + jitter, name="t")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        algo = StrideDetection().extract(data, sampling_rate_hz=60)
    assert len(algo.stride_events_["left"]) >= 6


def test_rate_mismatch_warning_points_to_the_caller():
    data = synthetic_motion()
    for call in (
        lambda: StrideDetection().detect(data, sampling_rate_hz=100),
        lambda: TUG().extract(data, sampling_rate_hz=100),
        lambda: extract_tug_features(data, sampling_rate_hz=100),
    ):
        with pytest.warns(UserWarning, match="sample spacing") as record:
            try:
                call()
            except ValueError:
                pass
        assert record[0].filename == __file__


def test_numpy_integer_smoothing_window_is_accepted_but_bool_is_not():
    TUG(smoothing_window_samples=np.int64(1)).extract(synthetic_motion(), sampling_rate_hz=60)
    with pytest.raises(ValueError, match="Invalid TUG"):
        TUG(smoothing_window_samples=True).extract(synthetic_motion(), sampling_rate_hz=60)


def test_high_level_gait_validates_feature_names_even_without_strides():
    with pytest.raises(ValueError, match="Unknown feature"):
        extract_spatio_temporal_features(synthetic_motion(walking=False), {"nope": {}}, sampling_rate_hz=60)


def test_dropped_frames_warn_about_biased_gait_parameters():
    data = synthetic_motion()
    gappy = data.drop(data.index[9::10])  # every 10th frame missing
    with pytest.warns(UserWarning, match="gaps") as record:
        StrideDetection().extract(gappy, sampling_rate_hz=60)
    assert [w.filename for w in record if "gaps" in str(w.message)] == [__file__]
    with pytest.warns(UserWarning, match="gaps"):
        extract_spatio_temporal_features(gappy, sampling_rate_hz=60)


def test_exact_and_rounded_grids_do_not_warn_about_gaps(recwarn):
    data = synthetic_motion(period=1.07)
    StrideDetection().extract(data, sampling_rate_hz=60)
    StrideDetection().extract(_rounded_ms(data), sampling_rate_hz=60)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("rate", [60, 120, 240])
def test_rounded_index_features_equal_exact_grid_features(rate):
    exact = synthetic_motion(count=15 * rate, fs=rate, period=1.07)
    rounded = StrideDetection().extract(_rounded_ms(exact), sampling_rate_hz=rate).features_
    reference = StrideDetection().extract(exact, sampling_rate_hz=rate).features_
    assert rounded.shape == reference.shape
    temporal = reference.columns.get_level_values("body_part") == "TemporalFeatures"
    assert temporal.any()
    # spatial parameters only depend on the sample positions: identical
    np.testing.assert_array_equal(rounded.loc[:, ~temporal].to_numpy(), reference.loc[:, ~temporal].to_numpy())
    # temporal parameters are differences of timestamps rounded to 1 ms
    np.testing.assert_allclose(
        rounded.loc[:, temporal].to_numpy(), reference.loc[:, temporal].to_numpy(), rtol=0, atol=1e-3
    )
