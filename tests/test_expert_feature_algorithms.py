"""The expert features as tpcp algorithms: identical values, tpcp contract, and combination in a feature set."""

import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from empkins_io.sensors.motion_capture.body_parts import get_all_body_parts, get_body_parts_by_group
from sklearn.model_selection import ParameterGrid
from tpcp import get_results
from tpcp.testing import TestAlgorithmMixin

from empkins_macro.feature_extraction import GenericFeatures, MotionFeatureSet
from empkins_macro.feature_extraction.body_posture_expert import (
    AbsoluteMovement,
    BaseMotionFeature,
    BelowThreshold,
    EuclideanDistance,
    Flexion,
    RangeOfMotion,
    StaticPeriods,
)

from ._expert_cases import (
    CASES,
    DATA,
    SAMPLING_RATE,
    make_datetime_motion,
    make_motion,
    make_nan_motion,
    make_undefined_motion,
)

LEVELS = ["body_part", "channel", "type", "metric", "axis"]
ALGORITHMS = {
    "static_periods": StaticPeriods,
    "below_threshold": BelowThreshold,
    "euclidean_distance": EuclideanDistance,
    "flexion": Flexion,
    "range_of_motion": RangeOfMotion,
    "absolute_movement": AbsoluteMovement,
}
HANDS = ["LeftHand", "RightHand"]
STATIC = {"data_format": "mvnx_segment", "channel": "vel"}
POSITION = {"data_format": "mvnx_segment", "channel": "pos"}
ANGLE = {"data_format": "mvnx_joint", "channel": "ang"}
RUN = {"system": "xsens", "sampling_rate_hz": SAMPLING_RATE}


@pytest.fixture(autouse=True)
def _ignore_pandas_stack_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The previous implementation of stack", category=FutureWarning)
        yield


@pytest.fixture(scope="module")
def reference():
    path = Path(__file__).parent / "data" / "expert_reference.csv"
    return pd.read_csv(path, index_col=["case", *LEVELS], float_precision="round_trip")


def _algorithm(feature: str, params: dict) -> BaseMotionFeature:
    """Algorithm with the settings of a former feature function; settings without effect on the values are dropped."""
    params = {k: v for k, v in params.items() if k not in ("suffix", "min_distance_cutoff")}
    # body_part of the functions is one body part or one group, i.e. one element of the parameter of the classes
    params["pairs" if feature == "euclidean_distance" else "body_parts"] = [params.pop("body_part")]
    if feature != "flexion":
        params.pop("axis", None)
    if "overlap_percent" in params:
        overlap = params.pop("overlap_percent")
        params["overlap_fraction"] = overlap / 100 if overlap > 1 else overlap
    return ALGORITHMS[feature](**params)


def _assert_close(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    # tolerance: the reference was generated on macOS, other platforms differ in the last bits
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-9, atol=1e-9, check_dtype=False)


# --- parity with the implementation before the features became algorithms ------------------------------------------


def _expected(reference: pd.DataFrame, case: str) -> pd.DataFrame:
    """Reference of ``case`` in the current format: with ``feature_type``, without the former label options."""
    _, feature, params = CASES[case]
    expected = reference.xs(case, level="case").reset_index()
    expected["type"] = feature  # suffix=True appended the parameters to the name
    if feature != "flexion":
        expected["axis"] = expected["axis"].replace(params.get("axis", "norm"), "norm")
    return pd.concat({"expert": expected.set_index(LEVELS)}, names=["feature_type"])


@pytest.mark.parametrize("case", list(CASES))
def test_algorithm_matches_reference(case, reference):
    data, feature, params = CASES[case]
    motion = DATA[data]()
    original = motion.copy(deep=True)
    result = _algorithm(feature, params).extract(motion, **RUN).features_
    _assert_close(result, _expected(reference, case))
    pd.testing.assert_frame_equal(motion, original, check_exact=True)


def test_feature_set_matches_reference(reference):
    cases = ["static_multi", "below_single", "euclid", "flexion", "range_of_motion", "absolute_multi"]
    feature_set = MotionFeatureSet([(case, _algorithm(*CASES[case][1:])) for case in cases])
    result = feature_set.extract(make_motion(), **RUN)
    _assert_close(result.features_, pd.concat([_expected(reference, case) for case in cases]).sort_index())
    assert {algorithm.sampling_rate_hz for algorithm in result.algorithms_.values()} == {SAMPLING_RATE}


# --- tpcp contract ------------------------------------------------------------------------------------------------


class _FeatureContract(TestAlgorithmMixin):
    ONLY_DEFAULT_PARAMS = False

    def test_passes_safe_action_checks(self, after_action_instance):
        # tpcp 2.x passes the instance twice if the action is already decorated with make_action_safe (fixed in 3.0).
        # The decorated action runs the same checks itself.
        after_action_instance.extract(after_action_instance.data, **RUN)


class TestStaticPeriods(_FeatureContract):
    __test__ = True
    ALGORITHM_CLASS = StaticPeriods

    @pytest.fixture
    def after_action_instance(self):
        return StaticPeriods(body_parts=[HANDS], **STATIC).extract(make_motion(), **RUN)


class TestBelowThreshold(_FeatureContract):
    __test__ = True
    ALGORITHM_CLASS = BelowThreshold

    @pytest.fixture
    def after_action_instance(self):
        return BelowThreshold(body_parts=[HANDS], **STATIC).extract(make_motion(), **RUN)


class TestEuclideanDistance(_FeatureContract):
    __test__ = True
    ALGORITHM_CLASS = EuclideanDistance

    @pytest.fixture
    def after_action_instance(self):
        return _algorithm(*CASES["euclid"][1:]).extract(make_motion(), **RUN)


class TestFlexion(_FeatureContract):
    __test__ = True
    ALGORITHM_CLASS = Flexion

    @pytest.fixture
    def after_action_instance(self):
        return _algorithm(*CASES["flexion"][1:]).extract(make_motion(), **RUN)


class TestRangeOfMotion(_FeatureContract):
    __test__ = True
    ALGORITHM_CLASS = RangeOfMotion

    @pytest.fixture
    def after_action_instance(self):
        return _algorithm(*CASES["range_of_motion"][1:]).extract(make_motion(), **RUN)


class TestAbsoluteMovement(_FeatureContract):
    __test__ = True
    ALGORITHM_CLASS = AbsoluteMovement

    @pytest.fixture
    def after_action_instance(self):
        return AbsoluteMovement(body_parts=[HANDS]).extract(make_motion(), **RUN)


class TestMotionFeatureSet(_FeatureContract):
    __test__ = True
    ALGORITHM_CLASS = MotionFeatureSet

    @pytest.fixture
    def after_action_instance(self):
        return _feature_set().extract(make_motion(), **RUN)


# --- several body parts in one instance ----------------------------------------------------------------------------


_MIXED = ["RightHand", "Trunk", HANDS, "Head"]
SEVERAL = {
    "static_periods": {"body_parts": _MIXED, **STATIC},
    "below_threshold": {"body_parts": _MIXED, **STATIC, "threshold": 0.3},
    "absolute_movement": {"body_parts": _MIXED},
    "euclidean_distance": {
        "pairs": [["LeftHand", "Head"], HANDS, ["Head", "Pelvis"]],
        **POSITION,
        "distance_thres": 0.4,
    },
    "flexion": {"body_parts": ["jT1C7", ["jL5S1"]], **ANGLE, "axis": "y"},
    "range_of_motion": {"body_parts": ["jT1C7", ["jL5S1"]], **ANGLE},
}


def _make_trunk_motion() -> pd.DataFrame:
    """Synthetic data that also contain all segments of the group ``Trunk``: shifted copies of the right hand."""
    motion = make_motion()
    hand = motion.xs("RightHand", axis=1, level="body_part", drop_level=False)
    trunk = [
        pd.DataFrame(np.roll(hand, 3 * i, axis=0), index=hand.index, columns=hand.columns).rename(
            columns={"RightHand": part}, level="body_part"
        )
        for i, part in enumerate(get_body_parts_by_group("xsens", "Trunk"))
    ]
    return pd.concat([motion, *trunk], axis=1)


def _parameter(name: str) -> str:
    return "pairs" if name == "euclidean_distance" else "body_parts"


def _label(element: str | list[str]) -> str:
    return element if isinstance(element, str) else "_".join(element)


@pytest.mark.parametrize("name", list(SEVERAL))
def test_several_elements_equal_separate_instances(name):
    motion, params, key = _make_trunk_motion(), SEVERAL[name], _parameter(name)
    together = ALGORITHMS[name](**params).extract(motion, **RUN)
    separate = [ALGORITHMS[name](**{**params, key: [element]}).extract(motion, **RUN) for element in params[key]]
    for result, axis in (("features_", 0), ("periods_", 0), ("distance_", 1)):
        assert hasattr(together, result) == hasattr(separate[0], result)
        if hasattr(together, result):
            expected = pd.concat([getattr(single, result) for single in separate], axis=axis)
            pd.testing.assert_frame_equal(getattr(together, result), expected, check_exact=True)


@pytest.mark.parametrize("name", list(SEVERAL))
def test_rows_follow_the_order_of_the_elements(name):
    params, key = SEVERAL[name], _parameter(name)
    for elements in (params[key], params[key][::-1]):
        feature = ALGORITHMS[name](**{**params, key: elements}).extract(_make_trunk_motion(), **RUN)
        labels = [_label(element) for element in elements]
        assert list(feature.features_.index.unique("body_part")) == labels
        if name == "euclidean_distance":
            assert list(feature.distance_.columns) == labels


@pytest.mark.parametrize("name", ["static_periods", "below_threshold", "absolute_movement"])
def test_named_group_equals_the_list_of_its_body_parts(name):
    trunk = list(get_body_parts_by_group("xsens", "Trunk"))
    feature = ALGORITHMS[name](**{**SEVERAL[name], "body_parts": ["Trunk", trunk]})
    features = feature.extract(_make_trunk_motion(), **RUN).features_
    named, listed = (features.xs(label, level="body_part") for label in ("Trunk", "_".join(trunk)))
    pd.testing.assert_frame_equal(named, listed, check_exact=True)


@pytest.mark.parametrize("name", list(SEVERAL))
def test_parameters_are_not_modified_and_can_be_changed(name):
    key = _parameter(name)
    elements = deepcopy(SEVERAL[name][key])
    feature = ALGORITHMS[name](**{**SEVERAL[name], key: elements})
    feature.extract(_make_trunk_motion(), **RUN)
    assert feature.get_params()[key] is elements
    assert elements == SEVERAL[name][key]
    assert feature.clone().get_params()[key] == elements
    changed = feature.clone().set_params(**{key: elements[:1]}).extract(_make_trunk_motion(), **RUN)
    assert list(changed.features_.index.unique("body_part")) == [_label(elements[0])]


@pytest.mark.parametrize(
    ("elements", "error", "match"),
    [
        ("Head", TypeError, "must be a list"),
        (None, TypeError, "must be a list"),
        ([], ValueError, "must not be empty"),
        ([["Trunk", "Head"]], ValueError, "single body parts"),
        (["Head", "Head"], ValueError, "more than once"),
        (["Unknown", "Head"], ValueError, "available are"),
    ],
)
@pytest.mark.parametrize("name", [name for name in SEVERAL if name != "euclidean_distance"])
def test_invalid_body_parts_raise(name, elements, error, match):
    feature = ALGORITHMS[name](**{**SEVERAL[name], "body_parts": elements})  # no validation in the constructor
    with pytest.raises(error, match=match):
        feature.extract(make_motion(), **RUN)
    assert get_results(feature) == {}


@pytest.mark.parametrize(
    ("pairs", "error", "match"),
    [
        (HANDS, TypeError, "list of two body parts"),
        ([], ValueError, "must not be empty"),
        ([["Head"]], ValueError, "two body parts"),
        ([["Trunk", "Head"]], ValueError, "single body parts"),
        ([HANDS, HANDS], ValueError, "more than once"),
        ([HANDS, ["Head", "Unknown"]], ValueError, "available are"),
    ],
)
def test_invalid_pairs_raise(pairs, error, match):
    feature = EuclideanDistance(pairs=pairs, **POSITION)
    with pytest.raises(error, match=match):
        feature.extract(make_motion(), **RUN)
    assert get_results(feature) == {}


@pytest.mark.parametrize("name", list(SEVERAL))
def test_body_parts_are_required(name):
    params = {key: value for key, value in SEVERAL[name].items() if key != _parameter(name)}
    with pytest.raises(TypeError, match=_parameter(name)):
        ALGORITHMS[name](**params)


# --- behavior of the single features ------------------------------------------------------------------------------


def test_periods_are_available_and_consistent_with_the_features():
    feature = StaticPeriods(body_parts=[HANDS], **STATIC).extract(make_motion(), **RUN)
    assert list(feature.periods_.columns) == ["start", "end"]
    duration = feature.periods_["end"] - feature.periods_["start"]
    ratio = feature.features_.xs("ratio_percent", level="metric")["data"].item()
    assert ratio == pytest.approx(100 * duration.sum() / 10)
    assert feature.periods_["end"].iloc[-1] == pytest.approx(10.0)  # the last rest phase reaches the last sample


def _assert_periods_structure(periods: pd.DataFrame) -> None:
    assert list(periods.columns) == ["start", "end"]
    assert list(periods.dtypes) == [float, float]
    assert list(periods.index.names) == ["body_part", "period"]
    for label in periods.index.unique("body_part"):
        assert list(periods.loc[label].index) == list(range(len(periods.loc[label])))


def test_periods_are_numbered_per_label():
    periods = StaticPeriods(body_parts=["Head", HANDS], **STATIC).extract(make_motion(), **RUN).periods_
    _assert_periods_structure(periods)
    assert list(periods.index) == [("Head", 0), ("Head", 1), ("LeftHand_RightHand", 0), ("LeftHand_RightHand", 1)]


def test_label_without_periods_has_no_rows_but_features():
    # the head does not move at all in these data, so its threshold is undefined
    feature = BelowThreshold(body_parts=["Head", "RightHand"], **STATIC).extract(make_undefined_motion(), **RUN)
    _assert_periods_structure(feature.periods_)
    assert list(feature.periods_.index.unique("body_part")) == ["RightHand"]
    assert feature.features_.xs("Head", level="body_part")["data"].isna().all()
    assert feature.features_.xs("RightHand", level="body_part")["data"].notna().all()


@pytest.mark.parametrize(
    "feature",
    [
        StaticPeriods(body_parts=["Head", HANDS], **STATIC, threshold=-1.0),
        BelowThreshold(body_parts=["Head", HANDS], **STATIC, threshold=0.0),
        EuclideanDistance(pairs=[HANDS, ["LeftHand", "Head"]], **POSITION, distance_thres=0.0),
        EuclideanDistance(pairs=[HANDS], **POSITION, distance_thres=0.0),
    ],
)
def test_empty_periods_keep_the_structure(feature):
    feature = feature.clone().extract(make_motion(), **RUN)
    _assert_periods_structure(feature.periods_)
    assert feature.periods_.empty
    assert (feature.features_.xs("count_per_min", level="metric")["data"] == 0).all()


def test_distance_has_one_column_per_pair():
    motion = make_nan_motion()
    pairs = [HANDS, ["Head", "Pelvis"]]
    distance = EuclideanDistance(pairs=pairs, **POSITION).extract(motion, **RUN).distance_
    pd.testing.assert_index_equal(distance.index, motion.index)
    pd.testing.assert_index_equal(distance.columns, pd.Index(["LeftHand_RightHand", "Head_Pelvis"], name="body_part"))
    position = motion["mvnx_segment"].xs("pos", axis=1, level="channel")
    expected = np.linalg.norm(position["Head"] - position["Pelvis"], axis=1)
    np.testing.assert_allclose(distance["Head_Pelvis"], expected, rtol=1e-12)
    assert distance["LeftHand_RightHand"].isna().sum() == 10
    assert distance["Head_Pelvis"].notna().all()


def test_times_of_datetime_data_are_seconds():
    feature = EuclideanDistance(pairs=[HANDS], **POSITION, distance_thres=0.4)
    expected = feature.clone().extract(make_motion(), **RUN)
    result = feature.clone().extract(make_datetime_motion(), **RUN)
    np.testing.assert_allclose(result.distance_.index, expected.distance_.index, atol=1e-6)
    np.testing.assert_allclose(result.periods_, expected.periods_, atol=1e-6)


def test_distance_is_available():
    feature = _algorithm(*CASES["euclid"][1:]).extract(make_motion(), **RUN)
    assert len(feature.distance_) == len(make_motion())
    assert feature.features_.xs("mean", level="metric")["data"].item() == pytest.approx(
        feature.distance_["LeftHand_RightHand"].mean()
    )


@pytest.mark.parametrize("feature", [StaticPeriods, BelowThreshold, EuclideanDistance])
@pytest.mark.parametrize("rate", [None, 0, -1, np.nan])
def test_event_features_require_a_valid_sampling_rate(feature, rate):
    params = {"pairs": [HANDS], **POSITION} if feature is EuclideanDistance else {"body_parts": [HANDS], **STATIC}
    algorithm = feature(**params)
    with pytest.raises(ValueError):  # noqa: PT011
        algorithm.extract(make_motion(), system="xsens", sampling_rate_hz=rate)
    assert get_results(algorithm) == {}


def test_failed_run_leaves_no_results_of_an_earlier_run():
    feature = StaticPeriods(body_parts=[HANDS], **STATIC).extract(make_motion(), **RUN)
    assert get_results(feature)
    feature.set_params(overlap_fraction=50)
    with pytest.raises(ValueError, match="overlap_fraction"):
        feature.extract(make_motion(), **RUN)
    assert get_results(feature) == {}


@pytest.mark.parametrize("params", [{"window_sec": 0}, {"overlap_fraction": 1}, {"overlap_fraction": -0.1}])
def test_static_periods_rejects_invalid_windows(params):
    feature = StaticPeriods(body_parts=["Head"], **STATIC, **params)  # no validation in the constructor
    with pytest.raises(ValueError, match=next(iter(params))):
        feature.extract(make_motion(), **RUN)


@pytest.mark.parametrize("feature", [Flexion, RangeOfMotion])
@pytest.mark.parametrize("group", [["jL5S1", "jT1C7"], "Trunk", "Lumbar"])
def test_joint_features_reject_groups(feature, group):
    algorithm = feature(body_parts=["jL5S1", group], **ANGLE)
    with pytest.raises(ValueError, match="only defined for single joints"):
        algorithm.extract(make_motion(), **RUN)
    assert get_results(algorithm) == {}


def test_absolute_movement_rejects_unsupported_system():
    with pytest.raises(ValueError, match="supports the systems"):
        AbsoluteMovement(body_parts=["Head"]).extract(make_motion(), system="mediapipe")


def test_input_is_validated():
    feature = AbsoluteMovement(body_parts=["Head"])
    with pytest.raises(ValueError, match="Unknown motion capture system"):
        feature.extract(make_motion(), system="nope")
    with pytest.raises(TypeError, match="DataFrame"):
        feature.extract(make_motion().to_numpy(), system="xsens")


def test_misspelled_parameters_fail():
    with pytest.raises(TypeError, match="distance_threshold"):
        EuclideanDistance(pairs=[HANDS], **POSITION, distance_threshold=0.4)


@pytest.mark.parametrize("name", ["static_periods", "below_threshold", "euclidean_distance"])
def test_sampling_rate_mismatch_warns_once_and_points_to_the_caller(name):
    algorithm = ALGORITHMS[name](**SEVERAL[name])
    with pytest.warns(UserWarning, match="sample spacing") as record:
        algorithm.extract(_make_trunk_motion(), system="xsens", sampling_rate_hz=100)
    assert [w.filename for w in record if "sample spacing" in str(w.message)] == [__file__]


def test_group_with_one_body_part_equals_the_body_part():
    motion = make_motion()
    expected = StaticPeriods(body_parts=["Head"], **STATIC).extract(motion, **RUN).features_
    for group in (["Head"], ("Head",)):
        result = StaticPeriods(body_parts=[group], **STATIC).extract(motion, **RUN).features_
        pd.testing.assert_frame_equal(result, expected, check_exact=True)


def test_absolute_movement_of_the_total_body():
    head = make_motion().xs("Head", axis=1, level="body_part", drop_level=False)
    parts = get_all_body_parts("xsens")
    total = pd.concat([head.rename(columns={"Head": part}, level="body_part") for part in parts], axis=1)
    result = AbsoluteMovement(body_parts=["TotalBody", "Head"]).extract(total, system="xsens").features_
    values = result["data"].droplevel([level for level in result.index.names if level != "body_part"])
    assert values["TotalBody"] == pytest.approx(len(parts) * values["Head"])


# --- feature set --------------------------------------------------------------------------------------------------


def _feature_set() -> MotionFeatureSet:
    generic = GenericFeatures(["mean"], data_format="mvnx_segment", channels=["vel"], body_parts=["Head"])
    return MotionFeatureSet(
        [
            ("generic", generic),
            ("static_hands", StaticPeriods(body_parts=[HANDS], **STATIC)),
            ("below_head", BelowThreshold(body_parts=["Head"], **STATIC)),
        ]
    )


def test_feature_set_combines_generic_and_expert_features():
    motion = make_motion()
    feature_set = _feature_set()
    params = {name: algorithm.get_params() for name, algorithm in feature_set.features}
    result = feature_set.extract(motion, **RUN)
    assert set(result.features_.index.get_level_values("feature_type")) == {"generic", "expert"}
    assert len(result.features_) == 3 + 5 + 5
    single = StaticPeriods(body_parts=[HANDS], **STATIC).extract(motion, **RUN)
    pd.testing.assert_frame_equal(result.algorithms_["static_hands"].periods_, single.periods_)
    for name, algorithm in result.features:  # the configured algorithms are neither changed nor filled with results
        assert algorithm.get_params() == params[name]
        assert get_results(algorithm) == {}


def test_parameters_of_a_feature_set_can_be_searched():
    motion = make_motion()
    feature_set = _feature_set()
    ratios = []
    for params in ParameterGrid({"features__static_hands__threshold": [-1.0, 1e-4, 10.0]}):
        run = feature_set.clone().set_params(**params).extract(motion, **RUN)
        ratios.append(run.features_.xs(("static_periods", "ratio_percent"), level=("type", "metric"))["data"].item())
    assert ratios[0] == 0
    assert 0 < ratios[1] < 100
    assert ratios[2] == pytest.approx(100)
    assert feature_set.get_params()["features__static_hands__threshold"] == 0.0001


def test_feature_set_rejects_ambiguous_or_invalid_configurations():
    motion = make_motion()
    static = StaticPeriods(body_parts=["Head"], **STATIC)
    with pytest.raises(ValueError, match="at least one"):
        MotionFeatureSet([]).extract(motion, **RUN)
    with pytest.raises(ValueError, match="unique"):
        MotionFeatureSet([("a", static), ("a", static)]).extract(motion, **RUN)
    with pytest.raises(ValueError, match="same feature"):
        MotionFeatureSet([("a", static), ("b", static.clone().set_params(threshold=1.0))]).extract(motion, **RUN)


def test_failed_feature_set_leaves_no_results():
    feature_set = _feature_set().extract(make_motion(), **RUN)
    with pytest.raises(ValueError, match="requires sampling_rate_hz"):
        feature_set.extract(make_motion(), system="xsens")
    assert get_results(feature_set) == {}


def _make_perception_neuron_motion() -> pd.DataFrame:
    """Global positions and velocities of the upper extremities, 5 s at 100 Hz with a rest phase."""
    rng = np.random.default_rng(3)
    time = np.arange(500) / 100
    parts = get_body_parts_by_group("perception_neuron", "UpperExtremities")
    scale = {"pos_global": np.ones(len(time)), "vel_global": np.where((time > 1) & (time < 3), 0, 1)}
    data = {
        ("global_pose", part, channel, axis): factor * rng.normal(size=len(time))
        for part in parts
        for channel, factor in scale.items()
        for axis in "xyz"
    }
    return pd.DataFrame(data, index=pd.Index(time, name="t")).rename_axis(
        columns=["data_format", "body_part", "channel", "axis"]
    )


def test_feature_set_passes_system_and_sampling_rate():
    """Other values than xsens and 60 Hz, which most tests use."""
    motion = _make_perception_neuron_motion()
    parts = get_body_parts_by_group("perception_neuron", "UpperExtremities")
    assert parts != get_body_parts_by_group("xsens", "UpperExtremities")
    velocity = {"body_parts": ["UpperExtremities"], "data_format": "global_pose"}
    feature_set = MotionFeatureSet(
        [
            ("static", StaticPeriods(**velocity, channel="vel_global")),
            ("generic", GenericFeatures(["mean"], **velocity, channels=["vel_global"])),
            ("movement", AbsoluteMovement(body_parts=["UpperExtremities"])),
        ]
    )
    features = feature_set.extract(motion, system="perception_neuron", sampling_rate_hz=100).features_["data"]

    static = features.xs("static_periods", level="type").droplevel(["feature_type", "body_part", "channel", "axis"])
    assert static["count_per_min"] == pytest.approx(60 / 5)
    assert 1 <= static["max_duration_sec"] <= 2
    mean_x = np.mean([motion["global_pose"][part]["vel_global"]["x"].mean() for part in parts])
    assert features["generic", "UpperExtremities", "vel_global", "mean", "mean", "x"] == pytest.approx(mean_x)
    norms = [np.linalg.norm(motion["global_pose"][part]["pos_global"], axis=1) for part in parts]
    movement = np.abs(np.diff(norms, axis=1)).sum() / len(motion)
    assert features.xs("absolute_movement", level="type").item() == pytest.approx(movement)


@pytest.mark.parametrize("group", [["Head", "RightHand"], ["RightHand", "Head"]])
def test_below_threshold_is_undefined_if_any_body_part_does_not_move(group):
    # the head does not move at all in these data
    features = BelowThreshold(body_parts=[group], **STATIC).extract(make_undefined_motion(), **RUN).features_
    assert features["data"].isna().all()


def test_default_settings():
    static = StaticPeriods(body_parts=["Head"]).get_params()
    assert (static["window_sec"], static["overlap_fraction"], static["threshold"]) == (1, 0.5, 0.0001)
    assert BelowThreshold(body_parts=["Head"]).threshold == 0.1
    assert EuclideanDistance(pairs=[HANDS]).distance_thres == 20


@pytest.mark.parametrize("body_parts", [["TotalBody"], [HANDS], ["RightHand"]])
def test_absolute_movement_requires_the_position_of_all_body_parts(body_parts):
    """Without the error, the group would silently be the movement of the remaining body parts."""
    motion = make_motion().sort_index(axis=1).drop(columns=[("mvnx_segment", "RightHand", "pos")])
    with pytest.raises(ValueError, match="does not contain"):
        AbsoluteMovement(body_parts=body_parts).extract(motion, system="xsens")


@pytest.mark.parametrize(
    ("changes", "error", "match"),
    [
        ({"body_parts": ["Haed"]}, ValueError, r"body part\(s\) \['Haed'\], available are \['Head'"),
        ({"channel": "vle"}, ValueError, r"channel\(s\) \['vle'\], available are \['pos', 'vel'\]"),
        ({"data_format": "mvnx"}, ValueError, "data format 'mvnx', available are"),
        ({"channel": ["vel"]}, TypeError, "channel must be a single name"),
        ({"threshold": "5e-5"}, TypeError, r"threshold must be a number, got '5e-5' \(str\)"),
        ({"threshold": np.nan}, ValueError, "threshold must not be NaN"),
    ],
)
@pytest.mark.parametrize("feature", [StaticPeriods, BelowThreshold])
def test_mistakes_in_a_feature_set_are_explained(feature, changes, error, match):
    algorithm = feature(**{"body_parts": ["Head"], **STATIC, **changes})
    feature_set = MotionFeatureSet([("head_vel", algorithm)])
    with pytest.raises(error, match=rf"^Feature 'head_vel': .*{match}"):
        feature_set.extract(make_motion(), **RUN)
    assert get_results(feature_set) == {}


def test_flexion_requires_an_existing_axis():
    with pytest.raises(ValueError, match="does not have the axis 'norm'"):
        Flexion(body_parts=["jL5S1"], **ANGLE).extract(make_motion(), **RUN)
