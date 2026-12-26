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

from empkins_macro.feature_extraction import (
    MotionFeatureExtractor,
    MotionFeatureSet,
    extract_expert_features,
)
from empkins_macro.feature_extraction import body_posture_expert as expert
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
    function_kwargs,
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
    """Algorithm with the settings of a feature function; labels without effect on the values are dropped."""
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


@pytest.mark.parametrize("case", list(CASES))
def test_function_matches_reference(case, reference):
    data, feature, params = CASES[case]
    result = getattr(expert, feature)(data=DATA[data](), system="xsens", **function_kwargs(feature, params))
    _assert_close(result, reference.xs(case, level="case"))


@pytest.mark.parametrize("case", list(CASES))
def test_algorithm_matches_reference(case, reference):
    data, feature, params = CASES[case]
    motion = DATA[data]()
    original = motion.copy(deep=True)
    result = _algorithm(feature, params).extract(motion, **RUN).features_
    assert set(result.index.get_level_values("feature_type")) == {"expert"}
    assert set(result.index.get_level_values("type")) == {feature}
    expected = reference.xs(case, level="case")
    np.testing.assert_allclose(result["data"], expected["data"], rtol=1e-9, atol=1e-9)
    assert list(result.index.get_level_values("metric")) == list(expected.index.get_level_values("metric"))
    pd.testing.assert_frame_equal(motion, original, check_exact=True)


def test_feature_set_matches_extract_expert_features():
    cases = ["static_multi", "below_single", "euclid", "flexion", "range_of_motion", "absolute_multi"]
    motion = make_motion()
    config = {CASES[c][1]: CASES[c][2] for c in cases}
    expected = extract_expert_features(motion, config, "xsens", sampling_rate=SAMPLING_RATE)
    feature_set = MotionFeatureSet([(c, _algorithm(*CASES[c][1:])) for c in cases])
    pd.testing.assert_frame_equal(feature_set.extract(motion, **RUN).features_, expected, check_exact=True)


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
        (["Unknown", "Head"], KeyError, "Unknown"),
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
        ([HANDS, ["Head", "Unknown"]], KeyError, "Unknown"),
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


# --- feature functions --------------------------------------------------------------------------------------------


def test_misspelled_parameters_fail_in_the_algorithm_and_warn_in_the_function():
    with pytest.raises(TypeError, match="distance_threshold"):
        EuclideanDistance(pairs=[HANDS], **POSITION, distance_threshold=0.4)
    params = {"body_part": HANDS, **POSITION}
    with pytest.warns(UserWarning, match="distance_threshold") as record:
        expert.euclidean_distance(make_motion(), sampling_rate=SAMPLING_RATE, **params, distance_threshold=0.4)
    assert record[0].filename == __file__
    config = {"euclidean_distance": {**params, "distance_threshold": 0.4}}
    with pytest.warns(UserWarning, match="distance_threshold") as record:
        extract_expert_features(make_motion(), config, "xsens", sampling_rate=SAMPLING_RATE)
    assert record[0].filename == __file__


@pytest.mark.parametrize("name", ["static_periods", "below_threshold", "euclidean_distance"])
def test_sampling_rate_mismatch_warns_once_and_points_to_the_caller(name):
    algorithm = ALGORITHMS[name](**SEVERAL[name])
    with pytest.warns(UserWarning, match="sample spacing") as record:
        algorithm.extract(_make_trunk_motion(), system="xsens", sampling_rate_hz=100)
    assert [w.filename for w in record if "sample spacing" in str(w.message)] == [__file__]


def test_functions_treat_body_part_as_one_group():
    """A string, a list with one element, and a tuple are the same; a longer list is one group, ``None`` all parts."""
    motion = _make_trunk_motion()
    for body_part in ("Trunk", "Head"):
        expected = StaticPeriods(body_parts=[body_part], **STATIC).extract(motion, **RUN).features_
        for value in (body_part, [body_part], (body_part,)):
            result = expert.static_periods(motion, value, SAMPLING_RATE, **STATIC)
            pd.testing.assert_frame_equal(result, expected.droplevel("feature_type"), check_exact=True)
    result = expert.static_periods(motion, HANDS, SAMPLING_RATE, **STATIC)
    assert set(result.index.get_level_values("body_part")) == {"LeftHand_RightHand"}
    head = motion.xs("Head", axis=1, level="body_part", drop_level=False)
    parts = get_all_body_parts("xsens")
    total = pd.concat([head.rename(columns={"Head": part}, level="body_part") for part in parts], axis=1)
    result = expert.absolute_movement(total, system="xsens")
    assert set(result.index.get_level_values("body_part")) == {"TotalBody"}
    single = expert.absolute_movement(total, system="xsens", body_part="Head")
    assert result["data"].item() == pytest.approx(len(parts) * single["data"].item())


def test_flexion_function_warns_if_body_parts_are_ignored():
    params = {"data_format": "mvnx_joint", "channel": "ang", "axis": "y"}
    with pytest.warns(UserWarning, match="first body part"):
        result = expert.flexion(make_motion(), ["jL5S1", "jT1C7"], **params)
    pd.testing.assert_frame_equal(result, expert.flexion(make_motion(), ["jL5S1"], **params))


@pytest.mark.parametrize("feature", ["flexion", "range_of_motion"])
def test_joint_functions_accept_a_plain_string(feature):
    """Before, only the first letter was used (as selection in flexion, as label in range_of_motion)."""
    params = {"data_format": "mvnx_joint", "channel": "ang"} | ({"axis": "y"} if feature == "flexion" else {})
    function = getattr(expert, feature)
    result = function(make_motion(), "jL5S1", **params)
    assert set(result.index.get_level_values("body_part")) == {"jL5S1"}
    pd.testing.assert_frame_equal(result, function(make_motion(), ["jL5S1"], **params))


def test_algorithm_classes_are_no_feature_names():
    extractor = MotionFeatureExtractor(feature_dict={"StaticPeriods": {}}, feature_type="expert")
    with pytest.raises(ValueError, match="Unknown expert feature"):
        extractor.extract(make_motion(), system="xsens")


# --- feature set --------------------------------------------------------------------------------------------------


def _feature_set() -> MotionFeatureSet:
    generic = {"mean": {"data_format": "mvnx_segment", "param_dict": {"vel": ["Head"]}}}
    return MotionFeatureSet(
        [
            ("generic", MotionFeatureExtractor(feature_dict=generic)),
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
