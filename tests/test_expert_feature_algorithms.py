"""The expert features as tpcp algorithms: identical values, tpcp contract, and combination in a feature set."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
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

from ._expert_cases import CASES, DATA, SAMPLING_RATE, function_kwargs, make_motion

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
        return StaticPeriods(body_part=HANDS, **STATIC).extract(make_motion(), **RUN)


class TestBelowThreshold(_FeatureContract):
    __test__ = True
    ALGORITHM_CLASS = BelowThreshold

    @pytest.fixture
    def after_action_instance(self):
        return BelowThreshold(body_part=HANDS, **STATIC).extract(make_motion(), **RUN)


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
        return AbsoluteMovement(body_part=HANDS).extract(make_motion(), **RUN)


class TestMotionFeatureSet(_FeatureContract):
    __test__ = True
    ALGORITHM_CLASS = MotionFeatureSet

    @pytest.fixture
    def after_action_instance(self):
        return _feature_set().extract(make_motion(), **RUN)


# --- behavior of the single features ------------------------------------------------------------------------------


def test_periods_are_available_and_consistent_with_the_features():
    feature = StaticPeriods(body_part=HANDS, **STATIC).extract(make_motion(), **RUN)
    assert list(feature.periods_.columns) == ["start", "end"]
    duration = feature.periods_["end"] - feature.periods_["start"]
    ratio = feature.features_.xs("ratio_percent", level="metric")["data"].item()
    assert ratio == pytest.approx(100 * duration.sum() / 10)
    assert feature.periods_["end"].iloc[-1] == pytest.approx(10.0)  # the last rest phase reaches the last sample


def test_distance_is_available():
    feature = _algorithm(*CASES["euclid"][1:]).extract(make_motion(), **RUN)
    assert len(feature.distance_) == len(make_motion())
    assert feature.features_.xs("mean", level="metric")["data"].item() == pytest.approx(
        feature.distance_["data"].mean()
    )


@pytest.mark.parametrize("feature", [StaticPeriods, BelowThreshold, EuclideanDistance])
@pytest.mark.parametrize("rate", [None, 0, -1, np.nan])
def test_event_features_require_a_valid_sampling_rate(feature, rate):
    params = {"data_format": "mvnx_segment", "channel": "pos" if feature is EuclideanDistance else "vel"}
    algorithm = feature(body_part=HANDS, **params)
    with pytest.raises(ValueError):  # noqa: PT011
        algorithm.extract(make_motion(), system="xsens", sampling_rate_hz=rate)
    assert get_results(algorithm) == {}


def test_failed_run_leaves_no_results_of_an_earlier_run():
    feature = StaticPeriods(body_part=HANDS, **STATIC).extract(make_motion(), **RUN)
    assert get_results(feature)
    feature.set_params(overlap_fraction=50)
    with pytest.raises(ValueError, match="overlap_fraction"):
        feature.extract(make_motion(), **RUN)
    assert get_results(feature) == {}


@pytest.mark.parametrize("params", [{"window_sec": 0}, {"overlap_fraction": 1}, {"overlap_fraction": -0.1}])
def test_static_periods_rejects_invalid_windows(params):
    feature = StaticPeriods(body_part="Head", **STATIC, **params)  # no validation in the constructor
    with pytest.raises(ValueError, match=next(iter(params))):
        feature.extract(make_motion(), **RUN)


@pytest.mark.parametrize("feature", [Flexion, RangeOfMotion])
def test_joint_features_require_exactly_one_body_part(feature):
    with pytest.raises(ValueError, match="Exactly one body part"):
        feature(body_part=["jL5S1", "jT1C7"], data_format="mvnx_joint", channel="ang").extract(make_motion(), **RUN)


def test_absolute_movement_rejects_unsupported_system():
    with pytest.raises(ValueError, match="supports the systems"):
        AbsoluteMovement(body_part="Head").extract(make_motion(), system="mediapipe")


def test_input_is_validated():
    feature = AbsoluteMovement(body_part="Head")
    with pytest.raises(ValueError, match="Unknown motion capture system"):
        feature.extract(make_motion(), system="nope")
    with pytest.raises(TypeError, match="DataFrame"):
        feature.extract(make_motion().to_numpy(), system="xsens")


# --- feature functions --------------------------------------------------------------------------------------------


def test_misspelled_parameters_fail_in_the_algorithm_and_warn_in_the_function():
    params = {"body_part": HANDS, "data_format": "mvnx_segment", "channel": "pos"}
    with pytest.raises(TypeError, match="distance_threshold"):
        EuclideanDistance(**params, distance_threshold=0.4)
    with pytest.warns(UserWarning, match="distance_threshold") as record:
        expert.euclidean_distance(make_motion(), sampling_rate=SAMPLING_RATE, **params, distance_threshold=0.4)
    assert record[0].filename == __file__
    config = {"euclidean_distance": {**params, "distance_threshold": 0.4}}
    with pytest.warns(UserWarning, match="distance_threshold") as record:
        extract_expert_features(make_motion(), config, "xsens", sampling_rate=SAMPLING_RATE)
    assert record[0].filename == __file__


def test_sampling_rate_mismatch_warning_points_to_the_caller():
    with pytest.warns(UserWarning, match="sample spacing") as record:
        StaticPeriods(body_part="Head", **STATIC).extract(make_motion(), system="xsens", sampling_rate_hz=100)
    assert record[0].filename == __file__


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
            ("static_hands", StaticPeriods(body_part=HANDS, **STATIC)),
            ("below_head", BelowThreshold(body_part="Head", **STATIC)),
        ]
    )


def test_feature_set_combines_generic_and_expert_features():
    motion = make_motion()
    feature_set = _feature_set()
    params = {name: algorithm.get_params() for name, algorithm in feature_set.features}
    result = feature_set.extract(motion, **RUN)
    assert set(result.features_.index.get_level_values("feature_type")) == {"generic", "expert"}
    assert len(result.features_) == 3 + 5 + 5
    single = StaticPeriods(body_part=HANDS, **STATIC).extract(motion, **RUN)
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
    static = StaticPeriods(body_part="Head", **STATIC)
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
