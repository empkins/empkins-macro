"""``MotionFeatureExtractor`` orchestrates the existing feature functions without changing their results."""

import inspect
from unittest.mock import patch
from copy import deepcopy
from typing import get_args

import numpy as np
import pandas as pd
import pytest
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM
from tpcp import get_results

from empkins_macro.feature_extraction import (
    MotionFeatureExtractor,
    extract_expert_features,
    extract_generic_features,
    generic,
)
from empkins_macro.feature_extraction import body_posture_expert as expert

from ._threshold_cases import BELOW_CASES, BELOW_THRESHOLD, make_below_data

GENERIC_CONFIG = {
    "mean": [
        {"data_format": "mvnx_segment", "param_dict": {"pos": ["Pelvis"]}},
        {"data_format": "mvnx_segment", "param_dict": {"vel": ["Head"]}},
    ],
    "std": {"data_format": "mvnx_segment", "param_dict": {"vel": ["Head"]}},
}


@pytest.fixture
def motion():
    columns = pd.MultiIndex.from_product(
        [["mvnx_segment"], ["Pelvis", "Head"], ["pos", "vel"], list("xyz")],
        names=["data_format", "body_part", "channel", "axis"],
    )
    values = np.random.default_rng(4).normal(size=(64, len(columns)))
    return pd.DataFrame(values, columns=columns, index=pd.Index(np.arange(64) / 60, name="t"))


@pytest.fixture
def expert_data():
    return make_below_data(BELOW_CASES["multi_overlapping"])


@pytest.mark.parametrize("feature", generic.__all__)
def test_every_generic_feature_matches_direct_call(feature, motion):
    params = {"data_format": "mvnx_segment", "param_dict": {"pos": ["Pelvis"]}}
    expected = getattr(generic, feature)(motion.copy(), system="xsens", **deepcopy(params))
    expected = pd.concat({"generic": expected}, names=["feature_type"]).sort_index()
    result = MotionFeatureExtractor(feature_dict={feature: params}).extract(motion, system="xsens")
    pd.testing.assert_frame_equal(result.features_, expected)


def test_generic_parity_with_extract_generic_features(motion):
    expected = extract_generic_features(motion.copy(), deepcopy(GENERIC_CONFIG), "xsens")
    result = MotionFeatureExtractor(feature_dict=GENERIC_CONFIG).extract(motion, system="xsens").features_
    pd.testing.assert_frame_equal(result, expected)


def test_expert_parity_with_direct_function_calls(expert_data):
    config = {
        "below_threshold": [{"body_part": "a", "threshold": BELOW_THRESHOLD}, {"body_part": ["a", "b"]}],
    }
    expected = []
    for params in config["below_threshold"]:
        expected.append(expert.below_threshold(data=expert_data.copy(), system="xsens", sampling_rate=10, **params))
    expected = pd.concat({"expert": pd.concat(expected)}, names=["feature_type"]).sort_index()

    sub = {"below_threshold": config["below_threshold"]}
    original = deepcopy(sub)
    result = MotionFeatureExtractor(feature_dict=sub, feature_type="expert")
    result = result.extract(expert_data, system="xsens", sampling_rate=10).features_
    pd.testing.assert_frame_equal(result, expected)
    wrapper = extract_expert_features(expert_data.copy(), deepcopy(sub), "xsens", sampling_rate=10)
    pd.testing.assert_frame_equal(wrapper, expected)
    assert sub == original


@pytest.mark.parametrize("system", get_args(MOTION_CAPTURE_SYSTEM))
def test_all_systems_of_motion_capture_system_are_accepted(system, motion):
    algo = MotionFeatureExtractor(feature_dict={"mean": GENERIC_CONFIG["mean"][0]})
    assert algo.extract(motion, system=system) is algo
    assert not algo.features_.empty


def test_mediapipe_is_among_the_systems():
    assert "mediapipe" in get_args(MOTION_CAPTURE_SYSTEM)


def test_unknown_system_is_rejected(motion):
    algo = MotionFeatureExtractor(feature_dict=GENERIC_CONFIG)
    with pytest.raises(ValueError, match="Unknown motion capture system"):
        algo.extract(motion, system="vicon")
    assert get_results(algo) == {}


def test_sampling_rate_is_passed_through(expert_data):
    seen = {}
    real = expert.below_threshold

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    spy.__signature__ = inspect.signature(real)
    config = {"below_threshold": {"body_part": "a", "threshold": BELOW_THRESHOLD}}
    algo = MotionFeatureExtractor(feature_dict=config, feature_type="expert")
    with patch.object(expert, "below_threshold", spy):
        algo.extract(expert_data, system="xsens", sampling_rate=10)
    assert seen["sampling_rate"] == 10
    assert "sampling_rate" not in config["below_threshold"]  # constructor parameter untouched


def test_sampling_rate_conflict_and_missing(expert_data):
    config = {"below_threshold": {"body_part": "a", "threshold": BELOW_THRESHOLD, "sampling_rate": 20}}
    algo = MotionFeatureExtractor(feature_dict=config, feature_type="expert")
    with pytest.raises(ValueError, match="Conflicting sampling rates"):
        algo.extract(expert_data, system="xsens", sampling_rate=10)
    assert get_results(algo) == {}
    config = {"below_threshold": {"body_part": "a", "threshold": BELOW_THRESHOLD}}
    with pytest.raises(TypeError, match="sampling_rate"):
        MotionFeatureExtractor(feature_dict=config, feature_type="expert").extract(expert_data, system="xsens")


def test_sampling_rate_is_ignored_by_generic_features(motion):
    algo = MotionFeatureExtractor(feature_dict=GENERIC_CONFIG)
    a = algo.extract(motion, system="xsens", sampling_rate=60).features_.copy()
    pd.testing.assert_frame_equal(a, algo.extract(motion, system="xsens").features_)


def test_state_clone_and_rerun_contract(motion):
    motion.index = pd.date_range("2026-01-01", periods=len(motion), freq="20ms", name="t")
    original = motion.copy(deep=True)
    original_config = deepcopy(GENERIC_CONFIG)
    algo = MotionFeatureExtractor(feature_dict=GENERIC_CONFIG)
    assert get_results(algo) == {}
    assert algo.extract(motion, system="xsens") is algo
    first = algo.features_.copy()
    algo.extract(motion, system="xsens")
    pd.testing.assert_frame_equal(first, algo.features_)
    pd.testing.assert_frame_equal(original, motion)  # data (incl. DatetimeIndex) untouched
    assert GENERIC_CONFIG == original_config  # constructor parameter untouched
    assert algo.get_params() == {"feature_dict": GENERIC_CONFIG, "feature_type": "generic"}

    clone = algo.clone()
    assert get_results(clone) == {}
    assert clone.get_params() == algo.get_params()
    clone.set_params(feature_dict={"unknown": {}})
    with pytest.raises(ValueError, match="Unknown"):
        clone.extract(motion, system="xsens")
    assert get_results(clone) == {}

    # a failed run removes the result of the previous successful run
    assert hasattr(algo, "features_")
    algo.set_params(feature_dict={})
    with pytest.raises(ValueError, match="nonempty"):
        algo.extract(motion, system="xsens")
    assert get_results(algo) == {}


def test_invalid_inputs(motion):
    with pytest.raises(TypeError, match="DataFrame"):
        MotionFeatureExtractor(feature_dict=GENERIC_CONFIG).extract(motion.to_numpy(), system="xsens")
    with pytest.raises(ValueError, match="feature_type"):
        MotionFeatureExtractor(feature_dict=GENERIC_CONFIG, feature_type="gait").extract(motion, system="xsens")
    with pytest.raises(ValueError, match="Unknown expert feature"):
        MotionFeatureExtractor(feature_dict=GENERIC_CONFIG, feature_type="expert").extract(motion, system="xsens")


def test_wrappers_do_not_modify_input(motion):
    motion.index = pd.date_range("2026-01-01", periods=len(motion), freq="20ms", name="t")
    original = motion.copy(deep=True)
    config = deepcopy(GENERIC_CONFIG)
    extract_generic_features(motion, config, "xsens")
    pd.testing.assert_frame_equal(original, motion)
    assert config == GENERIC_CONFIG
