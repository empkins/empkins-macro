"""``MotionFeatureExtractor`` orchestrates the existing feature functions without changing their results."""

import importlib.util
import inspect
from copy import deepcopy
from pathlib import Path
from typing import get_args
from unittest.mock import patch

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
from empkins_macro.feature_extraction import _utils
from empkins_macro.feature_extraction._registry import GENERIC_FEATURES, calculate_generic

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


def _direct(module, feature_type, data, feature_dict, system="xsens", sampling_rate=None):
    """Assemble the expected result by calling the feature functions directly, in dictionary order."""
    frames = []
    for name, params in deepcopy(feature_dict).items():
        for entry in [params] if isinstance(params, dict) else params:
            if sampling_rate is not None and "sampling_rate" in inspect.signature(getattr(module, name)).parameters:
                entry.setdefault("sampling_rate", sampling_rate)
            frames.append(getattr(module, name)(data=data, system=system, **entry))
    return pd.concat({feature_type: pd.concat(frames)}, names=["feature_type"]).sort_index()


def _assert_identical(actual, expected):
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("feature", generic.__all__)
def test_every_generic_feature_is_identical_to_direct_call(feature, motion):
    config = {feature: {"data_format": "mvnx_segment", "param_dict": {"pos": ["Pelvis"]}}}
    original = motion.copy(deep=True)
    expected = _direct(generic, "generic", motion, config)
    result = MotionFeatureExtractor(feature_dict=config).extract(motion, system="xsens")
    _assert_identical(result.features_, expected)
    pd.testing.assert_frame_equal(motion, original, check_exact=True)


def test_generic_parity_multiple_features(motion):
    original = motion.copy(deep=True)
    expected = _direct(generic, "generic", motion, GENERIC_CONFIG)
    result = MotionFeatureExtractor(feature_dict=GENERIC_CONFIG).extract(motion, system="xsens").features_
    _assert_identical(result, expected)
    _assert_identical(extract_generic_features(motion, deepcopy(GENERIC_CONFIG), "xsens"), expected)
    pd.testing.assert_frame_equal(motion, original, check_exact=True)


EXPERT_CONFIG = {
    "euclidean_distance": {"body_part": ["a", "b"]},  # sampling_rate injected
    "below_threshold": {  # injected, parameters set explicitly
        "body_part": "a",
        "data_format": "calc",
        "channel": "vel",
        "axis": "norm",
        "threshold": 0.1,
    },
    "flexion": {"body_part": ["a"], "data_format": "global_pose", "channel": "pos_global", "axis": "norm"},
    "range_of_motion": {"body_part": "a"},  # no sampling_rate parameter
    "static_periods": [
        {"body_part": "a", "sampling_rate": 10, "window_sec": 1},  # sampling_rate in the parameter dict
        {"body_part": ["a", "b"]},  # injected
    ],
}


@pytest.fixture
def expert_multi_data():
    rng = np.random.default_rng(3)
    n = 100
    index = pd.Index(np.arange(n) / 10, name="t")
    cols = [("calc", p, "vel", ax) for p in "ab" for ax in "xyz"]
    cols += [("global_pose", p, "pos_global", ax) for p in "ab" for ax in ["x", "y", "z", "norm"]]
    names = ["data_format", "body_part", "channel", "axis"]
    df = pd.DataFrame(
        rng.normal(size=(n, len(cols))), index=index, columns=pd.MultiIndex.from_tuples(cols, names=names)
    )
    df.loc[20:50, [("calc", "a", "vel", ax) for ax in "xyz"]] = 0.0
    df.loc[:, ("global_pose", "b", "pos_global", "x")] += np.linspace(0, 100, n)
    return df.sort_index(axis=1)


def test_expert_parity_multiple_features(expert_multi_data):
    data = expert_multi_data
    original = data.copy(deep=True)
    expected = _direct(expert, "expert", data, EXPERT_CONFIG, sampling_rate=10)
    config = deepcopy(EXPERT_CONFIG)
    result = MotionFeatureExtractor(feature_dict=config, feature_type="expert")
    result = result.extract(data, system="xsens", sampling_rate_hz=10).features_
    _assert_identical(result, expected)
    assert config == EXPERT_CONFIG
    wrapper = extract_expert_features(data, deepcopy(EXPERT_CONFIG), "xsens", sampling_rate=10)
    _assert_identical(wrapper, expected)
    pd.testing.assert_frame_equal(data, original, check_exact=True)


def test_expert_missing_sampling_rate_raises(expert_multi_data):
    algo = MotionFeatureExtractor(feature_dict={"euclidean_distance": {"body_part": ["a", "b"]}}, feature_type="expert")
    with pytest.raises(TypeError, match="sampling_rate"):
        algo.extract(expert_multi_data, system="xsens")


def test_datetime_index_input_is_unchanged_and_converted_internally(motion):
    motion.index = pd.date_range("2026-01-01", periods=len(motion), freq="20ms", name="t")
    original = motion.copy(deep=True)
    config = {"mean": GENERIC_CONFIG["mean"][0]}
    result = MotionFeatureExtractor(feature_dict=config).extract(motion, system="xsens").features_
    pd.testing.assert_frame_equal(motion, original, check_exact=True)
    assert isinstance(motion.index, pd.DatetimeIndex)
    seconds = motion.copy(deep=False)
    seconds.index = pd.Index(np.arange(len(motion)) * 0.02, name="t")
    _assert_identical(result, _direct(generic, "generic", seconds, config))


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
        algo.extract(expert_data, system="xsens", sampling_rate_hz=10)
    assert seen["sampling_rate"] == 10
    assert "sampling_rate" not in config["below_threshold"]  # constructor parameter untouched


def test_sampling_rate_conflict_and_missing(expert_data):
    config = {"below_threshold": {"body_part": "a", "threshold": BELOW_THRESHOLD, "sampling_rate": 20}}
    algo = MotionFeatureExtractor(feature_dict=config, feature_type="expert")
    with pytest.raises(ValueError, match="Conflicting sampling rates"):
        algo.extract(expert_data, system="xsens", sampling_rate_hz=10)
    assert get_results(algo) == {}
    config = {"below_threshold": {"body_part": "a", "threshold": BELOW_THRESHOLD}}
    with pytest.raises(TypeError, match="sampling_rate"):
        MotionFeatureExtractor(feature_dict=config, feature_type="expert").extract(expert_data, system="xsens")


def test_sampling_rate_is_ignored_by_generic_features(motion):
    algo = MotionFeatureExtractor(feature_dict=GENERIC_CONFIG)
    a = algo.extract(motion, system="xsens", sampling_rate_hz=60).features_.copy()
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


def test_wrappers_raise_value_error_for_unknown_system_and_feature(motion):
    with pytest.raises(ValueError, match="Unknown motion capture system"):
        extract_generic_features(motion, deepcopy(GENERIC_CONFIG), "vicon")
    with pytest.raises(ValueError, match="Unknown expert feature"):
        extract_expert_features(motion, {"nope": {}}, "xsens", sampling_rate=10)
    with pytest.raises(ValueError, match="Unknown generic feature"):
        extract_generic_features(motion, {"nope": {}}, "xsens")


# --- central feature registry -----------------------------------------------------------------------------------

# The reference was generated on macOS/arm64, where it matches the pre-registry code bit for bit. Summation and FFT
# kernels differ in the last bits between platforms (e.g. Linux CI), so the stored reference is compared with a
# tolerance far below any real change; exact equality is asserted against direct calls in the parity tests above.
RTOL = 1e-9  # skew/variance of the FFT cancel strongly: relative deviations of ~3e-12 occur on Linux
ATOL = 1e-12
DATA_DIR = Path(__file__).parent / "data"
REFERENCE_CONFIGS = {
    "single": {"data_format": "mvnx_segment", "param_dict": {"pos": ["Pelvis"]}},
    "ordered_groups": {"data_format": "mvnx_segment", "param_dict": {"vel": ["Head", "Pelvis"], "pos": ["Head"]}},
    "joined_group": {"data_format": "mvnx_segment", "param_dict": {"vel": [["Pelvis", "Head"], "Head"]}},
}


def _reference_generator():
    spec = importlib.util.spec_from_file_location("make_generic_reference", DATA_DIR / "make_generic_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_motion_fixture_is_the_one_the_reference_was_generated_with(motion):
    pd.testing.assert_frame_equal(motion, _reference_generator().make_motion(), check_exact=True)


def _reference():
    """Output of the public generic functions before the registry existed, see ``tests/data``."""
    path = DATA_DIR / "generic_reference.csv"
    return pd.read_csv(path, float_precision="round_trip", index_col=list(range(7)))


@pytest.mark.parametrize("feature", generic.__all__)
def test_generic_output_is_bit_identical_to_pre_registry_reference(feature, motion):
    reference = _reference().loc[feature]
    for config_name, config in REFERENCE_CONFIGS.items():
        expected = reference.loc[config_name]
        public = getattr(generic, feature)(data=motion, system="xsens", **config)
        extracted = MotionFeatureExtractor(feature_dict={feature: config}).extract(motion, system="xsens").features_
        pd.testing.assert_frame_equal(public, expected, rtol=RTOL, atol=ATOL, check_dtype=False)
        pd.testing.assert_series_equal(
            public.dtypes, _direct(generic, "generic", motion, {feature: config}).dtypes, check_exact=True
        )
        pd.testing.assert_frame_equal(
            extracted.droplevel("feature_type").sort_index(),
            expected.sort_index(),
            rtol=RTOL,
            atol=0,
            check_dtype=False,
        )


def test_registry_covers_exactly_the_public_generic_features():
    assert sorted(GENERIC_FEATURES) == sorted(generic.__all__)


def test_calculate_generic_unknown_feature_raises_value_error(motion):
    with pytest.raises(ValueError, match="Unknown generic feature: 'nope'"):
        calculate_generic("nope", motion, "mvnx_segment", {"pos": ["Pelvis"]}, system="xsens")


@pytest.mark.parametrize(
    "param_dict", [{"pos": ["Nobody"]}, {"no_channel": ["Pelvis"]}], ids=["unknown_body_part", "unknown_channel"]
)
def test_unknown_group_selection_raises_value_error(motion, param_dict):
    config = {"mean": {"data_format": "mvnx_segment", "param_dict": param_dict}}
    with pytest.raises(ValueError, match="expected to have the following columns"):
        MotionFeatureExtractor(feature_dict=config).extract(motion, system="xsens")
    with pytest.raises(ValueError, match="expected to have the following columns"):
        generic.mean(motion, "mvnx_segment", param_dict, system="xsens")


def test_unknown_data_format_raises_value_error(motion):
    config = {"mean": {"data_format": "nope", "param_dict": {"pos": ["Pelvis"]}}}
    with pytest.raises(ValueError, match="nope"):
        MotionFeatureExtractor(feature_dict=config).extract(motion, system="xsens")


def test_selection_is_validated_once_per_run_for_identical_parameters(motion):
    params = {"data_format": "mvnx_segment", "param_dict": {"pos": ["Pelvis", "Head"]}}
    other = {"data_format": "mvnx_segment", "param_dict": {"vel": ["Head"]}}
    with patch.object(_utils, "_sanitize_multicolumn_input", wraps=_utils._sanitize_multicolumn_input) as select:
        MotionFeatureExtractor(feature_dict={"mean": params, "std": params, "max_val": params}).extract(
            motion, system="xsens"
        )
        assert select.call_count == 1
        MotionFeatureExtractor(feature_dict={"mean": [params, other], "std": [other, params]}).extract(
            motion, system="xsens"
        )
        assert select.call_count == 1 + 2  # one per distinct parameter set, a new run starts with an empty cache


def test_cached_selection_does_not_change_order_of_output_rows(motion):
    """Rows follow the order of ``param_dict`` (channels, then groups), with and without the shared cache."""
    params = {"data_format": "mvnx_segment", "param_dict": {"vel": ["Head", "Pelvis"], "pos": ["Pelvis", "Head"]}}
    expected = pd.concat(
        [generic.mean(motion, system="xsens", **params), generic.std(motion, system="xsens", **params)]
    )
    result = MotionFeatureExtractor(feature_dict={"mean": params, "std": params}).extract(motion, system="xsens")
    cache = {}
    unsorted = pd.concat(
        [calculate_generic(name, motion, system="xsens", selection_cache=cache, **params) for name in ("mean", "std")]
    )
    pd.testing.assert_frame_equal(unsorted, expected, check_exact=True)
    pd.testing.assert_frame_equal(
        result.features_, _direct(generic, "generic", motion, {"mean": params, "std": params})
    )
    first_block = unsorted.index.droplevel(["type", "metric", "axis"]).unique().tolist()[:4]
    assert first_block == [("Head", "vel"), ("Pelvis", "vel"), ("Pelvis", "pos"), ("Head", "pos")]
