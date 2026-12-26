"""``GenericFeatures``: identical values to the reference, tpcp contract, errors, and use in a feature set."""

import importlib.util
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd
import pytest
from biopsykit.utils.exceptions import ValidationError
from empkins_io.sensors.motion_capture.motion_capture_systems import MOTION_CAPTURE_SYSTEM
from tpcp import get_results
from tpcp.testing import TestAlgorithmMixin

from empkins_macro.feature_extraction import GenericFeatures, MotionFeatureSet
from empkins_macro.feature_extraction._registry import GENERIC_FEATURES, calculate_generic
from empkins_macro.feature_extraction.body_posture_expert import StaticPeriods

from ._expert_cases import make_datetime_motion, make_motion

DATA_DIR = Path(__file__).parent / "data"
LEVELS = ["feature_type", "body_part", "channel", "type", "metric", "axis"]
HANDS = ["LeftHand", "RightHand"]
PARAMS = {
    "features": ["mean_norm", "std_norm", "fft_aggregated"],
    "data_format": "mvnx_segment",
    "channels": ["vel", "pos"],
    "body_parts": ["Pelvis", "Head", HANDS],
}
# configurations of the reference; body parts that differ between channels need one instance per channel
REFERENCE_CONFIGS = {
    "single": [(["pos"], ["Pelvis"])],
    "ordered_groups": [(["vel"], ["Head", "Pelvis"]), (["pos"], ["Head"])],
    "joined_group": [(["vel"], [["Pelvis", "Head"], "Head"])],
}


def _generic(**changes) -> GenericFeatures:
    return GenericFeatures(**{**PARAMS, **changes})


# --- values and format --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reference():
    return pd.read_csv(DATA_DIR / "generic_reference.csv", float_precision="round_trip", index_col=list(range(7)))


@pytest.fixture(scope="module")
def reference_motion():
    spec = importlib.util.spec_from_file_location("make_generic_reference", DATA_DIR / "make_generic_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_motion()


@pytest.mark.parametrize("config", list(REFERENCE_CONFIGS))
@pytest.mark.parametrize("feature", list(GENERIC_FEATURES))
def test_values_match_reference(feature, config, reference, reference_motion):
    results = [
        GenericFeatures([feature], data_format="mvnx_segment", channels=channels, body_parts=body_parts)
        .extract(reference_motion, system="xsens")
        .features_.xs("generic", level="feature_type")
        for channels, body_parts in REFERENCE_CONFIGS[config]
    ]
    expected = reference.loc[(feature, config)].sort_index()
    # tolerance: the reference was generated on macOS, other platforms differ in the last bits
    pd.testing.assert_frame_equal(pd.concat(results).sort_index(), expected, rtol=1e-9, atol=1e-12, check_dtype=False)


def test_every_feature_is_part_of_the_reference_and_documented(reference):
    assert sorted(reference.index.unique("configured_feature")) == sorted(GENERIC_FEATURES)
    table = GenericFeatures.__doc__.split("Description\n")[1]
    documented = {}
    for line in table.splitlines():
        if line.strip().startswith("``"):
            name, label, description = line.split(maxsplit=2)
            assert description
            documented[name.strip("`")] = label.strip("`").removesuffix("_<aggregate>")
    assert documented == {name: spec.label for name, spec in GENERIC_FEATURES.items()}


def test_format_and_order():
    motion = make_motion()
    original = motion.copy(deep=True)
    result = _generic().extract(motion, system="xsens").features_
    single = [_generic(features=[name]).extract(motion, system="xsens").features_ for name in PARAMS["features"]]
    pd.testing.assert_frame_equal(result, pd.concat(single).sort_index(), check_exact=True)
    assert result.index.names == LEVELS
    assert list(result.columns) == ["data"]
    assert set(result.index.unique("body_part")) == {"Pelvis", "Head", "LeftHand_RightHand"}
    assert len(result) == (1 + 1 + 4 * 3) * 2 * 3  # labels per feature, channels, body parts
    pd.testing.assert_frame_equal(motion, original, check_exact=True)


def test_calculate_generic_keeps_the_order_of_the_groups():
    parts = ["Pelvis", "Head"]
    groups = {("Head", "vel"): ["Head"], ("Pelvis_Head", "vel"): parts, ("Pelvis", "pos"): ["Pelvis"]}
    result = calculate_generic("mean", make_motion(), "mvnx_segment", groups)
    assert result.index.names == LEVELS[1:]
    assert result.index.droplevel(["type", "metric", "axis"]).unique().tolist() == list(groups)
    values = result["data"].droplevel(["channel", "type", "metric"])
    single = calculate_generic("mean", make_motion(), "mvnx_segment", {(part, "vel"): [part] for part in parts})
    single = single["data"].droplevel(["channel", "type", "metric"])
    np.testing.assert_allclose(values["Pelvis_Head"], (single["Pelvis"] + single["Head"]) / 2, rtol=1e-12)


def test_calculate_generic_rejects_unknown_features():
    with pytest.raises(ValueError, match="Unknown generic feature: 'nope'"):
        calculate_generic("nope", make_motion(), "mvnx_segment", {("Head", "vel"): ["Head"]})


def test_tuples_give_the_same_result_as_lists():
    motion = make_motion()
    tuples = _generic(features=("mean",), channels=("vel",), body_parts=("Head", tuple(HANDS), ("Pelvis",)))
    lists = _generic(features=["mean"], channels=["vel"], body_parts=["Head", HANDS, "Pelvis"])
    pd.testing.assert_frame_equal(
        tuples.extract(motion, system="xsens").features_, lists.extract(motion, system="xsens").features_
    )


def test_datetime_index_and_sampling_rate_do_not_change_the_values():
    motion = make_datetime_motion()
    original = motion.copy(deep=True)
    result = _generic().extract(motion, system="xsens", sampling_rate_hz=60).features_
    pd.testing.assert_frame_equal(result, _generic().extract(make_motion(), system="xsens").features_)
    pd.testing.assert_frame_equal(motion, original, check_exact=True)


# --- tpcp contract ------------------------------------------------------------------------------------------------


class TestGenericFeatures(TestAlgorithmMixin):
    __test__ = True
    ALGORITHM_CLASS = GenericFeatures
    ONLY_DEFAULT_PARAMS = False

    @pytest.fixture
    def after_action_instance(self):
        return _generic().extract(make_motion(), system="xsens", sampling_rate_hz=60)

    def test_passes_safe_action_checks(self, after_action_instance):
        # tpcp 2.x passes the instance twice if the action is already decorated with make_action_safe (fixed in 3.0).
        # The decorated action runs the same checks itself.
        after_action_instance.extract(after_action_instance.data, system="xsens")


def test_action_stores_its_arguments():
    motion = make_motion()
    generic = _generic()
    assert generic.extract(motion, system="xsens", sampling_rate_hz=60) is generic
    assert generic.data is motion
    assert (generic.system, generic.sampling_rate_hz) == ("xsens", 60)


def test_clone_and_set_params():
    generic = _generic().extract(make_motion(), system="xsens")
    clone = generic.clone().set_params(features=["max_val"], body_parts=["Head"])
    assert get_results(clone) == {}
    result = clone.extract(make_motion(), system="xsens").features_
    assert set(result.index.unique("metric")) == {"max_val"}
    assert set(result.index.unique("body_part")) == {"Head"}
    assert generic.get_params() == PARAMS


def test_second_run_gives_the_same_result():
    generic = _generic()
    first = generic.extract(make_motion(), system="xsens").features_
    pd.testing.assert_frame_equal(generic.extract(make_motion(), system="xsens").features_, first, check_exact=True)
    assert generic.get_params() == PARAMS


def test_failed_run_leaves_no_results_of_an_earlier_run():
    generic = _generic().extract(make_motion(), system="xsens")
    assert get_results(generic)
    with pytest.raises(ValueError, match="nope"):
        generic.set_params(features=["nope"]).extract(make_motion(), system="xsens")
    assert get_results(generic) == {}


@pytest.mark.parametrize("system", get_args(MOTION_CAPTURE_SYSTEM))
def test_all_motion_capture_systems_are_accepted(system):
    generic = _generic(body_parts=["Head"]).extract(make_motion(), system=system)
    assert not generic.features_.empty


# --- errors -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("parameter", ["features", "channels", "body_parts"])
def test_list_parameters_are_validated(parameter):
    name = PARAMS[parameter][0]
    for value, error, match in [
        (name, TypeError, f"{parameter} must be a list"),
        (None, TypeError, f"{parameter} must be a list"),
        ([], ValueError, f"{parameter} must not be empty"),
        ([name, name], ValueError, rf"{parameter} contains \['{name}'\] more than once"),
        ([1], TypeError, parameter),
    ]:
        generic = _generic(**{parameter: value})  # no validation in the constructor
        with pytest.raises(error, match=match):
            generic.extract(make_motion(), system="xsens")


def test_unknown_feature_names_are_listed_with_the_available_ones():
    with pytest.raises(ValueError, match=r"\['average', 'nope'\]. Available: \['abs_energy'.*'zero_crossings'\]"):
        _generic(features=["average", "mean", "nope"]).extract(make_motion(), system="xsens")


def test_input_is_validated():
    with pytest.raises(ValueError, match="Unknown motion capture system"):
        _generic().extract(make_motion(), system="nope")
    with pytest.raises(TypeError, match="DataFrame"):
        _generic().extract(make_motion().to_numpy(), system="xsens")


@pytest.mark.parametrize("changes", [{"data_format": "nope"}, {"channels": ["nope"]}, {"body_parts": ["nope"]}])
def test_selection_that_is_missing_in_the_data(changes):
    with pytest.raises(ValidationError, match="nope"):
        _generic(**changes).extract(make_motion(), system="xsens")


@pytest.mark.parametrize("body_parts", [["Pelvis", "Head"], [["Pelvis", "Head"]]], ids=["separate", "group"])
def test_body_part_without_one_of_the_channels(body_parts):
    """Without the error, the group would silently be the mean of the pelvis only."""
    motion = make_motion().drop(columns=("mvnx_segment", "Head", "vel"))
    with pytest.raises(ValueError, match=r"'mvnx_segment' does not contain .* \[\('Head', 'vel'\)\]"):
        _generic(body_parts=body_parts).extract(motion, system="xsens")


def test_channel_of_another_data_format():
    with pytest.raises(ValueError, match=r"'mvnx_segment' does not contain .* \[\('Head', 'ang'\)\]"):
        _generic(channels=["ang"], body_parts=["Head"]).extract(make_motion(), system="xsens")


@pytest.mark.parametrize(
    "features",
    [["fft_aggregated", "fft_aggregated_nan_safe"], ["fft_aggregated_norm_nan_safe", "fft_aggregated_norm"]],
)
def test_features_with_the_same_labels_are_rejected(features):
    with pytest.raises(ValueError, match=f"'{features[0]}' and '{features[1]}' have the same labels"):
        _generic(features=features).extract(make_motion(), system="xsens")


def test_all_other_features_can_be_combined():
    features = [name for name in GENERIC_FEATURES if not name.endswith("nan_safe")]
    result = _generic(features=features).extract(make_motion(), system="xsens").features_
    assert result.index.is_unique


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_slices_that_cannot_be_computed_are_reported_and_skipped(capsys):
    motion = make_motion()
    motion[[column for column in motion.columns if column[1] == "Head"]] = np.nan
    params = {"channels": ["vel"], "body_parts": ["Head", "Pelvis"]}

    result = _generic(features=["entropy_norm"], **params).extract(motion, system="xsens").features_
    assert result.index.unique("body_part").tolist() == ["Pelvis"]
    assert "error when computing entropy_norm" in capsys.readouterr().err

    params["body_parts"] = ["Head"]  # one of two features cannot be computed at all
    result = _generic(features=["entropy_norm", "mean_norm"], **params).extract(motion, system="xsens").features_
    assert result.index.unique("metric").tolist() == ["mean"]
    assert "error when computing entropy_norm" in capsys.readouterr().err

    with pytest.raises(ValueError, match=r"None of the features \['entropy_norm'\] could be computed"):
        _generic(features=["entropy_norm"], **params).extract(motion, system="xsens")


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_recording_without_samples():
    with pytest.raises(ValueError, match="None of the features"):
        _generic(features=["mean", "std"]).extract(make_motion().iloc[:0], system="xsens")


# --- feature set --------------------------------------------------------------------------------------------------


def test_use_in_a_feature_set():
    motion = make_motion()
    generic = _generic()
    static = StaticPeriods(body_parts=["Head"], data_format="mvnx_segment", channel="vel")
    feature_set = MotionFeatureSet([("generic", generic), ("static_head", static)])
    result = feature_set.extract(motion, system="xsens", sampling_rate_hz=60).features_
    assert set(result.index.unique("feature_type")) == {"generic", "expert"}
    pd.testing.assert_frame_equal(
        result.xs("generic", drop_level=False), generic.clone().extract(motion, system="xsens").features_
    )
    assert get_results(generic) == {}

    feature_set.set_params(features__generic__features=["max_val"])
    result = feature_set.extract(motion, system="xsens", sampling_rate_hz=60).features_
    assert result.loc["generic"].index.unique("metric").tolist() == ["max_val"]


def test_feature_set_with_different_body_parts_per_channel():
    parts = {"velocity": (["vel"], ["Head", "Pelvis"]), "position": (["pos"], ["Head"])}
    entries = [(name, _generic(channels=channels, body_parts=body)) for name, (channels, body) in parts.items()]
    result = MotionFeatureSet(entries).extract(make_motion(), system="xsens").features_
    combinations = set(result.index.droplevel(["feature_type", "type", "metric", "axis"]))
    assert combinations == {("Head", "vel"), ("Pelvis", "vel"), ("Head", "pos")}
