"""Configuration files of MotionFeatureSet: YAML dialect, validation, and round trip."""

import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from tpcp import Algorithm

from empkins_macro.feature_extraction import GenericFeatures, MotionFeatureSet, _config
from empkins_macro.feature_extraction import body_posture_expert as expert

from ._expert_cases import SAMPLING_RATE, make_motion


class Dummy(Algorithm):
    """Algorithm with one required parameter."""

    _action_methods = ("extract",)

    def __init__(self, *, body_parts, threshold=0.1, channel="vel", window_sec=None):
        self.body_parts = body_parts
        self.threshold = threshold
        self.channel = channel
        self.window_sec = window_sec


class Other(Algorithm):
    """Second algorithm with other parameters."""

    _action_methods = ("extract",)

    def __init__(self, value=None):
        self.value = value


@pytest.fixture
def dummies(monkeypatch):
    monkeypatch.setattr(_config, "_ALGORITHMS", {"Dummy": Dummy, "Other": Other})


@pytest.fixture
def write(tmp_path):
    def _write(text: str) -> Path:
        path = tmp_path / "features.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    return _write


def _describe(feature_set: MotionFeatureSet) -> list:
    return [(name, type(algorithm), algorithm.get_params()) for name, algorithm in feature_set.features]


# --- YAML dialect -------------------------------------------------------------------------------------------------


@pytest.fixture
def load_value(write, dummies):
    def _load(text: str):
        feature_set = MotionFeatureSet.from_config(write(f"features:\n  a:\n    type: Other\n    value: {text}\n"))
        return feature_set.features[0][1].value

    return _load


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5e-5", 5e-5),
        ("1E-3", 1e-3),
        ("1e3", 1000.0),
        ("-2e-3", -2e-3),
        ("+1.5e+2", 150.0),
        (".5", 0.5),
        ("1.", 1.0),
        ("0.2", 0.2),
        ("-.inf", -math.inf),
        ("3", 3),
        ("-3", -3),
        ("010", 10),
        ("0o17", 15),
        ("0x1F", 31),
        ("true", True),
        ("True", True),
        ("FALSE", False),
        ("null", None),
        ("~", None),
        ("", None),
    ],
)
def test_scalars_follow_yaml_1_2(load_value, text, expected):
    value = load_value(text)
    assert value == expected
    assert type(value) is type(expected)


def test_nan(load_value):
    assert math.isnan(load_value(".nan"))


@pytest.mark.parametrize(
    "text",
    ["T8", "jL5S1", "vel", "e5", "5e", "1e-", "y", "n", "yes", "No", "on", "OFF", "1:30", "1_000", "2024-01-01", "="],
)
def test_other_scalars_are_strings(load_value, text):
    assert load_value(text) == text


@pytest.mark.parametrize("text", ["5e-5", "3", "true", "null", "<<"])
def test_quoted_scalars_are_strings(load_value, text):
    assert load_value(f"'{text}'") == text
    assert load_value(f'"{text}"') == text


def test_global_yaml_loader_is_unchanged():
    assert yaml.safe_load("[5e-5, yes, 010, 2024-01-01]")[:3] == ["5e-5", True, 8]
    assert yaml.safe_load("{a: 1, a: 2}") == {"a": 2}
    assert yaml.safe_dump(["5e-5", [1, 2]]) == "- 5e-5\n- - 1\n  - 2\n"


def test_unsafe_tags_are_rejected(load_value):
    with pytest.raises(ValueError, match=r"features\.yaml: The file is not valid YAML"):
        load_value("!!python/name:os.system")


MERGE = """
parameters:
  threshold: &threshold 5e-5  # m^2/s^2
  base: &base
    type: Dummy
    body_parts: [Head, [LeftHand, RightHand]]
    threshold: 1
  gyr: &gyr {channel: gyr, threshold: 2}
features:
  first:
    <<: *base
    threshold: *threshold
  second:
    threshold: 3
    <<: *base
  third:
    <<: [*gyr, *base]
  fourth:
    <<: *base
"""


def test_anchors_and_merges(write, dummies):
    feature_set = MotionFeatureSet.from_config(write(MERGE))
    algorithms = dict(feature_set.features)
    assert list(algorithms) == ["first", "second", "third", "fourth"]
    assert [a.threshold for a in algorithms.values()] == [5e-5, 3, 2, 1]
    assert [a.channel for a in algorithms.values()] == ["vel", "vel", "gyr", "vel"]
    assert all(a.body_parts == ["Head", ["LeftHand", "RightHand"]] for a in algorithms.values())


def test_anchored_values_are_not_shared(write, dummies):
    path = write(MERGE)
    for source in (path, yaml.safe_load(path.read_text())):
        first, second, *_ = (algorithm for _, algorithm in MotionFeatureSet.from_config(source).features)
        first.body_parts[1].append("Head")
        assert second.body_parts == ["Head", ["LeftHand", "RightHand"]]


@pytest.mark.parametrize(
    ("text", "key", "line", "first_line"),
    [
        ("features: {}\nfeatures: {}\n", "features", 2, 1),
        ("features:\n  a: {type: Other}\n  b: {type: Other}\n  a: {type: Other}\n", "a", 4, 2),
        ("features:\n  a:\n    type: Other\n    value: 1\n    value: 1\n", "value", 5, 4),
        ("features:\n  a: {type: Other, value: [{x: 1,\n    x: 2}]}\n", "x", 3, 2),
        ("parameters:\n  a: 1\n  'a': 2\nfeatures:\n  a: {type: Other}\n", "a", 3, 2),
        ("features:\n  a:\n    <<: {type: Other}\n    <<: {value: 1}\n", "<<", 4, 3),
    ],
)
def test_duplicate_keys(write, dummies, text, key, line, first_line):
    message = rf"features\.yaml: .*(?s:.)*'{key}' is already defined in line {first_line}(?s:.)*line {line}, column"
    with pytest.raises(ValueError, match=message):
        MotionFeatureSet.from_config(write(text))


@pytest.mark.parametrize("text", ["features: [a, b\n", "features:\n\ta: 1\n", "a: *unknown\n", "a: 1\n---\nb: 1\n"])
def test_syntax_errors_name_file_and_line(write, text):
    with pytest.raises(ValueError, match=r"features\.yaml: The file is not valid YAML(?s:.)*line \d"):
        MotionFeatureSet.from_config(write(text))


@pytest.mark.parametrize("text", ["", "\n", "# only a comment\n"])
def test_empty_file(write, text):
    with pytest.raises(ValueError, match=r"features\.yaml: The file is empty"):
        MotionFeatureSet.from_config(write(text))


def test_invalid_encoding(tmp_path):
    path = tmp_path / "features.yaml"
    path.write_bytes(b"features: \xff\xfe\n")
    with pytest.raises(ValueError, match=r"features\.yaml: The file is not valid YAML"):
        MotionFeatureSet.from_config(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        MotionFeatureSet.from_config(tmp_path / "missing.yaml")


# --- validation ---------------------------------------------------------------------------------------------------

VALID = {"type": "Dummy", "body_parts": ["Head"]}


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ([], "must be a mapping with the key 'features'"),
        ({}, "'features' is missing or empty"),
        ({"parameters": {"a": 1}}, "'features' is missing or empty"),
        ({"features": None}, "'features' is missing or empty"),
        ({"features": {}}, "'features' is missing or empty"),
        ({"features": [VALID]}, "'features' must map unique names to features, got list"),
        ({"feature": {}, "features": {"a": VALID}}, r"Unknown top-level keys \['feature'\]"),
        ({"features": {"a": VALID, "b": None}}, "Feature 'b': The entry must be a mapping .* got nothing"),
        ({"features": {"b": ["Head"]}}, "Feature 'b': The entry must be a mapping .* got list"),
        ({"features": {"b": {"threshold": 1}}}, r"Feature 'b': 'type' is missing, available are \['Dummy', 'Other'\]"),
        (
            {"features": {"b": {**VALID, "type": "Dumy"}}},
            r"Feature 'b': Unknown type 'Dumy' \(did you mean 'Dummy'\?\), available are \['Dummy', 'Other'\]",
        ),
        ({"features": {"b": {**VALID, "type": ["Dummy"]}}}, "Feature 'b': Unknown type"),
        ({"features": {"b": {**VALID, "type": None}}}, "Feature 'b': Unknown type None"),
        (
            {"features": {"b": {**VALID, "treshold": 1}}},
            r"Feature 'b': Unknown parameter 'treshold' \(did you mean 'threshold'\?\), Dummy has the parameters "
            r"\['body_parts', 'threshold', 'channel', 'window_sec'\]",
        ),
        ({"features": {"b": {**VALID, 1: 1}}}, "Feature 'b': Unknown parameter 1, Dummy has"),
        ({"features": {"b": {"type": "Dummy"}}}, r"Feature 'b': Missing required parameters \['body_parts'\] of Dummy"),
        ({"features": {"b": {**VALID, "sampling_rate": 60}}}, "Feature 'b': 'sampling_rate' .* pass it to extract"),
        ({"features": {"b": {**VALID, "sampling_rate_hz": 60}}}, "'sampling_rate_hz' .* pass it to extract"),
        ({"features": {"b": {**VALID, "system": "xsens"}}}, "'system' .* pass it to extract"),
        ({"features": {1: VALID}}, "name of a feature must be a string, got 1"),
        ({"features": {"": VALID}}, "Invalid feature name ''"),
        ({"features": {"a__b": VALID}}, "Invalid feature name 'a__b'"),
        ({"features": {"a_": VALID}}, "Invalid feature name 'a_'"),
    ],
)
def test_invalid_configurations(tmp_path, dummies, config, message):
    with pytest.raises(ValueError, match=f"^(?!.*yaml).*{message}"):
        MotionFeatureSet.from_config(config)
    path = tmp_path / "features.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    for source in (path, str(path)):
        with pytest.raises(ValueError, match=rf"^{re.escape(str(path))}: .*{message}"):
            MotionFeatureSet.from_config(source)


def test_content_of_parameters_is_ignored(dummies):
    config = {"parameters": ["anything", {"type": "unknown"}], "features": {"a": VALID}}
    assert len(MotionFeatureSet.from_config(config).features) == 1


def test_mapping_is_neither_modified_nor_shared(dummies):
    config = {"features": {"a": {"type": "Dummy", "body_parts": ["Head", ["LeftHand"]]}}}
    original = copy.deepcopy(config)
    algorithm = MotionFeatureSet.from_config(config).features[0][1]
    algorithm.body_parts[1].append("RightHand")
    assert config == original


@pytest.mark.parametrize("name", ["_a", "a_b", "a-b", "static hands", "1", "ä.b"])
def test_accepted_names_work_in_nested_parameters(dummies, name):
    feature_set = MotionFeatureSet.from_config({"features": {name: VALID}})
    feature_set.set_params(**{f"features__{name}__threshold": 7})
    assert feature_set.features[0][1].threshold == 7
    assert feature_set.get_params()[f"features__{name}__threshold"] == 7


def test_subclass_is_kept(dummies):
    class _FeatureSet(MotionFeatureSet):
        pass

    assert type(_FeatureSet.from_config({"features": {"a": VALID}})) is _FeatureSet


# --- to_config ----------------------------------------------------------------------------------------------------


def test_to_config_writes_all_parameters_in_order(dummies):
    config = MotionFeatureSet([("b", Dummy(body_parts=("Head", ("LeftHand",)))), ("a", Other())]).to_config()
    assert config == {
        "features": {
            "b": {
                "type": "Dummy",
                "body_parts": ["Head", ["LeftHand"]],
                "threshold": 0.1,
                "channel": "vel",
                "window_sec": None,
            },
            "a": {"type": "Other", "value": None},
        }
    }
    assert list(config["features"]) == ["b", "a"]
    assert list(config["features"]["b"]) == ["type", "body_parts", "threshold", "channel", "window_sec"]


def test_to_config_returns_plain_types(dummies):
    value = {
        "float": np.float64(0.1),
        "single": np.float32(0.5),
        "int": np.int64(3),
        "bool": np.bool_(True),
        "str": np.str_("Head"),
        "array": np.array([[1.5, 2.5]]),
        "tuple": (np.float64(1), ("a",)),
    }
    plain = MotionFeatureSet([("a", Other(value))]).to_config()["features"]["a"]["value"]
    assert plain == {
        "float": 0.1,
        "single": 0.5,
        "int": 3,
        "bool": True,
        "str": "Head",
        "array": [[1.5, 2.5]],
        "tuple": [1.0, ["a"]],
    }
    assert [type(v) for v in plain.values()] == [float, float, int, bool, str, list, list]
    assert type(plain["array"][0][0]) is type(plain["tuple"][0]) is float


def test_to_config_is_independent_of_the_algorithms(dummies):
    algorithm = Dummy(body_parts=["Head"])
    config = MotionFeatureSet([("a", algorithm)]).to_config()
    config["features"]["a"]["body_parts"].append("Pelvis")
    assert algorithm.body_parts == ["Head"]


VALUES = [
    0.1 + 0.2,
    5e-5,
    1e-300,
    1e16,
    1.7976931348623157e308,
    -math.inf,
    1.0,
    1,
    0,
    -12,
    True,
    None,
    [],
    {},
    {"x": [1, {"y": "yes"}]},
    [[["Head"]], []],
    [f"BodyPart{i}" for i in range(40)],
    [["LeftHand", "RightHand"]] * 10,
    *["5e-5", "1E3", "010", "08", "0o17", "0x1F", "1_000", "1:30", "2024-01-01", ".5", ".inf", "1.", "+1"],
    *["yes", "y", "on", "true", "null", "~", "", " ", "<<", "=", "a: b", "# a", "*a", "&a", "- a", "a\nb", "\t"],
    *["Rücken", "m²/s²", "\u2028", "\U0001f600"],
]


@pytest.mark.parametrize("value", VALUES, ids=repr)
def test_round_trip_is_exact(tmp_path, dummies, value):
    feature_set = MotionFeatureSet([("b", Other(value)), ("a", Other([value]))])
    path = tmp_path / "features.yaml"
    config = feature_set.to_config(path)
    for source in (config, path):
        result = MotionFeatureSet.from_config(source)
        assert _describe(result) == _describe(feature_set)
        assert type(result.features[0][1].value) is type(value)
        assert result.to_config() == config
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == config  # also for loaders of YAML 1.1


def test_file_format(tmp_path, dummies):
    shared = ["Head", ["LeftHand", "RightHand"]]
    long = [f"BodyPart{i}" for i in range(12)]
    feature_set = MotionFeatureSet(
        [("rücken", Dummy(body_parts=shared, threshold=5e-5)), ("b", Dummy(body_parts=shared)), ("a", Other(long))]
    )
    path = tmp_path / "features.yaml"
    feature_set.to_config(str(path))
    expected = """\
features:
  rücken:
    type: Dummy
    body_parts: [Head, [LeftHand, RightHand]]
    threshold: 5.0e-05
    channel: vel
    window_sec: null
  b:
    type: Dummy
    body_parts: [Head, [LeftHand, RightHand]]
    threshold: 0.1
    channel: vel
    window_sec: null
  a:
    type: Other
    value:
"""
    assert path.read_bytes().decode("utf-8").replace("\r\n", "\n") == expected + "".join(f"    - {i}\n" for i in long)


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([], "at least one"),
        ([("a", Other()), ("a", Other())], "must be unique, got 'a' twice"),
        ([("a__b", Other())], "Invalid feature name 'a__b'"),
        ([("a", type("Other", (Other,), {})())], "Feature 'a': Other is not supported"),
        ([("a", Other({1, 2}))], "Feature 'a': The parameter 'value' contains a set"),
        ([("a", Other([Other()]))], "Feature 'a': The parameter 'value' contains a Other"),
        ([("a", Other({1: 2}))], "Feature 'a': The parameter 'value' contains a dict"),
    ],
)
def test_unsupported_feature_sets_are_not_written(tmp_path, dummies, features, message):
    path = tmp_path / "features.yaml"
    path.write_text("old")
    with pytest.raises(ValueError, match=message):
        MotionFeatureSet(features).to_config(path)
    assert path.read_text() == "old"


# --- real algorithms ----------------------------------------------------------------------------------------------

XSENS = {"system": "xsens", "sampling_rate_hz": SAMPLING_RATE}
HANDS = ["LeftHand", "RightHand"]

EXAMPLE = """
parameters:
  threshold_vel: &threshold_vel 5e-5   # m^2/s^2
  static: &static
    type: StaticPeriods
    data_format: mvnx_segment
    window_sec: 0.5
    body_parts: [Head, Pelvis, [LeftHand, RightHand]]
features:
  static_vel:
    <<: *static
    channel: vel
    threshold: *threshold_vel
  segments:
    type: GenericFeatures
    features: [mean_norm, std_norm]
    data_format: mvnx_segment
    channels: [vel, pos]
    body_parts: [Head, [LeftHand, RightHand]]
  distances:
    type: EuclideanDistance
    data_format: mvnx_segment
    channel: pos
    distance_thres: 0.2
    pairs: [[LeftHand, RightHand], [LeftHand, Head]]
"""


class TestRealAlgorithms:
    def test_example(self, write):
        expected = MotionFeatureSet(
            [
                (
                    "static_vel",
                    expert.StaticPeriods(
                        body_parts=["Head", "Pelvis", HANDS],
                        data_format="mvnx_segment",
                        channel="vel",
                        window_sec=0.5,
                        threshold=5e-5,
                    ),
                ),
                (
                    "segments",
                    GenericFeatures(
                        features=["mean_norm", "std_norm"],
                        data_format="mvnx_segment",
                        channels=["vel", "pos"],
                        body_parts=["Head", HANDS],
                    ),
                ),
                (
                    "distances",
                    expert.EuclideanDistance(
                        pairs=[HANDS, ["LeftHand", "Head"]],
                        data_format="mvnx_segment",
                        channel="pos",
                        distance_thres=0.2,
                    ),
                ),
            ]
        )
        feature_set = MotionFeatureSet.from_config(write(EXAMPLE))
        assert _describe(feature_set) == _describe(expected)
        motion = make_motion()
        result = feature_set.extract(motion, **XSENS).features_
        pd.testing.assert_frame_equal(result, expected.extract(motion, **XSENS).features_)

    @pytest.mark.parametrize(
        ("name", "params"),
        [
            ("AbsoluteMovement", {"body_parts": ["Head", HANDS]}),
            ("BelowThreshold", {"body_parts": ["Head", HANDS], "threshold": 5e-5}),
            ("EuclideanDistance", {"pairs": [HANDS, ["LeftHand", "Head"]]}),
            ("Flexion", {"body_parts": ["jL5S1"], "axis": "y"}),
            ("RangeOfMotion", {"body_parts": ["jT1C7"]}),
            ("StaticPeriods", {"body_parts": ["T8", HANDS], "overlap_fraction": None}),
            (
                "GenericFeatures",
                {"features": ["mean_norm"], "data_format": "mvnx_segment", "channels": ["vel"], "body_parts": ["Head"]},
            ),
        ],
    )
    def test_round_trip(self, tmp_path, name, params):
        feature_set = MotionFeatureSet.from_config({"features": {"a": {"type": name, **params}}})
        algorithm = feature_set.features[0][1]
        assert type(algorithm).__name__ == name
        assert {key: algorithm.get_params()[key] for key in params} == params
        path = tmp_path / "features.yaml"
        config = feature_set.to_config(path)
        for source in (config, path):
            assert _describe(MotionFeatureSet.from_config(source)) == _describe(feature_set)

    def test_former_parameter_name_is_explained(self):
        config = {"features": {"a": {"type": "StaticPeriods", "body_part": "Head"}}}
        with pytest.raises(ValueError, match=r"Unknown parameter 'body_part' \(did you mean 'body_parts'\?\)"):
            MotionFeatureSet.from_config(config)


# --- README -------------------------------------------------------------------------------------------------------


def _readme_blocks(section: str, language: str) -> list[str]:
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    text = readme.split(f"\n## {section}\n")[1].split("\n## ")[0]
    return re.findall(rf"```{language}\n(.*?)```", text, flags=re.DOTALL)


@pytest.fixture
def readme_data():
    """The data that the examples in the README expect: ``vel`` and ``pos``, and a channel ``gyr``."""
    motion = make_motion()
    velocity = motion.loc[:, pd.IndexSlice[:, :, "vel", :]]
    return pd.concat([motion, velocity.rename(columns={"vel": "gyr"}, level="channel")], axis=1)


def test_readme_configuration_file(write, readme_data, monkeypatch):
    (config,), (code,) = (_readme_blocks("Configuration file", language) for language in ("yaml", "python"))
    monkeypatch.chdir(write(config).parent)
    namespace = {"data": readme_data}
    exec(code, namespace)  # noqa: S102
    assert set(namespace["features"].index.unique("channel")) == {"vel", "gyr", "pos"}
    assert _describe(MotionFeatureSet.from_config("used_features.yaml")) == _describe(namespace["feature_set"])


def test_readme_python_examples(readme_data):
    usage, search = _readme_blocks("Motion features in Python", "python")
    namespace = {"data": readme_data}
    exec(usage, namespace)  # noqa: S102
    assert set(namespace["features"].index.unique("type")) == {"static_periods", "mean", "std"}
    exec(search, namespace)  # noqa: S102
    ratio = namespace["results"].xs(("static_periods", "ratio_percent"), level=("type", "metric"))["data"]
    assert ratio.index.unique("threshold").tolist() == [1e-5, 1e-4, 1e-3]
    assert ratio.groupby("threshold").sum().is_monotonic_increasing
    assert namespace["feature_set"].get_params()["features__static__threshold"] == 1e-4


def test_readme_migration_example(write, readme_data):
    """The labels are those of the former functions, and every former entry has a counterpart."""
    (config,) = _readme_blocks("Migration from feature dictionaries", "yaml")
    former = [json.loads(block) for block in _readme_blocks("Migration from feature dictionaries", "json")]
    result = MotionFeatureSet.from_config(write(config)).extract(readme_data, **XSENS).features_
    assert set(result.index.unique("type")) == {"mean", *former[1]}
    labels = set(result.index.droplevel(["feature_type", "metric", "axis"]))
    assert labels == {
        ("Head", "vel", "mean"),
        ("LeftHand", "vel", "mean"),
        ("LeftHand_RightHand", "vel", "static_periods"),
        ("LeftHand_Head", "pos", "euclidean_distance"),
    }
