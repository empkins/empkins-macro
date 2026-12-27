"""Named body-part groups and lists of several body parts.

Every element of ``body_parts`` gives its own result. A named group (e.g. ``"Trunk"``) or an inner list of body parts is
one element with one label. Generic features are computed per body part and averaged over the group; ``StaticPeriods``
detects periods in which all body parts are static.
"""

import numpy as np
import pandas as pd
import pytest
from empkins_io.sensors.motion_capture.body_parts import get_all_body_parts, get_body_parts_by_group

from empkins_macro.feature_extraction import GenericFeatures
from empkins_macro.feature_extraction._registry import GENERIC_FEATURES
from empkins_macro.feature_extraction.body_posture_expert import StaticPeriods

SAMPLING_RATE = 60
N_SAMPLES = 600
BODY_PARTS = list(get_all_body_parts("xsens"))
GROUPS = ["TotalBody", "UpperExtremities", "LowerExtremities", "Trunk"]
HANDS = ["LeftHand", "RightHand"]


@pytest.fixture(scope="module")
def motion():
    columns = pd.MultiIndex.from_product(
        [["mvnx_segment"], BODY_PARTS, ["vel", "gyr"], list("xyz")],
        names=["data_format", "body_part", "channel", "axis"],
    )
    values = np.random.default_rng(7).normal(size=(N_SAMPLES, len(columns))) + np.arange(len(columns))
    return pd.DataFrame(values, columns=columns, index=pd.Index(np.arange(N_SAMPLES) / SAMPLING_RATE, name="t"))


def _generic(data, feature, body_parts):
    generic = GenericFeatures([feature], data_format="mvnx_segment", channels=["vel", "gyr"], body_parts=body_parts)
    return generic.extract(data, system="xsens").features_["data"]


def _assert_is_mean_of_parts(data, feature, group, label, parts):
    expected = _generic(data, feature, list(parts)).unstack("body_part")[list(parts)].mean(axis=1)
    result = _generic(data, feature, [group])
    assert result.index.unique("body_part").tolist() == [label]
    actual = result.droplevel("body_part")
    pd.testing.assert_series_equal(actual, expected.reindex(actual.index), check_names=False, rtol=1e-9)


@pytest.mark.parametrize("group", GROUPS)
def test_named_group_is_mean_of_its_body_parts(motion, group):
    _assert_is_mean_of_parts(motion, "std_norm", group, group, get_body_parts_by_group("xsens", group))


@pytest.mark.parametrize("feature", list(GENERIC_FEATURES))
def test_list_of_body_parts_is_one_group_for_every_generic_feature(motion, feature):
    _assert_is_mean_of_parts(motion, feature, HANDS, "LeftHand_RightHand", HANDS)


def test_single_parts_named_groups_and_lists_can_be_combined(motion):
    body_parts = ["Head", "TotalBody", "Trunk", HANDS]
    combined = _generic(motion, "mean", body_parts)
    assert set(combined.index.unique("body_part")) == {"Head", "TotalBody", "Trunk", "LeftHand_RightHand"}
    separate = pd.concat([_generic(motion, "mean", [body_part]) for body_part in body_parts]).sort_index()
    pd.testing.assert_series_equal(combined, separate, check_exact=True)


def test_named_group_and_body_part_give_two_separate_results(motion):
    """``["Trunk", "Head"]`` is no common group: the mean over the trunk segments, and the head."""
    result = _generic(motion, "mean_norm", ["Trunk", "Head"])
    assert set(result.index.unique("body_part")) == {"Trunk", "Head"}
    trunk = list(get_body_parts_by_group("xsens", "Trunk"))
    assert "Head" not in trunk
    velocity = motion["mvnx_segment"].xs("vel", axis=1, level="channel")
    norms = {part: np.linalg.norm(velocity[part], axis=1).mean() for part in [*trunk, "Head"]}
    result = result.xs("vel", level="channel").droplevel(["feature_type", "type", "metric", "axis"])
    assert result["Trunk"] == pytest.approx(np.mean([norms[part] for part in trunk]))
    assert result["Head"] == pytest.approx(norms["Head"])


@pytest.mark.parametrize(
    ("body_part", "label", "parts"),
    [
        ("Trunk", "Trunk", get_body_parts_by_group("xsens", "Trunk")),
        ("TotalBody", "TotalBody", BODY_PARTS),
        (HANDS, "LeftHand_RightHand", HANDS),
    ],
    ids=["Trunk", "TotalBody", "list"],
)
def test_static_periods_of_a_group_require_all_body_parts_to_be_static(motion, body_part, label, parts):
    """All parts rest in 0-8 s, except for the last one, which only rests in 4-8 s: the group rests for 4 s."""
    data = motion.copy()
    data.iloc[: 8 * SAMPLING_RATE] = 0
    moving = data.columns.get_loc(("mvnx_segment", parts[-1], "vel"))
    data.iloc[: 4 * SAMPLING_RATE, moving] = motion.iloc[: 4 * SAMPLING_RATE, moving]
    params = {"data_format": "mvnx_segment", "channel": "vel", "threshold": 1e-3, "window_sec": 0.5}

    def longest(part):
        feature = StaticPeriods(body_parts=[part], **params)
        out = feature.extract(data, system="xsens", sampling_rate_hz=SAMPLING_RATE).features_
        assert out.index.unique("body_part").tolist() == [label if part is body_part else part]
        return out["data"].xs("max_duration_sec", level="metric").item()

    assert longest(parts[0]) == pytest.approx(8, abs=0.5)
    assert longest(body_part) == pytest.approx(4, abs=0.5)
