"""Rule for ``body_parts`` and ``pairs``: every element gives its own result, an inner list is one group."""

import pytest
from empkins_io.sensors.motion_capture.body_parts import get_body_parts_by_group

from empkins_macro.feature_extraction._body_parts import resolve_body_parts, resolve_pairs


def test_every_element_is_resolved_separately_and_in_order():
    resolved = resolve_body_parts(["Trunk", "Head", ["LeftHand", "RightHand"], "jC1Head"], "xsens")
    assert resolved == [
        ("Trunk", ["L3", "L5", "T8", "T12", "Neck"]),
        ("Head", ["Head"]),
        ("LeftHand_RightHand", ["LeftHand", "RightHand"]),
        ("jC1Head", ["jC1Head"]),
    ]


def test_named_groups_depend_on_the_system():
    for system in ("xsens", "perception_neuron"):
        expected = list(get_body_parts_by_group(system, "UpperExtremities"))
        assert resolve_body_parts(["UpperExtremities"], system) == [("UpperExtremities", expected)]


def test_input_is_not_modified():
    body_parts = ["Trunk", ["LeftHand", "RightHand"]]
    for _, parts in resolve_body_parts(body_parts, "xsens"):
        parts.append("changed")
    assert body_parts == ["Trunk", ["LeftHand", "RightHand"]]
    assert "changed" not in get_body_parts_by_group("xsens", "Trunk")


@pytest.mark.parametrize(
    ("body_parts", "error", "match"),
    [
        ("Head", TypeError, "must be a list"),
        (None, TypeError, "must be a list"),
        ([1], TypeError, "must be a list"),
        ([["Head", 1]], TypeError, "names of body parts"),
        ([], ValueError, "must not be empty"),
        ([[]], ValueError, "must not be empty"),
        ([["Trunk", "Head"]], ValueError, r"contains the group\(s\) \['Trunk'\]"),
        ([["Head", "Head"]], ValueError, "more than once"),
        (["Head", ["Head"]], ValueError, "more than once"),
    ],
)
def test_invalid_body_parts_are_rejected(body_parts, error, match):
    with pytest.raises(error, match=match):
        resolve_body_parts(body_parts, "xsens")


def test_group_that_the_system_does_not_define_is_rejected():
    with pytest.raises(ValueError, match="'perception_neuron' has no body-part group 'Lumbar'"):
        resolve_body_parts(["Lumbar"], "perception_neuron")


def test_pairs():
    assert resolve_pairs([["LeftHand", "RightHand"], ("LeftHand", "Head")]) == [
        ("LeftHand_RightHand", ["LeftHand", "RightHand"]),
        ("LeftHand_Head", ["LeftHand", "Head"]),
    ]


@pytest.mark.parametrize(
    ("pairs", "error", "match"),
    [
        (["LeftHand", "RightHand"], TypeError, "list of two body parts"),
        ([["LeftHand"]], ValueError, "two body parts"),
        ([["LeftHand", "RightHand", "Head"]], ValueError, "two body parts"),
        ([["LeftHand", "LeftHand"]], ValueError, "more than once"),
        ([["LeftHand", "Trunk"]], ValueError, "contains the group"),
        ([["LeftHand", "Head"], ["LeftHand", "Head"]], ValueError, "more than once"),
        ([], ValueError, "must not be empty"),
    ],
)
def test_invalid_pairs_are_rejected(pairs, error, match):
    with pytest.raises(error, match=match):
        resolve_pairs(pairs)
