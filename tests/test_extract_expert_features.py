"""``extract_expert_features`` passes the sampling rate to the features that take it."""

from unittest.mock import patch

import pandas as pd
import pytest

import empkins_macro.feature_extraction.body_posture_expert as expert
from empkins_macro.feature_extraction import extract_expert_features

_NAMES = ["static_periods", "below_threshold", "euclidean_distance", "flexion"]


@pytest.fixture
def calls():
    """Replace the expert functions by recorders (keeping their signatures)."""
    import inspect

    recorded = {}

    def make(name):
        real = getattr(expert, name)
        sig = inspect.signature(real)

        def fake(*args, **kwargs):
            recorded[name] = kwargs
            return pd.DataFrame({"data": [1.0]}, index=pd.Index([name], name="metric"))

        fake.__signature__ = sig
        fake.__name__ = name
        return fake

    with patch.multiple(expert, **{n: make(n) for n in _NAMES}):
        yield recorded


def _data():
    return pd.DataFrame({"x": [0.0, 1.0]})


def test_sampling_rate_is_passed_to_all_features_taking_it(calls):
    feature_dict = {n: {"body_part": "a"} for n in _NAMES[:3]}
    extract_expert_features(_data(), feature_dict, "xsens", sampling_rate=100)
    assert {n: calls[n]["sampling_rate"] for n in _NAMES[:3]} == dict.fromkeys(_NAMES[:3], 100)


def test_no_injection_for_functions_without_sampling_rate(calls):
    extract_expert_features(_data(), {"flexion": {"body_part": "a"}}, "xsens", sampling_rate=100)
    assert "sampling_rate" not in calls["flexion"]


def test_dict_value_is_kept_and_input_dict_not_modified(calls):
    params = {"body_part": "a"}
    extract_expert_features(_data(), {"below_threshold": params}, "xsens", sampling_rate=60)
    assert params == {"body_part": "a"}
    extract_expert_features(_data(), {"below_threshold": {"body_part": "a", "sampling_rate": 60}}, "xsens", 60)
    extract_expert_features(_data(), {"below_threshold": {"body_part": "a", "sampling_rate": 30}}, "xsens")
    assert calls["below_threshold"]["sampling_rate"] == 30


def test_conflicting_sampling_rates_raise(calls):
    feature_dict = {"euclidean_distance": [{"body_part": "a"}, {"body_part": "b", "sampling_rate": 30}]}
    with pytest.raises(ValueError, match="Conflicting sampling rates"):
        extract_expert_features(_data(), feature_dict, "xsens", sampling_rate=60)


def test_missing_sampling_rate_still_raises():
    with pytest.raises(TypeError, match="sampling_rate"):
        extract_expert_features(_data(), {"euclidean_distance": {"body_part": ["a", "b"]}}, "xsens")
