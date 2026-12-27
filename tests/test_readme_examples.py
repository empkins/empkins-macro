"""Run the README examples that are not about the configuration of motion features (see ``test_feature_config.py``)."""

import re
from pathlib import Path

import numpy as np

from tests._cop_cases import cop_xy
from tests._expert_cases import make_motion
from tests._gait_cases import synthetic_motion


def _run(section: str, **namespace) -> dict:
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    text = readme.split(f"\n## {section}\n")[1].split("\n## ")[0]
    (code,) = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    exec(code, namespace)  # noqa: S102
    return namespace


def test_changes_over_time():
    result = _run("Changes over time", data=make_motion())
    assert set(result["changes"].index.unique("temporal_change")) == {"linefit_a0", "linefit_a1", "diff_head_tail"}
    values = result["features"]["data"].to_numpy()
    slope = result["changes"]["data"].xs("linefit_a1", level="temporal_change").item()
    np.testing.assert_allclose(slope, np.polyfit(range(4), values, 1)[0])


def test_gait_and_tug():
    result = _run("Gait and Timed-Up-and-Go (TUG)", data=synthetic_motion())
    assert not result["strides"].features_.empty
    assert not result["mean_features"].empty
    assert "tug_time" in result["tug"].features_.index


def test_postural_sway():
    result = _run("Postural sway", cop=cop_xy())
    assert result["path_length"].index.unique("feature").tolist() == ["path_length_mm"]
    assert len(result["path_length_windows"]) == len(result["windowed"].windows_) > 1
    assert set(result["spectral_features"].index.unique("channel")) == {"PSD_CW", "PSD_CCW"}
