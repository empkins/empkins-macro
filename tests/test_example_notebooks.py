"""Check the layout of the example notebooks and run their code (without Jupyter)."""

import json
from pathlib import Path

import fau_colors
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

EXAMPLES = Path(__file__).parents[1] / "examples"
NOTEBOOKS = sorted(path.stem for path in EXAMPLES.glob("*.ipynb"))
MAGICS = ["%matplotlib widget", "%load_ext autoreload", "%autoreload 2"]


def _load(name: str) -> dict:
    return json.loads((EXAMPLES / f"{name}.ipynb").read_text(encoding="utf-8"))


def _code_cells(notebook: dict) -> list[str]:
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


@pytest.fixture
def run(monkeypatch):
    """Return a function that runs all code cells of a notebook and returns the variables."""
    monkeypatch.chdir(EXAMPLES)
    monkeypatch.syspath_prepend(EXAMPLES)
    monkeypatch.setattr(fau_colors, "register_fausans_font", lambda: None)  # the font is not available in the CI

    def _run(name: str) -> dict:
        namespace = {}
        for number, source in enumerate(_code_cells(_load(name))):
            code = "\n".join(line for line in source.splitlines() if not line.startswith("%"))
            exec(compile(code, f"{name}, code cell {number}", "exec"), namespace)  # noqa: S102
        return namespace

    backend = mpl.get_backend()
    plt.switch_backend("Agg")
    with mpl.rc_context():
        yield _run
        plt.close("all")
    plt.switch_backend(backend)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_layout(name):
    notebook = _load(name)
    assert notebook["metadata"]["kernelspec"]["name"] == "empkins-macro"
    assert [line for line in _code_cells(notebook)[0].splitlines() if line.startswith("%")] == MAGICS
    for cell in notebook["cells"]:
        assert not cell.get("outputs")
        assert cell.get("execution_count") is None


def test_motion_features(run):
    result = run("Motion_Features_Example")
    # the simulated rest phases of the head are 8.5-12.5 s and 38.5-42.5 s
    np.testing.assert_allclose(result["static"].periods_.loc["Head"], [[8.5, 12.5], [38.5, 42.5]], atol=0.1)
    assert result["from_file"].features_.equals(result["feature_set"].features_)


def test_temporal_change(run):
    result = run("Temporal_Change_Example")["result"]
    assert (result["linefit_a1"] < 0).all()  # the simulated person moves less and less


def test_gait_and_tug(run):
    result = run("Gait_TUG_Example")
    means = result["parameters"].groupby("side").mean()
    np.testing.assert_allclose(means["stride_time"], 1.1, atol=0.02)
    assert means.loc["left", "max_knee_flexion"] > means.loc["right", "max_knee_flexion"] + 4
    np.testing.assert_allclose([result["tug"].start_, result["tug"].end_], [2, 14], atol=0.3)


def test_postural_sway(run):
    result = run("Postural_Sway_Example")
    assert len(result["path_windows"]) == 12
    assert set(result["rsa"].output_.columns) == {"PSD_CW", "PSD_CCW"}
