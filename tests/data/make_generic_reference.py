"""Generate ``generic_reference.csv`` with the *public generic functions* of whatever checkout is importable.

The committed reference was generated on the pre-refactoring base (``8e75086``, tip of the motion feature extractor
branch), because ``main`` (271fbd5) predates the FFT/polynomial corrections and cannot compute the FFT features on this
data. All features that ``main`` can compute were checked to be bit-identical to the base output (see the report of
the refactoring). Command (any checkout, run from this repository so the script path resolves)::

    git worktree add --detach /tmp/ref_base 8e75086
    PYTHONPATH=/tmp/ref_base/src python tests/data/make_generic_reference.py /tmp/ref_base/generic_reference.csv

Features that raise are skipped with a message on stderr (needed to run it on ``main``). Floats are written with 17
significant digits, so reading them back (``float_precision="round_trip"``) is lossless.
"""

import sys

import numpy as np
import pandas as pd

from empkins_macro.feature_extraction import generic

GENERIC_FEATURES = [
    "abs_energy",
    "abs_energy_norm",
    "abs_max",
    "abs_max_norm",
    "cov",
    "cov_norm",
    "entropy",
    "entropy_norm",
    "fft_aggregated",
    "fft_aggregated_nan_safe",
    "fft_aggregated_norm",
    "fft_aggregated_norm_nan_safe",
    "max_val",
    "max_val_norm",
    "mean",
    "mean_abs",
    "mean_crossings_norm",
    "mean_norm",
    "std",
    "std_norm",
    "zero_crossings",
]  # explicit: ``generic.__all__`` does not exist on main

CONFIGS = {
    "single": {"data_format": "mvnx_segment", "param_dict": {"pos": ["Pelvis"]}},
    "ordered_groups": {"data_format": "mvnx_segment", "param_dict": {"vel": ["Head", "Pelvis"], "pos": ["Head"]}},
}


def make_motion() -> pd.DataFrame:
    columns = pd.MultiIndex.from_product(
        [["mvnx_segment"], ["Pelvis", "Head"], ["pos", "vel"], list("xyz")],
        names=["data_format", "body_part", "channel", "axis"],
    )
    values = np.random.default_rng(4).normal(size=(64, len(columns)))
    return pd.DataFrame(values, columns=columns, index=pd.Index(np.arange(64) / 60, name="t"))


def build_reference() -> pd.DataFrame:
    motion = make_motion()
    frames = {}
    for name in GENERIC_FEATURES:
        for config_name, config in CONFIGS.items():
            try:
                frames[(name, config_name)] = getattr(generic, name)(data=motion, system="xsens", **config)
            except ValueError as exc:
                print(f"skipped {name}/{config_name}: {exc}", file=sys.stderr)
    return pd.concat(frames, names=["configured_feature", "config"])


if __name__ == "__main__":
    build_reference().to_csv(sys.argv[1], float_format="%.17g")
