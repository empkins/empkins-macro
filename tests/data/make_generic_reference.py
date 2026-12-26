"""Generate ``generic_reference.csv`` with the *public generic functions* of whatever checkout is importable.

The committed reference was generated with ``main`` (``174c9b2``), i.e. before the generic features were specified in a
registry. Command (any checkout, run from this repository so the script path resolves)::

    git worktree add --detach /tmp/ref_base 174c9b2
    PYTHONPATH=/tmp/ref_base/src python tests/data/make_generic_reference.py /tmp/ref_base/generic_reference.csv

Features that raise are skipped with a message on stderr. Floats are written with 17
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
    "joined_group": {"data_format": "mvnx_segment", "param_dict": {"vel": [["Pelvis", "Head"], "Head"]}},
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
