"""Generate ``generic_reference.csv`` with the former generic feature functions.

This script only runs with the package sources of commit ``174c9b2``: the module ``feature_extraction.generic`` no longer
exists in the current version. The committed reference is the evidence that ``GenericFeatures`` computes the same values,
do not regenerate it with other sources. :func:`make_motion` is also used by the tests and does not need the old module.
Command, run from the root of this repository::

    git worktree add --detach /tmp/ref_base 174c9b2
    PYTHONPATH=/tmp/ref_base/src python tests/data/make_generic_reference.py /tmp/ref_base/generic_reference.csv

Features that raise are skipped with a message on stderr. Floats are written with 17
significant digits, so reading them back (``float_precision="round_trip"``) is lossless.
"""

import sys

import numpy as np
import pandas as pd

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
    """Compute all features and configurations with the functions of commit ``174c9b2``."""
    from empkins_macro.feature_extraction import generic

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
