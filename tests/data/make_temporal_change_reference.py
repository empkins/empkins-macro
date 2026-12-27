"""Generate ``temporal_change_reference.csv`` with the function ``extract_temporal_features`` before the tpcp class.

The committed reference was computed with the package sources of commit ``82edff8`` and is the evidence that
``TemporalChangeFeatures`` computes the same values, do not regenerate it with other sources. :func:`make_windows` is
also used by the tests. Command, run from the root of this repository::

    git worktree add --detach /tmp/ref_base 82edff8
    PYTHONPATH=/tmp/ref_base/src python tests/data/make_temporal_change_reference.py temporal_change_reference.csv

Floats are written with 17 significant digits, so reading them back (``float_precision="round_trip"``) is lossless.
"""

import sys

import numpy as np
import pandas as pd

FEATURES = [
    "polyfit_2d",
    "max_min",
    "linefit_1d_half",
    "diff_head_tail",
    "average_decrease",
    "polyfit_2d_half",
    "percent_decrease",
    "linefit_1d",
]
WINDOW_COUNTS = (6, 9)


def make_windows(n_windows: int) -> pd.DataFrame:
    """Synthetic features per window in shuffled order, with a missing value, a missing window and a zero feature."""
    index = pd.MultiIndex.from_product(
        [["Vp02", "Vp01"], ["tsst", "ftsst"], ["Head", "Chest"], ["std", "mean"], range(n_windows)],
        names=["participant", "condition", "body_part", "metric", "window_count"],
    )
    rng = np.random.default_rng(7)
    data = pd.DataFrame({"data": rng.normal(loc=2, size=len(index))}, index=index).sort_index()
    data.loc[("Vp01", "tsst", "Head", "std", 1), "data"] = np.nan
    data.loc[("Vp02", "tsst", "Head", "std"), "data"] = 0.0
    data = data.drop(index=[("Vp02", "ftsst", "Chest", "mean", n_windows - 1)])
    return data.iloc[rng.permutation(len(data))]


def build_reference() -> pd.DataFrame:
    """Compute all features with the function of commit ``82edff8``."""
    from empkins_macro.feature_extraction import extract_temporal_features

    return pd.concat({n: extract_temporal_features(make_windows(n), FEATURES) for n in WINDOW_COUNTS}, names=["n"])


if __name__ == "__main__":
    build_reference().to_csv(sys.argv[1], float_format="%.17g")
