"""Generate ``expert_reference.csv`` with the former expert-feature functions.

This script only runs with the package sources of commit ``174c9b2``: the functions it calls (``static_periods``, ...)
no longer exist in the current version. The committed reference is the evidence that the algorithms compute the same
values, do not regenerate it with other sources. Command, run from the root of this repository::

    git worktree add --detach /tmp/ref_base 174c9b2
    PYTHONPATH=/tmp/ref_base/src:. python tests/data/make_expert_reference.py tests/data/expert_reference.csv

Floats are written with 17 significant digits, so reading them back (``float_precision="round_trip"``) is lossless.
"""

import sys

import pandas as pd

from tests._expert_cases import CASES, DATA, function_kwargs


def build_reference() -> pd.DataFrame:
    """Compute all cases with the feature functions of commit ``174c9b2``."""
    from empkins_macro.feature_extraction import body_posture_expert as expert

    frames = {
        case: getattr(expert, feature)(data=DATA[data](), system="xsens", **function_kwargs(feature, params))
        for case, (data, feature, params) in CASES.items()
    }
    return pd.concat(frames, names=["case"])


if __name__ == "__main__":
    build_reference().to_csv(sys.argv[1], float_format="%.17g")
