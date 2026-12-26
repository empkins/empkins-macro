"""Generate ``expert_reference.csv`` with the public expert-feature functions of whatever checkout is importable.

The committed reference was generated *before* the expert features became tpcp algorithms (commit ``eab7622``). ``main``
(271fbd5) cannot serve as reference, because the event durations were corrected in between (#11). Command, run from the
root of this repository::

    git worktree add --detach /tmp/ref_base eab7622
    PYTHONPATH=/tmp/ref_base/src:. python tests/data/make_expert_reference.py tests/data/expert_reference.csv

Floats are written with 17 significant digits, so reading them back (``float_precision="round_trip"``) is lossless.
"""

import sys

import pandas as pd

from empkins_macro.feature_extraction import body_posture_expert as expert
from tests._expert_cases import CASES, DATA, function_kwargs


def build_reference() -> pd.DataFrame:
    """Compute all cases with the public feature functions."""
    frames = {
        case: getattr(expert, feature)(data=DATA[data](), system="xsens", **function_kwargs(feature, params))
        for case, (data, feature, params) in CASES.items()
    }
    return pd.concat(frames, names=["case"])


if __name__ == "__main__":
    build_reference().to_csv(sys.argv[1], float_format="%.17g")
