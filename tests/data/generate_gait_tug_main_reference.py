"""Regenerate ``gait_tug_main_reference.json`` with the legacy classes of empkins-macro main (271fbd5).

Main does not run on pandas 2: ``DataFrame.append`` (used by ``_cut_data`` and ``_get_gait_sequence``) is gone, so
``StrideDetection(data).calc_spatio_temporal_features()`` raises ``AttributeError`` for every input that contains a
stride. To still obtain the *logic* of main, this script restores ``DataFrame.append`` (as ``pd.concat``) before the
import. With pandas 2 the last walking bout of main has ``end = NaN`` (chained assignment, see the changelog); that
entry is stored as ``null``.

Usage (with a checkout of main first on the import path)::

    PYTHONPATH=<main>/src python tests/data/generate_gait_tug_main_reference.py <repo root> \\
        tests/data/gait_tug_main_reference.json
"""

import contextlib
import io
import json
import sys

import numpy as np
import pandas as pd

pd.DataFrame.append = lambda self, other, **kwargs: pd.concat([self, other])  # restore removed pandas API

sys.path.insert(0, sys.argv[1])
import empkins_macro
from empkins_macro.feature_extraction.spatio_temporal import StrideDetection
from empkins_macro.feature_extraction.tug import _tug
from tests._gait_cases import GAIT_CASES, TUG_CASES

print(empkins_macro.__file__, file=sys.stderr)


def frame(df):
    df = df.to_frame() if isinstance(df, pd.Series) else df
    return {
        "index": [[str(x) for x in i] if isinstance(i, tuple) else str(i) for i in df.index],
        "columns": [[str(x) for x in c] if isinstance(c, tuple) else str(c) for c in df.columns],
        "values": [[None if np.isnan(v) else float(v) for v in row] for row in df.to_numpy(dtype=float)],
    }


ref = {"source": "empkins-macro main 271fbd5 (pandas 2, DataFrame.append restored as pd.concat)", "gait": {}, "tug": {}}
for name, case in GAIT_CASES.items():
    data, rate = case()
    entry = {"rate": rate}
    with contextlib.redirect_stdout(io.StringIO()):
        sd = StrideDetection(data)  # stride detection runs in the constructor
        try:
            sd.calc_spatio_temporal_features(sampling_rate=rate)
            entry["features"] = frame(sd.features)
        except Exception as error:  # main: gaitmap casts ic - start to Int64, which fails for event times that are
            entry["features_error"] = f"{type(error).__name__}: {error}"  # not integer samples (non-integer period)
    cols = ["start", "end", "tc", "ic", "min_vel", "pre_ic"]
    entry["events"] = {side: frame(sd._min_vel_event_list[side][cols]) for side in ("left", "right")}
    entry["bouts"] = {side: frame(sd._sequence_list[side]) for side in ("left", "right")}
    ref["gait"][name] = entry
for name, case in TUG_CASES.items():
    data, rate = case()
    tug = _tug.TUG(data)
    tug.extract_tug_features()
    ref["tug"][name] = {"rate": rate, "features": frame(tug.features), "start": float(tug.start), "end": float(tug.end)}
json.dump(ref, open(sys.argv[2], "w"), indent=1)
