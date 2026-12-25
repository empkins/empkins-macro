"""Regenerate ``cop_main_reference.json`` with the legacy classes of empkins-macro main (271fbd5).

Usage (with a checkout/export of main first on the import path)::

    PYTHONPATH=<main>/src python tests/data/generate_cop_main_reference.py <repo root> tests/data/cop_main_reference.json
"""

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[1])
from tests._cop_cases import RATE, cop_xy, with_nan, zebris_realistic, zebris_wide
from empkins_macro.feature_extraction.postural_sway.cop_path import (
    CopDistanceCalculation,
    CopLengthCalculation,
    CopDistanceCalculationSlidingWindow,
)
from empkins_macro.feature_extraction.postural_sway.frequency import PsdFeatureExtraction
from empkins_macro.feature_extraction.postural_sway.rsa import RotarySpectralAnalysis
from empkins_macro.feature_extraction.postural_sway.utils import ButterworthFilter
import empkins_macro

print(empkins_macro.__file__, file=sys.stderr)
ref = {"source": "empkins-macro main 271fbd5", "rate": RATE}
xy, nan = cop_xy(), with_nan(cop_xy())


def L(a):
    return [None if np.isnan(v) else float(v) for v in np.asarray(a, dtype=float).ravel()]


for name, d in {"xy": xy, "nan": nan, "x_only": xy[["x"]], "nan_x_only": nan[["x"]]}.items():
    dc = CopDistanceCalculation().apply(d).feature_data_
    ref[f"distance_{name}"] = {"index": [int(i) for i in dc.index], "values": L(dc["distance"])}
    ref[f"length_{name}"] = float(CopLengthCalculation().apply(d).feature_data_["path_length"].iloc[0])
mi = xy.copy()
mi.columns = pd.MultiIndex.from_tuples([("cop", "both", "total", "x"), ("cop", "both", "total", "y")])
ref["distance_multiindex"] = {"values": L(CopDistanceCalculation().apply(mi).feature_data_["distance"])}
ref["length_multiindex"] = float(CopLengthCalculation().apply(mi).feature_data_["path_length"].iloc[0])
for name, d in {"xy": xy, "nan": nan}.items():
    for win, ov in [(2, 75), (3, 50)]:
        sw = (
            CopDistanceCalculationSlidingWindow(window_size_sec=win, overlap_percent=ov)
            .apply(d, sampling_rate_hz=RATE)
            .feature_data_
        )
        ref[f"window_{name}_{win}_{ov}"] = {"index": [int(i) for i in sw.index], "values": L(sw["distance_sum"])}
wide = zebris_wide()
rsa = RotarySpectralAnalysis().run(wide, RATE).rsa_data_
ref["rsa_wide"] = {"frequency": L(rsa.index), "cw": L(rsa.PSD_CW), "ccw": L(rsa.PSD_CCW)}
wn = wide.copy()
wn.iloc[[5, 60], 0] = np.nan
rsa_nan = RotarySpectralAnalysis().run(wn, RATE).rsa_data_
ref["rsa_wide_nan_all_nan"] = bool(rsa_nan.isna().all().all())
for ch in ("PSD_CW", "PSD_CCW"):
    f = PsdFeatureExtraction().run(rsa[[ch]], label="cw").feature_data_
    ref[f"psd_{ch}"] = {
        "index": list(f.index),
        "values": L(f["value"]),
        "columns": list(f.columns),
        "index_name": f.index.name,
    }
ref["window_prepro_xy_2_75"] = {
    "values": L(
        CopDistanceCalculationSlidingWindow(
            window_size_sec=2, overlap_percent=75, prepro_algo=ButterworthFilter(N=2, Wn=2.0, btype="low", fs=RATE)
        )
        .apply(xy, sampling_rate_hz=RATE)
        .feature_data_["distance_sum"]
    )
}
rsa_real = RotarySpectralAnalysis().run(zebris_realistic(), RATE).rsa_data_
ref["rsa_realistic"] = {"cw": L(rsa_real.PSD_CW), "ccw": L(rsa_real.PSD_CCW)}
freq = pd.Index(np.arange(0.0, 5.0, 0.5), name="frequency_hz")
for name, values in {"nan": np.full(10, np.nan), "zero": np.zeros(10)}.items():
    f = PsdFeatureExtraction().run(pd.DataFrame({"PSD": values}, index=freq)).feature_data_
    ref[f"psd_degenerate_{name}"] = {"index": list(f.index), "values": L(f["value"])}
json.dump(ref, open(sys.argv[2], "w"), indent=1)
