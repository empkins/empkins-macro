# Changelog

## Unreleased

### Result correction: "no period detected" (requires BioPsyKit >= 0.15)

`static_periods`, `below_threshold` and `euclidean_distance` now return explicit values when no period is detected at
all: `count_per_min = 0`, `ratio_percent = 0`, and NaN for `max_duration_sec`, `mean_duration_sec` and
`std_duration_sec`. The output form (index levels, columns, rows) is unchanged; `euclidean_distance` always contains
the five period rows next to `mean` and `std`.

Before, the case "never below the threshold" / "nothing static" was counted as "100 % of the recording below the
threshold" (a bug caused by BioPsyKit < 0.15, which returned a `[[0, 0]]` / `end = -1` marker for "nothing found" that
wrapped around to the whole recording). Evidence: in an internal study dataset, about two thirds of the
`euclidean_distance` groups had `ratio_percent >= 99` although the mean distance was well above `distance_thres`.

**Features computed with older versions must be recomputed.** Results for recordings with at least one detected period
are unchanged (verified with regression tests against BioPsyKit 0.13.2).

Related follow-up issues: [#2](https://github.com/empkins/empkins-macro/issues/2) (hard-coded 60 Hz in
`compute_params_from_start_end_time_array`) and [#3](https://github.com/empkins/empkins-macro/issues/3) (NaN and
constant signals).

### Postural sway: tpcp algorithms with clone-safe children (new API, defaults unchanged)

New public classes (all return `self`, results in `output_`, no state kept between runs):

- `empkins_macro.feature_extraction.BaseAlgorithm` (`apply(data, *, sampling_rate_hz=None)`, `output_`).
- `postural_sway.SlidingWindowComputation`: child algorithm in the constructor (tunable via `algorithm__<param>`),
  cloned for every window.
- `postural_sway.cop_path`: `CopSamplewiseDistanceCalculation`, `CopPathLengthCalculation`, `CopPathZeroCrossings`,
  `CopBackwardsLeaning`.

New opt-in options (defaults reproduce main):

- `nan_policy="drop" | "raise"` on the COP distance/path-length/sliding-window classes (default `"drop"`: NaN rows are
  removed as before, e.g. path length 690.25 in the analysis example stays unchanged). `CopPathZeroCrossings` and
  `CopBackwardsLeaning` are new and default to `"raise"`. `RotarySpectralAnalysis` has `nan_policy="propagate" | "raise"`
  (default `"propagate"`: NaN input gives a NaN spectrum, as before).
- `drop_incomplete: bool = False` on `SlidingWindowComputation` and `CopDistanceCalculationSlidingWindow`: by default
  the last, shorter window is kept as before; `True` only processes complete windows.
- `RotarySpectralAnalysis`: `apply(data, *, sampling_rate_hz)` next to `run`, `lowpass_cutoff_hz=None` /
  `bandpass_cutoff_hz=None` skip a filter, `normalization="density"` returns a one-sided PSD (Parseval-consistent).
  The default `normalization="legacy"` and the filter cascade are unchanged; the wide Zebris frame
  (`("cop", "both", "total", "x"/"y")` plus further columns) still works. Whether the cascade is appropriate remains
  open ([#6](https://github.com/empkins/empkins-macro/issues/6)).
- `PsdFeatureExtraction.apply` accepts several channels (`output_` indexed by `channel`, `feature`).

Legacy classes `CopDistanceCalculation`, `CopLengthCalculation`, `CopDistanceCalculationSlidingWindow` and
`PsdFeatureExtraction.run` stay (with `feature_data_`) and are thin wrappers of the new classes. They are
**deprecated in favor of the new classes**; no warning is emitted yet.

Fixes:

- `CopDistanceCalculationSlidingWindow` no longer assigns `self.distance_algo` inside `apply` (violated the tpcp
  contract: a constructor parameter was changed by running).
- `prepro_algo` of `CopDistanceCalculationSlidingWindow` was applied but its output discarded; it is now used.
  Only affects calls with `prepro_algo` set (opt-in), the default (`None`) is unchanged.
- `PsdFeatureExtraction` returns NaN features (instead of arbitrary values) for an all-zero PSD and raises for
  negative PSD values or a non-uniform frequency grid.

Numerics: verified against main 271fbd5 (`tests/test_cop_parity.py`, reference `tests/data/cop_main_reference.json`):
distances, path lengths (with and without NaN rows), sliding-window sums including the last incomplete window, RSA on
the wide Zebris frame and PSD features agree to 1e-10 relative tolerance or better.
