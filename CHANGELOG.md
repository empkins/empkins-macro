# Changelog

## Unreleased

### ⚠️ Result correction: polynomial coefficient labels and `diff_head_tail` (temporal change features)

**⚠️ Same column names, swapped meaning: `linefit_a0`/`a1` and `polyfit_2d_a0`/`a2` (incl. the `_half` variants)
swapped meaning; `polyfit_2d_a1` is unchanged. Analyses using these features must be recomputed and any
interpretation re-checked. Do not mix stored feature files computed before and after this change.**

`np.polynomial.polynomial.polyfit` returns the coefficients in ascending order (constant term first), but the labels
were assigned in reverse. Now `aN` is the coefficient of `x**N` (`x` = window index 0, 1, 2, ...), i.e. `a0` is the
intercept and `a1` the slope per window.

Example, row `y = 2 + 3x` (`linefit_1d`):

|        | `linefit_a0` | `linefit_a1` |
|--------|--------------|--------------|
| before | 3 (slope)    | 2 (intercept) |
| after  | 2 (intercept) | 3 (slope)    |

Example, row `y = 1 + 2x + 3x²` (`polyfit_2d`): before `a0 = 3, a1 = 2, a2 = 1`; after `a0 = 1, a1 = 2, a2 = 3`.
For direct calls of the functions, the column order of the output also changes from `a{N}, …, a0` to `a0, …, a{N}`
(`extract_temporal_features` returns long format, where features are addressed by name and the order is irrelevant).
Hence, on main `linefit_a0` was the
**slope** and `linefit_a1` the **intercept**; for `polyfit_2d`, `a0` was the quadratic and `a2` the constant term.
The middle coefficient `polyfit_2d_a1` keeps its meaning.

`diff_head_tail` now uses the mean of the last 3 samples (`[-3:]`) as tail instead of `[-4:-1]`, which skipped the last
sample and was not symmetric to the head (`[:3]`). Example: `1..10` gives `-7` (before: `-6`). The value
changes whenever the 4th-to-last and the last sample differ. For fewer than 6 samples, head and tail overlap (for 3 or
fewer samples the result is always 0).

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
  removed as before; parity with main is pinned in `tests/test_cop_parity.py`). `CopPathZeroCrossings` and
  `CopBackwardsLeaning` are new and default to `"raise"`. `RotarySpectralAnalysis` has
  `nan_policy="propagate" | "raise"` (default `"propagate"`: NaN input gives a NaN spectrum, as before).
- `drop_incomplete: bool = False` on `SlidingWindowComputation` and `CopDistanceCalculationSlidingWindow`: by default
  the last, shorter window is kept as before; `True` only processes complete windows.
- `RotarySpectralAnalysis`: `apply(data, *, sampling_rate_hz)` next to `run`, `lowpass_cutoff_hz=None` /
  `bandpass_cutoff_hz=None` skip a filter, `normalization="density"` returns a one-sided PSD (Parseval-consistent).
  The default `normalization="legacy"` and the filter cascade are unchanged; the wide Zebris frame
  (`("cop", "both", "total", "x"/"y")` plus further columns, also with named column levels and a float `time` index)
  still works. Whether the cascade is appropriate remains open
  ([#6](https://github.com/empkins/empkins-macro/issues/6)).
- `PsdFeatureExtraction.apply` accepts several channels (`output_` indexed by `channel`, `feature`).
- `CopPathLengthCalculation(prepro_algo=...)` applies the filter (new API): it runs after the NaN handling, i.e.
  across the gaps left by `nan_policy="drop"`, and uses the `sampling_rate_hz` given to `apply`.
- Elapsed time of the `window` baseline of `CopPathZeroCrossings`/`CopBackwardsLeaning` (`reset_origin=True`) is taken
  from a datetime/timedelta index, otherwise computed from the sample position and `sampling_rate_hz`.

Legacy classes `CopDistanceCalculation`, `CopLengthCalculation`, `CopDistanceCalculationSlidingWindow` and
`PsdFeatureExtraction.run` stay (with `feature_data_`) and are thin wrappers of the new classes. They are
**deprecated in favor of the new classes**; no warning is emitted yet.

Result changes (edge cases only; all default results with finite or NaN-containing COP data are identical to main):

- `PsdFeatureExtraction` with a PSD that contains NaN (e.g. RSA of NaN data): main returned 0.0 Hz for
  `median_frequency`, `mode_frequency`, `bandwidth_95`, `f25`, `f50`, `f75` and silently dropped `total_power`,
  `mean_frequency` and `spectral_skewness` (6 rows). Now all 9 features are NaN (9 rows). The 0.0 Hz values were not
  real results.
- `PsdFeatureExtraction` with an all-zero PSD: main returned 7 rows with 0.0 values (`mean_frequency` and
  `spectral_skewness` missing); now 9 rows, `total_power = 0.0`, all other features NaN.
- Negative PSD values or a non-uniform frequency grid now raise a `ValueError` (main computed meaningless values).
- Data that are not longer than one window (`CopDistanceCalculationSlidingWindow`/`SlidingWindowComputation`): main
  raised a numpy error; now one (possibly shorter) window is processed, or a `ValueError` with
  `drop_incomplete=True`.
- `overlap_percent` is always read as percent. Values in `(0, 1]` (read as fraction by biopsykit) emit a
  `UserWarning`; `overlap_percent=1` raised on main and now means 1 %.
- `CopDistanceCalculationSlidingWindow(prepro_algo=...)` now really uses the filter output (on main the filter was
  applied but its result discarded, so `prepro_algo` had no effect). The filter runs on a clone over the COP axes of
  the whole recording, with the `sampling_rate_hz` of `apply` (overrides the filter's `fs`), before the distances and
  window sums are computed. Example on synthetic data (`cop_xy(2000)`, 60 Hz, 10 s window, 75 % overlap,
  `ButterworthFilter(N=5, Wn=10, btype="low", fs=60)`): sum of the window sums 4085.57 -> 2324.06 (-43 %), window 0:
  377.31 -> 210.40 (the size of the change depends on the data and filter; no study data were evaluated).
  **Analyses that used `prepro_algo` with this class must be recomputed.** Without `prepro_algo` nothing changes.
  Zebris exports often contain NaN; with `prepro_algo`, leading/trailing NaN rows are trimmed before filtering (they do
  not distort the time base), while NaN inside the recording raise a `ValueError` (filtering across the gaps left by
  `nan_policy="drop"` would use a wrong time base): interpolate or remove inner gaps first. Without `prepro_algo`,
  NaN rows are dropped as on main. Trimming only happens with `nan_policy="drop"`; with `"raise"` any NaN raises.
  All-NaN data raise "no valid COP samples", a recording shorter than the filter's `padlen` raises "too short for
  prepro_algo".

Fixes:

- `CopDistanceCalculationSlidingWindow` no longer assigns `self.distance_algo` inside `apply` (violated the tpcp
  contract: a constructor parameter was changed by running).

Migration notes for direct users:

- `SlidingWindowComputation`: pass the child as `algorithm=` to the constructor (it is cloned per window, never run
  itself); results are in `output_` (index level `window_index`), `windows_` (half-open sample bounds) and
  `algorithms_`.
- `PsdFeatureExtraction().apply(...)`: `output_` has a `channel` index level. Use `feature_data_` (as `run` did) or
  `droplevel("channel")` before `groupby(...).apply(...)` patterns that expect only `feature` in the index.
- `ButterworthFilter.apply(data, sampling_rate_hz=...)` overrides `fs`.
- `feature_data_` of the legacy classes no longer exists before the first `apply` (main set an empty frame in
  `__init__`).

Numerics: verified against main 271fbd5 (`tests/test_cop_parity.py`, reference `tests/data/cop_main_reference.json`):
distances, path lengths (with and without NaN rows), sliding-window sums including the last incomplete window, RSA on
the wide Zebris frame and PSD features agree to 1e-10 relative tolerance or better.
