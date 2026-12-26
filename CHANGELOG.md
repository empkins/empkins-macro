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

### ⚠️ Postural sway: uniform tpcp algorithms (breaking API change, windowed COP results change)

All postural-sway algorithms now share one interface: configuration in the constructor,
`apply(data, *, sampling_rate_hz=...)` returns `self`, the result is in `output_`. No state is kept between runs, child
algorithms are cloned and constructor parameters are never changed. **The old classes, `run` methods and result names
were removed without a compatibility layer:**

| Removed | Use instead |
|---|---|
| `CopDistanceCalculation`, `feature_data_["distance"]` | `CopSamplewiseDistanceCalculation`, single column of `output_` |
| `CopLengthCalculation`, `feature_data_["path_length"]` | `CopPathLengthCalculation`, `output_["data"]` (row `path_length_mm`) |
| `CopDistanceCalculationSlidingWindow`, `feature_data_["distance_sum"]` | `SlidingWindowComputation(algorithm=CopPathLengthCalculation(), window_size_sec=..., overlap_percent=...)`, `output_["data"]` (see result changes) |
| `RotarySpectralAnalysis().run(data, rate)`, `rsa_data_` | `.apply(data, sampling_rate_hz=rate)`, `output_` |
| `PsdFeatureExtraction().run(psd, label)`, `feature_data_["value"]` | `.apply(psd, label=label)`, `output_["data"]` (additional index level `channel`) |

New public classes:

- `empkins_macro.feature_extraction.BaseAlgorithm`: base class with the common interface.
- `postural_sway.SlidingWindowComputation`: child algorithm in the constructor (tunable via `algorithm__<param>`),
  cloned for every window; results in `output_` (index level `window_index`), `windows_` (half-open sample bounds) and
  `algorithms_`. `drop_incomplete=True` only processes complete windows (default: the last, shorter window is kept).
- `postural_sway.cop_path`: `CopSamplewiseDistanceCalculation`, `CopPathLengthCalculation`, `CopPathZeroCrossings`,
  `CopBackwardsLeaning`.

New options (defaults reproduce the previous behavior):

- `nan_policy="drop" | "raise"` on the COP classes (default `"drop"`: NaN rows are removed). `CopPathZeroCrossings` and
  `CopBackwardsLeaning` are new and default to `"raise"`. `RotarySpectralAnalysis` has
  `nan_policy="propagate" | "raise"` (default `"propagate"`: NaN input gives a NaN spectrum).
- `RotarySpectralAnalysis`: `lowpass_cutoff_hz=None` / `bandpass_cutoff_hz=None` skip a filter,
  `normalization="density"` returns a one-sided PSD (Parseval-consistent). The default `normalization="legacy"` and the
  filter cascade are unchanged; whether the cascade is appropriate remains open
  ([#6](https://github.com/empkins/empkins-macro/issues/6)).
- `PsdFeatureExtraction.apply` accepts several channels (`output_` indexed by `channel`, `feature`).
- `ButterworthFilter.apply(data, sampling_rate_hz=...)` overrides `fs`.
- Elapsed time of the `window` baseline of `CopPathZeroCrossings`/`CopBackwardsLeaning` (`reset_origin=True`) is taken
  from a datetime/timedelta index, otherwise computed from the sample position and `sampling_rate_hz`.

**Result changes. Windowed COP path lengths, in particular all results computed with `prepro_algo`, must be
recomputed; do not mix them with stored values:**

- **`prepro_algo` had no effect before.** `CopDistanceCalculationSlidingWindow(prepro_algo=...)` applied the filter but
  discarded its output, i.e. all windowed distances were computed on unfiltered data. Example on synthetic data
  (`cop_xy(2000)`, 60 Hz, 10 s window, 75 % overlap, `ButterworthFilter(N=5, Wn=10, btype="low", fs=60)`), sum of the
  window sums: 4085.57 before; now 2320.82 if the whole recording is filtered before windowing (recommended, no filter
  edge effects in the windows) and 2323.67 with `CopPathLengthCalculation(prepro_algo=...)` as child, which filters
  every window separately (-43 % each; the size depends on the data and filter).
- **Without filter, the value of a window no longer contains the step from the last sample before the window** (the old
  class calculated the distances before windowing). Same example without filter: 4085.57 -> 4078.96 (-0.16 %); with 2 s
  windows on `cop_xy()`: 1022.81 -> 1014.04 (-0.86 %, up to 2.2 % in a single window).
- **Windows are cut from the original samples.** The old class removed NaN rows first, which shortened the time axis.
  Example (`with_nan(cop_xy())`, 5 of 500 rows with NaN, 2 s windows): 1024.95 -> 1010.92 (-1.37 %, including the
  boundary step). With `data.dropna()` as input the windows are the same as before.
- `prepro_algo` with NaN: leading/trailing NaN rows are trimmed before filtering (`nan_policy="drop"`), NaN inside the
  recording raise a `ValueError` (filtering across gaps would use a wrong time base): interpolate the gaps first. Data
  shorter than the `padlen` of the filter and data without valid samples raise a clear `ValueError`.
- `PsdFeatureExtraction` with a PSD that contains NaN (e.g. RSA of NaN data): before, 0.0 Hz for `median_frequency`,
  `mode_frequency`, `bandwidth_95`, `f25`, `f50`, `f75`, while `total_power`, `mean_frequency` and `spectral_skewness`
  were silently dropped (6 rows). Now all 9 features are NaN (9 rows). The 0.0 Hz values were not real results.
- `PsdFeatureExtraction` with an all-zero PSD: before, 7 rows with 0.0 values (`mean_frequency` and
  `spectral_skewness` missing); now 9 rows, `total_power = 0.0`, all other features NaN.
- Negative PSD values or a non-uniform frequency grid now raise a `ValueError` (before: meaningless values).
- Data that are not longer than one window: before, a numpy error; now one (possibly shorter) window is processed, or a
  `ValueError` with `drop_incomplete=True`.
- `overlap_percent` is always read as percent. Values in `(0, 1]` (read as fraction by biopsykit) emit a
  `UserWarning`; `overlap_percent=1` raised before and now means 1 %.

Unchanged, verified against main 271fbd5 (`tests/test_cop_parity.py`, reference `tests/data/cop_main_reference.json`):
sample-wise distances and total path lengths (with and without NaN rows), RSA on the wide Zebris frame and PSD features
agree to 1e-10 relative tolerance or better. Windowed path lengths agree after subtracting the boundary step.
