# Changelog

## Unreleased

### ⚠️ Numerical change: event durations and sampling rate (closes #2)

**Features computed with older versions must be recomputed.** This changes the numerical results of
`static_periods`, `below_threshold` and `euclidean_distance` for every recording, not only for edge cases.

- Event durations are computed from half-open intervals `[start, end)` in seconds: an event that consists of a single
  sample lasts `1 / sampling_rate`. Before, the end was the time of the last sample *inside* the event, so every
  duration was one sample too short. For several body parts, `static_periods` additionally lost one more sample per
  event in the intersection; it is now a mask AND.
- The real sampling rate is used for `count_per_min`, `ratio_percent` and the recording length. Before, a hard-coded
  60 Hz was used for the recording length in all three functions, so `count_per_min` and `ratio_percent` were wrong by
  the factor `60 / sampling_rate` for every non-60-Hz recording (for 10 Hz data ratios above 100 % were possible).
- **API:** `sampling_rate` (Hz) is now a required parameter of `below_threshold` and `euclidean_distance` (second
  positional parameter after `body_part`, as already in `static_periods`) and of the helpers
  `start_end_array_indices_to_time` and `compute_params_from_start_end_time_array`. There is no silent 60 Hz default
  anymore; a missing sampling rate raises a `TypeError`, a non-positive or non-finite one a `ValueError`. If the
  index of the data is in seconds (or datetime/timedelta) and both its median and its mean sample spacing deviate by
  more than 1 % from `1 / sampling_rate`, a `UserWarning` is issued (timestamps rounded to milliseconds do not warn).
- `extract_expert_features` has a new optional parameter `sampling_rate`. It is passed to every feature function that
  has a `sampling_rate` parameter (`static_periods`, `below_threshold`, `euclidean_distance`) unless the parameter dict
  of the feature already contains it; differing values raise a `ValueError`. Migration:

  ```python
  extract_expert_features(data, feature_dict, system="xsens", sampling_rate=60)
  # or per feature: {"euclidean_distance": {"body_part": [...], "sampling_rate": 60}}
  ```

  Dicts that contain a placeholder string for `sampling_rate` must still have it replaced (or removed), otherwise the
  conflict check raises a `ValueError`.
- `start_end_array_indices_to_time` no longer modifies its input array and validates its input.

Example (one 2 s event in a 10 s recording; before / after):

| Sampling rate | duration (s) | ratio_percent | count_per_min |
| ------------- | ------------ | ------------- | ------------- |
| 10 Hz         | 1.90 → 2.00  | 114.0 → 20.0  | 36 → 6        |
| 30 Hz         | 1.97 → 2.00  | 39.3 → 20.0   | 12 → 6        |
| 60 Hz (Xsens) | 1.98 → 2.00  | 19.8 → 20.0   | 6 → 6         |
| 100 Hz        | 1.99 → 2.00  | 11.9 → 20.0   | 3.6 → 6       |

Old `count_per_min` and `ratio_percent` are scaled by `60 / sampling_rate` (the old recording length was `n / 60`
instead of `n / fs`). For 60-Hz data (Xsens) only the half-open ends remain: each duration grows by `1 / 60 s`
(about 17 ms), so `ratio_percent`, `max/mean_duration_sec` increase slightly, `count_per_min` is unchanged, and
`static_periods` over several body parts additionally gains the previously lost sample per event.

### ⚠️ Result correction: NaN and constant-zero signals in `below_threshold` and `euclidean_distance` (closes #3)

**Features of recordings with NaN or constant-zero signals must be recomputed.** Recordings without them are unchanged
by this correction.

- `euclidean_distance` (also in `base_functions`): a single NaN no longer removes the whole axis. The distance is NaN
  only for the affected samples. An axis that exists for only one body part gives NaN distances instead of 0.
- `below_threshold`: the maximum ignores NaN samples.
- `count_per_min` and `ratio_percent` of both functions refer to the duration of the valid samples (for several body
  parts: samples that are valid for all of them) instead of the whole recording. NaN samples split periods.
  `static_periods` still uses the whole recording length.
- All features are NaN (instead of 0 % or 100 %) if the result is undefined: no valid sample, or a constant-zero signal
  in `below_threshold` (its threshold is relative to the maximum). For several body parts, one such part is enough.
- Unchanged: a constant non-zero signal in `below_threshold` is never below its threshold (0 %), and a constant distance
  in `euclidean_distance` is compared with the absolute threshold as usual. Missing body parts or channels still raise
  a `KeyError`.
- `clean_features` drops NaN features, so affected recordings may now be dropped there instead of contributing 0 values.

Example (10 s at 10 Hz, one 3 s event; before / after, with the sampling rate correction above already applied):

| Input                                          | mean distance | ratio_percent | count_per_min |
| ---------------------------------------------- | ------------- | ------------- | ------------- |
| `below_threshold`, one NaN outside the event    | -             | 0 → 30.3      | 0 → 6.06      |
| `below_threshold`, one NaN inside the event     | -             | 0 → 29.3      | 0 → 12.12     |
| `below_threshold`, constant zero or all NaN     | -             | 0 → NaN       | 0 → NaN       |
| `euclidean_distance`, one NaN outside the event | 0 → 71.2      | 100 → 30.3    | 6 → 6.06      |
| `euclidean_distance`, one NaN inside the event  | 0 → 72.2      | 100 → 29.3    | 6 → 12.12     |
| `euclidean_distance`, all NaN                   | 0 → NaN       | 100 → NaN     | 6 → NaN       |

### ⚠️ Result correction: `fft_aggregated` / `fft_aggregated_nan_safe` on multi-axis data

Affected feature names: `fft_aggregated_centroid`, `fft_aggregated_variance`, `fft_aggregated_skew` and
`fft_aggregated_kurtosis`, produced by the generic features `fft_aggregated` and `fft_aggregated_nan_safe`
and the `*_norm` variants (see below).

- **Before:** `np.nansum(data, axis=0) != 0` was evaluated on all axes at once. For more than one axis it raised, the
  slice was skipped, and `extract_generic_features` ended in `ValueError: No objects to concatenate` (reproduced with a
  3-axis `vel` slice: crash for `fft_aggregated`, `fft_aggregated_nan_safe` and any combination with other features).
  Single-axis data worked.
- **Now:** the aggregate is computed per axis and yields one row per axis (x, y, z). Values are pinned against an
  independent numpy reference.
- `fft_aggregated(data, param)` returns exactly one aggregate per call (default `"centroid"`); passing several raises
  a `ValueError` instead of silently returning only the first. The generic wrappers still call it once per aggregate.
- NaN is returned if an axis is empty, contains non-finite values or is all zero.
- `fft_aggregated_nan_safe` uses the longest section in which **all** axes are finite (before: only the first column
  was inspected).
- `fft_aggregated_nan_safe`: data containing infinite values now yields a value (computed on the longest all-finite
  section) instead of NaN, and data without any finite section yields NaN instead of crashing.
- `fft_aggregated_norm` and `fft_aggregated_norm_nan_safe` now also require exactly one aggregate (before, several
  were accepted and only the first was used silently). Values for one aggregate are identical to before
  (e.g. centroid 9.23071598111995 on the test signal). `fft_aggregated_norm_nan_safe` uses the same
  longest-all-finite-section selection: empty or all-NaN data yields NaN instead of an `argmax` crash, and rows with
  infinite values are excluded.
- `fft_aggregated_kurtosis` follows tsfresh's formula, which is not the standardized fourth moment.
- Single-axis data that already worked is numerically unchanged (e.g. centroid 14.966293601942013 before and after),
  with one exception: a signal whose samples sum to exactly 0 used to give NaN and now gives its value (e.g.
  `[1, -1] * 32` -> centroid `32.0`; a sine with an integer number of periods sums to ~1e-15, not exactly 0, and was
  already computed).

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

**Features computed with older versions must be recomputed.** This correction alone leaves recordings with at least one
detected period unchanged (verified with regression tests against BioPsyKit 0.13.2); those results change through the
correction above.

Related follow-up issue: [#3](https://github.com/empkins/empkins-macro/issues/3) (NaN and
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

Fixes:

- `CopDistanceCalculationSlidingWindow` no longer assigns `self.distance_algo` inside `apply` (violated the tpcp
  contract: a constructor parameter was changed by running).

Known issue (unchanged, to be fixed separately): `prepro_algo` of `CopDistanceCalculationSlidingWindow` is applied but
its output is discarded, so it has no effect on the result. Kept for parity with main.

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
