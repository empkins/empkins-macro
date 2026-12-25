# Changelog

## Unreleased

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
