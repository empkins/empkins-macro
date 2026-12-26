# Changelog

## Unreleased

### Added

- `MotionFeatureExtractor` (`empkins_macro.feature_extraction`): tpcp algorithm that computes generic or expert
  features from a feature dictionary (`feature_dict`, `feature_type="generic" | "expert"`). `extract(data, *, system,
  sampling_rate_hz=None)` returns `self`; the result is in `features_` and is cleared at the start of every run. It only
  orchestrates the existing feature functions, so the results are identical to calling them directly (pinned by parity
  tests). `sampling_rate_hz` follows the semantics of `sampling_rate` in `extract_expert_features` (injected into
  features that have such a parameter, conflict with the parameter dict raises a `ValueError`, no default). `system` is
  validated against `typing.get_args(MOTION_CAPTURE_SYSTEM)`, so every system known to `empkins-io` (e.g. `mediapipe`) is accepted.
- tpcp algorithms for the six expert features (`empkins_macro.feature_extraction.body_posture_expert`):
  `StaticPeriods`, `BelowThreshold`, `EuclideanDistance`, `Flexion`, `RangeOfMotion` and `AbsoluteMovement`. All
  settings are explicit constructor parameters. The action `extract(data, *, system, sampling_rate_hz=None)` stores the features
  in `features_` (format of `MotionFeatureExtractor`). The first three also give access to the detected periods
  (`periods_`: start and exclusive end in seconds), `EuclideanDistance` to the distance per sample (`distance_`).
  `StaticPeriods` has the parameter `overlap_fraction` (`0.5` = 50 %) instead of `overlap_percent`.
- `BaseMotionFeature`: base class for own motion features.
- `MotionFeatureSet`: combines named motion features, e.g. `MotionFeatureSet([("static_head", StaticPeriods(...)),
  ("generic", MotionFeatureExtractor(...))])`. Parameters are accessible individually for parameter searches
  (`set_params(features__static_head__threshold=1e-4)`), the algorithms with their results are in `algorithms_`. Two
  entries that compute the same feature raise a `ValueError`.
- `generic.__all__` lists the public generic feature functions.

### Changed

- `extract_generic_features` and `extract_expert_features` now delegate to `MotionFeatureExtractor`. Results are
  unchanged (bit-identical). They no longer modify the passed data (a `DatetimeIndex` was converted to seconds in
  place before) or the feature dictionary (`_sanitize_multicolumn_input` replaced `param_dict[channel]` in place),
  and an unknown feature name raises a `ValueError` instead of an `AssertionError`. An unknown `system` now raises a
  `ValueError` (before it was passed on to the feature functions).
- The generic feature functions are now specified once in a private registry
  (`empkins_macro.feature_extraction._registry`: calculator, output label and FFT aggregates per feature) instead of 21
  duplicated function bodies. The public functions in `generic` keep their names, signatures and results (bit-identical,
  pinned by a reference generated before the change); `MotionFeatureExtractor` uses the same execution path. Within one
  extraction run the column selection of identical `data_format`/`param_dict` is validated and resolved only once; the
  order of the output rows is unchanged. The public generic functions now have complete type hints and NumPy docstrings.

- The expert feature functions (`static_periods`, `below_threshold`, `euclidean_distance`, `flexion`,
  `range_of_motion`, `absolute_movement`) are thin wrappers around the new algorithms. Names, signatures, `suffix` and
  results are unchanged (identical values, pinned by a reference generated before the change), nothing has to be
  recomputed. Differences:
  - Unknown keyword arguments, e.g. typos, and additional body parts of `flexion` are still ignored, but now with a
    `UserWarning`.
  - `flexion` and `range_of_motion` accept a plain string as `body_part`. Before, only its first letter was used:
    `flexion` raised a `KeyError`, `range_of_motion` returned the correct value with the wrong label (`"H"` instead of
    `"Head"`).
  - An unknown `system` raises a `ValueError` in all functions (before a `KeyError`, or it was ignored).
  - Documented, not changed: `min_distance_cutoff` of `euclidean_distance` and `data_format` of `absolute_movement`
    have no effect on the values.

### ⚠️ Gait and TUG: tpcp actions (breaking API)

`StrideDetection` and `TUG` no longer compute in the constructor. They are tpcp algorithms: the constructor only stores
parameters, actions return `self`, results are attributes with a trailing underscore and are removed at the start of
every action and after a failed run (`clone()` works, constructor parameters are never modified). The sampling rate is
an explicit argument. They derive from a private `_AlgorithmWithResults` and deliberately do **not** use the COP
`apply`/`output_` contract; `BaseAlgorithm` is unchanged (it now inherits the result lifecycle `_clear_results` from
that private base).

- `StrideDetection(turning_threshold_deg=5.0, max_stride_time_sec=2.0, event_distance_m=0.4,
  event_prominence_m=0.2, quaternion_order="xyzw")` with actions `detect(data, *, sampling_rate_hz)`
  (strides and walking bouts only) and `extract(data, *, sampling_rate_hz)` (also the features). The public method
  `calc_spatio_temporal_features` was removed; use `extract`.
  Results: `data_`, `sampling_rate_hz_`, `stride_events_`, `walking_bouts_`, `features_`.
- `TUG(movement_threshold=0.05, smoothing_window_samples=20, stride_threshold_m=0.4, quaternion_order="xyzw")` with
  the action `extract(data, *, sampling_rate_hz)`. The public method `TUG.extract_tug_features` was removed; use
  `extract`. Results: `data_`, `sampling_rate_hz_`, `start_`, `end_`, `features_`. `TUG` is exported from
  `empkins_macro.feature_extraction.tug`.
- **Breaking:** `extract_spatio_temporal_features(data, feature_dict=None, *, sampling_rate_hz)` and
  `extract_tug_features(data, *, sampling_rate_hz)` require the sampling rate (keyword-only, no default; omitting it
  raises a `TypeError`). Main assumed 60 Hz silently (and `extract_spatio_temporal_features` crashed anyway). An
  unknown feature name raises a `ValueError` instead of an `AssertionError`.
- Input is validated: DataFrame, finite positive rate, strictly increasing and finite time index (a `DatetimeIndex` is
  converted to seconds since the first sample), valid thresholds. The time index is **not** required to be uniform:
  a `UserWarning` is issued only if the sample spacing deviates by more than 1 % from `1 / sampling_rate_hz`
  (median, as for the expert features, **and** mean spacing, so that timestamps rounded to milliseconds, e.g. 16/17 ms
  at 60 Hz, do not warn). Input data are never modified. Rounded or jittered timestamps (the MVNX reader gives integer
  milliseconds / 1000, which is not a regular grid at 60, 120 or 240 Hz) are supported: the stride event times are
  converted to sample positions by their position in the time index, not by `time * sampling_rate`.
  Dropped frames are not repaired: `StrideDetection.extract` issues a `UserWarning` if the index
  has a gap larger than 1.5 sample periods, because the position-based `gait_velocity` and `cadence` are biased then
  (e.g. +11 % if every 10th frame is missing); interpolate missing frames first.
- Orientation columns named `x`, `y`, `z`, `w` are selected by name; unnamed columns (`q0` ... `q3` of the MVNX reader)
  are read positionally as `xyzw` (as before) or as `wxyz` with `quaternion_order="wxyz"`.
- The `print` of the stride count was removed.

Migration:

| Before | Now |
| --- | --- |
| `sd = StrideDetection(data); sd.calc_spatio_temporal_features(sampling_rate=60); sd.features` | `sd = StrideDetection().extract(data, sampling_rate_hz=60); sd.features_` |
| `sd._min_vel_event_list`, `sd._sequence_list` | `sd.stride_events_`, `sd.walking_bouts_` |
| `sd.data` | `sd.data_` |
| `t = TUG(data); t.extract_tug_features(); t.features, t.start, t.end` | `t = TUG().extract(data, sampling_rate_hz=60); t.features_, t.start_, t.end_` |
| `extract_spatio_temporal_features(data)` / `extract_tug_features(data)` | `extract_spatio_temporal_features(data, sampling_rate_hz=60)` / `extract_tug_features(data, sampling_rate_hz=60)` (required) |

Result changes (verified against main 271fbd5 on synthetic, deterministic data with
`tests/data/generate_gait_tug_main_reference.py`; main does not run on pandas 2, see below):

- Main raised `AttributeError: 'DataFrame' object has no attribute 'append'` for **every** input with at least one
  stride (`DataFrame.append` was removed in pandas 2; used by `_cut_data` and `_get_gait_sequence`). Replaced by
  `pd.concat` (same semantics: `loc[start:end]` is inclusive; no sequences give an empty frame). With `append`
  restored, all gait features, stride events (`start`, `end`, `tc`, `ic`, `min_vel`, `pre_ic`) and the TUG features,
  `start` and `end` of the new code are **identical to main (max. absolute and relative deviation 0.0)** for the
  single-bout (60 and 100 Hz), two-bout and two TUG cases (and, for the stride events, the 1.07 s case); see
  `tests/test_gait_tug_parity.py`.
- Only deviation of the values: the `end` of the last of several walking bouts was `NaN` on main under pandas 2
  (`sequ.iloc[-1]["end"] = ...` is a no-op chained assignment). Now it is the end of the last stride (two-bout case,
  left/right: `NaN` -> 19.25 s / 18.75 s). `features_` does not depend on the bouts and is unaffected.
- Data without any stride: main raised `ValueError: Columns must be same length as key`; now `features_` is an empty
  frame with the usual index/column names and the high-level function returns an empty frame.
- TUG without movement: main raised a numpy `argmax` error; now `ValueError: No TUG movement interval detected`. Missing
  standing transition or fewer than two step peaks raise a clear `ValueError` (main: `IndexError`).
- Sample positions for gaitmap: main passed `time * sampling_rate` as event samples, and gaitmap casts `ic - start` to
  `Int64`. On a time index that is not exactly `k / sampling_rate` (millisecond-rounded timestamps, nanosecond
  datetimes, a stride period that is not a whole number of samples such as 1.07 s) that cast raised `TypeError:
  cannot safely cast non-equivalent object to int64` in main's `calc_spatio_temporal_features`. All event times are labels of
  the time index, so they are now converted by index position. On an exact grid starting at 0 the positions are
  identical to `time * sampling_rate`, so the results above are unchanged. The synthetic case with a 1.07 s stride
  period is stored in the reference as well: main crashes in the feature calculation there, its stride events are
  reproduced exactly and the stride times are within one sample of 1.07 s.

Fixed:

- `torso_bounce` (`body_posture_gait`) raised `TypeError: _apply_func_per_group() missing ... 'system'` and was not
  importable from `body_posture_gait` (`__init__` imported `_torso_bounce` but exported `torso_bounce`). It now takes
  `system` (default `"xsens"`), is exported, and returns the mean vertical (`z`) velocity per body part and channel
  (before: a mis-indexed `data["T8"]["vel"]["z"]`; the feature name is now `torso_bounce`, not `abs_max`).

Not changed: all COP code, tests and results (`path_length_mm`, `cop_main_reference.json`); `MotionFeatureExtractor`,
`extract_generic_features` and `extract_expert_features`.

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
