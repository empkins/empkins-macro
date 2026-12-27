# Changelog

## Unreleased

### Overview: which results must be recomputed

"Old" refers to all versions before the changes in this section (last commit: 9abb46b). Do not mix old and new values of
the affected features. Everything that is derived from them, e.g. temporal-change features or differences to a baseline,
must be recomputed as well.

| Features | Affected recordings | Reason (section below) |
| --- | --- | --- |
| `static_periods` | all | event durations and sampling rate; no period detected |
| `below_threshold`, `euclidean_distance` | all | event durations and sampling rate; no period detected; NaN and constant-zero signals |
| `linefit_*`, `polyfit_2d_*` | all | swapped coefficient labels: same names, different meaning (`polyfit_2d_a1` is unchanged) |
| `diff_head_tail` of `extract_temporal_features` | all | the last window was ignored |
| `linefit_*`, `polyfit_2d_*` | any feature infinite in any window | results of all other features were missing |
| all temporal-change features except `max_min` and `percent_dec` | windows combined with `pd.concat` in unsorted order | windows were not sorted |
| COP path length in sliding windows | all; by far the largest change with `prepro_algo` | the filter had no effect; step before each window |
| rotary spectral analysis (`PSD_CW`, `PSD_CCW`) and all features computed from it | all | filters removed almost all of the sway; new method |
| `spectral_skewness` | all | moments were neither central nor normalized |
| other PSD features of COP data | PSD with NaN or only zeros | placeholder values of 0 |
| `fft_aggregated`, `fft_aggregated_nan_safe` | several axes: crashed before, so there are no old values. One axis: only signals with infinite values or a sum of exactly 0 | aggregate per axis |
| `zero_crossings`, `mean_crossings_norm` | missing samples (NaN) | a gap added up to two crossings |
| `fft_aggregated_norm_nan_safe` | only signals with infinite values | selection of the section |
| all gait features | all Xsens (MVNX) recordings; `ic_angle`, `tc_angle` and `turning_angle` of every stride, the means of all others through turning strides | order of the quaternion components |
| `swing_time`, `stance_time`, `tc_angle`, `ic_angle`; slightly also `stride_time`, `gait_velocity`, `cadence` | all Xsens (MVNX) recordings | initial and terminal contacts from the foot contacts |

Not affected by corrections: all other generic features, `flexion`, `range_of_motion`, `absolute_movement`, COP
sample-wise distances and total path length, and the metrics in `utils`. TUG features of MVNX data are also unchanged.
The old gait code did not run with pandas 2 for recordings with strides.

### ⚠️ Breaking: motion features are configured as classes, the function API was removed

The generic and expert motion features are now tpcp algorithms that are combined in a `MotionFeatureSet`, in Python or
in a YAML file (see "Added"). **The following functions and modules were removed without a compatibility layer:**

| Removed | Use instead |
| --- | --- |
| `extract_generic_features`, `extract_expert_features` | `MotionFeatureSet` |
| `empkins_macro.feature_extraction.generic` with its functions (`mean`, `std_norm`, `fft_aggregated`, ...) | `GenericFeatures(features=["mean", "std_norm", ...])` |
| `static_periods`, `below_threshold`, `euclidean_distance`, `flexion`, `range_of_motion`, `absolute_movement` in `body_posture_expert` | `StaticPeriods`, `BelowThreshold`, `EuclideanDistance`, `Flexion`, `RangeOfMotion`, `AbsoluteMovement` |

Migration (before / after):

```python
hands = ["LeftHand", "RightHand"]
static = {"static_periods": {"data_format": "mvnx_segment", "channel": "vel", "body_part": hands, "sampling_rate": 60}}
mean = {"mean": {"data_format": "mvnx_segment", "param_dict": {"vel": hands}}}
features = pd.concat([extract_expert_features(data, static, "xsens"), extract_generic_features(data, mean, "xsens")])
```

```python
hands = ["LeftHand", "RightHand"]
static = StaticPeriods(data_format="mvnx_segment", channel="vel", body_parts=[hands])  # both hands as one group
mean = GenericFeatures(["mean"], data_format="mvnx_segment", channels=["vel"], body_parts=hands)  # two results
feature_set = MotionFeatureSet([("static_hands", static), ("mean_hands", mean)])
features = feature_set.extract(data, system="xsens", sampling_rate_hz=60).features_
```

The README contains the same migration for configuration files and a table of the changed parameters.

**The API change alone does not change any result:** values, index and labels of the features are the same (pinned by
references generated with the old functions). Results do change by the corrections listed below, which require
recomputing the features. Differences in behavior:

- The options `suffix` and `axis` (label only; `Flexion` still has `axis`) were removed, so the labels are always the
  default ones. `min_distance_cutoff` of `euclidean_distance` and `data_format` of `absolute_movement` never had an
  effect and were removed as well.
- Unknown parameters, e.g. typos, raise an error. Before, the expert feature functions ignored them silently.
- An unknown feature or `system` raises a `ValueError`.
- The passed data are not modified. Before, a `DatetimeIndex` was converted to seconds in place.
- Two entries that compute the same feature (same labels), e.g. `static_periods` with two thresholds, raise a
  `ValueError` instead of returning rows that cannot be distinguished. Run the feature set once per setting.
- A body part, channel or data format that is missing in the data raises a `ValueError` that lists the available names
  (before mostly a `KeyError`). This includes groups in which only some body parts have the channel: the generic features
  and `absolute_movement` were silently computed from the remaining body parts before.
- Errors in a `MotionFeatureSet` start with the name of the failing feature.
- `Flexion` raises a `ValueError` for a group of joints. Before, only the first one was used.

`extract_spatio_temporal_features`, `extract_tug_features`, `extract_temporal_features`, `clean_features`,
`relative_to_baseline` and `condition_difference` are not affected by this change (see the sections below for their other
changes).

### Added

- `MotionFeatureSet`: combines named motion features, e.g. `MotionFeatureSet([("static_head", StaticPeriods(...)),
  ("velocity", GenericFeatures(...))])`. Parameters are accessible individually for parameter searches
  (`set_params(features__static_head__threshold=1e-4)`), the algorithms with their results are in `algorithms_`.
- `MotionFeatureSet.from_config` and `MotionFeatureSet.to_config`: define a feature set in a YAML file (or a mapping) and
  write the settings of an existing one, including all defaults. YAML anchors and merges can be used for shared
  parameters. Files are read according to YAML 1.2 (`5e-5` is a number, `yes`/`no`/`on`/`off` are strings); duplicate
  keys, unknown types and unknown or missing parameters raise an error that names the feature and the file. See
  "Configuration file" in the README.
- tpcp algorithms for the six expert features (`empkins_macro.feature_extraction.body_posture_expert`):
  `StaticPeriods`, `BelowThreshold`, `EuclideanDistance`, `Flexion`, `RangeOfMotion` and `AbsoluteMovement`. All
  settings are explicit constructor parameters. The action `extract(data, *, system, sampling_rate_hz=None)` stores the
  features in `features_`.
  - `body_parts` is always a list and every element gives its own result: a body part (`"Head"`), a named group
    (`"Trunk"`), or an inner list as one group (`["LeftHand", "RightHand"]`, label `LeftHand_RightHand`). Example:
    `StaticPeriods(body_parts=["Head", "Trunk", ["LeftHand", "RightHand"]])`. `AbsoluteMovement` uses `["TotalBody"]`
    for all body parts.
  - `EuclideanDistance` has the parameter `pairs` instead, e.g. `pairs=[["LeftHand", "RightHand"], ["LeftHand",
    "Head"]]`.
  - `Flexion` and `RangeOfMotion` only accept single joints; a group raises a `ValueError`.
  - `StaticPeriods`, `BelowThreshold` and `EuclideanDistance` give access to the detected periods: `periods_` with
    `start` and exclusive `end` in seconds and the index levels `body_part` and `period`. `EuclideanDistance` also
    provides the distance per sample (`distance_`, one column per pair).
  - `StaticPeriods` has the parameter `overlap_fraction` (`0.5` = 50 %) instead of `overlap_percent`.
- `GenericFeatures`: tpcp algorithm for the generic features, e.g. `GenericFeatures(["mean_norm", "std_norm"],
  data_format="mvnx_segment", channels=["vel", "acc"], body_parts=["Head", "Trunk", ["LeftHand", "RightHand"]])`. Every
  feature is computed for every channel and every element of `body_parts`; the features of a group are averaged over its
  body parts. The docstring lists all features. It has the same `extract` action as the expert features.
  - Features that write the same rows (e.g. `fft_aggregated` and `fft_aggregated_nan_safe`) raise a `ValueError`.
  - A feature that cannot be computed at all (e.g. only missing values) is reported on `stderr` and skipped if other
    features give results. A `ValueError` is raised only if nothing can be computed.
- `BaseMotionFeature`: base class for own motion features.
- `TemporalChangeFeatures`: tpcp algorithm for the changes of features over consecutive windows, e.g.
  `TemporalChangeFeatures(["linefit_1d", "max_min"]).extract(features).features_`. The parameter `window_level` is the
  name of the index level with the windows (default: `window_count`). The docstring lists all features. Results that
  cannot be computed are NaN.
- `relative_to_baseline` and the metric functions in `empkins_macro.utils._metrics` (`min_max`, `diff_head_tail`,
  `average_decrease`, `percent_decrease`, `approximation_2d`, `slope`) have a new optional parameter
  `participant_level`: the name of the index level with the participant IDs. Default: `participant`.

### Changed: `extract_temporal_features`

The function is deprecated (see "Deprecated") and now calls `TemporalChangeFeatures`. Its values, index and row order are the same
as before (pinned by a reference generated with the old function), including that NaN results are dropped, except for
the corrections in "Result correction: infinite values and window order". Invalid input raises a `ValueError` or
`TypeError` that describes the problem:

- An unknown feature raises a `ValueError` (before: `AssertionError`).
- A feature that is listed twice raises a `ValueError` (before: duplicate rows).
- Data with several value columns raise a `ValueError`. Before, the columns were silently treated as additional windows.

### ⚠️ Gait and TUG: tpcp actions (breaking API)

`StrideDetection` and `TUG` no longer compute in the constructor. They are tpcp algorithms: the constructor only stores
parameters, actions return `self`, results are attributes with a trailing underscore and are removed at the start of
every action and after a failed run (`clone()` works, constructor parameters are never modified). The sampling rate is
an explicit argument. They derive from a private `_AlgorithmWithResults` and deliberately do **not** use the COP
`apply`/`output_` contract; `BaseAlgorithm` is unchanged (it now inherits the result lifecycle `_clear_results` from
that private base).

- `StrideDetection(turning_threshold_deg=5.0, max_stride_time_sec=2.0, event_distance_m=0.4,
  event_prominence_m=0.2, quaternion_order="wxyz")` with actions `detect(data, *, sampling_rate_hz)`
  (strides and walking bouts only) and `extract(data, *, sampling_rate_hz)` (also the features). The public method
  `calc_spatio_temporal_features` was removed; use `extract`.
  Results: `data_`, `sampling_rate_hz_`, `stride_events_`, `walking_bouts_`, `features_`.
- `TUG(movement_threshold=0.05, smoothing_window_samples=20, stride_threshold_m=0.4, quaternion_order="wxyz")` with
  the action `extract(data, *, sampling_rate_hz)`. The public method `TUG.extract_tug_features` was removed; use
  `extract`. Results: `data_`, `sampling_rate_hz_`, `start_`, `end_`, `features_`. `TUG` is exported from
  `empkins_macro.feature_extraction.tug`.
- **Breaking:** `extract_spatio_temporal_features(data, feature_dict=None, *, sampling_rate_hz)` and
  `extract_tug_features(data, *, sampling_rate_hz)` require the sampling rate (keyword-only, no default; omitting it
  raises a `TypeError`). The old version assumed 60 Hz silently (and `extract_spatio_temporal_features` crashed anyway). An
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
  are read positionally as `wxyz` (scalar first, the order of MVNX files; before: `xyzw`, see the next section) or as
  `xyzw` with `quaternion_order="xyzw"`.
- The `print` of the stride count was removed.

Migration:

| Before | Now |
| --- | --- |
| `sd = StrideDetection(data); sd.calc_spatio_temporal_features(sampling_rate=60); sd.features` | `sd = StrideDetection().extract(data, sampling_rate_hz=60); sd.features_` |
| `sd._min_vel_event_list`, `sd._sequence_list` | `sd.stride_events_`, `sd.walking_bouts_` |
| `sd.data` | `sd.data_` |
| `t = TUG(data); t.extract_tug_features(); t.features, t.start, t.end` | `t = TUG().extract(data, sampling_rate_hz=60); t.features_, t.start_, t.end_` |
| `extract_spatio_temporal_features(data)` / `extract_tug_features(data)` | `extract_spatio_temporal_features(data, sampling_rate_hz=60)` / `extract_tug_features(data, sampling_rate_hz=60)` (required) |

Result changes (verified against the old version, commit 271fbd5, on synthetic, deterministic data with
`tests/data/generate_gait_tug_main_reference.py`; the old version does not run on pandas 2, see below):

- The old version raised `AttributeError: 'DataFrame' object has no attribute 'append'` for **every** input with at least one
  stride (`DataFrame.append` was removed in pandas 2; used by `_cut_data` and `_get_gait_sequence`). Replaced by
  `pd.concat` (same semantics: `loc[start:end]` is inclusive; no sequences give an empty frame). With `append`
  restored, all gait features, stride events (`start`, `end`, `tc`, `ic`, `min_vel`, `pre_ic`) and the TUG features,
  `start` and `end` of the new code are **identical to the old version (max. absolute and relative deviation 0.0)** for the
  single-bout (60 and 100 Hz), two-bout and two TUG cases (and, for the stride events, the 1.07 s case); see
  `tests/test_gait_tug_parity.py`.
  Exceptions are the foot angles, turning strides and contacts, see the next two sections.
- Only deviation of the values: the `end` of the last of several walking bouts was `NaN` in the old version under pandas 2
  (`sequ.iloc[-1]["end"] = ...` is a no-op chained assignment). Now it is the end of the last stride (two-bout case,
  left/right: `NaN` -> 19.25 s / 18.75 s). `features_` does not depend on the bouts and is unaffected.
- Data without any stride: the old version raised `ValueError: Columns must be same length as key`; now `features_` is an empty
  frame with the usual index/column names and the high-level function returns an empty frame.
- TUG without movement: the old version raised a numpy `argmax` error; now `ValueError: No TUG movement interval detected`. Missing
  standing transition or fewer than two step peaks raise a clear `ValueError` (before: `IndexError`).
- Sample positions for gaitmap: the old version passed `time * sampling_rate` as event samples, and gaitmap casts `ic - start` to
  `Int64`. On a time index that is not exactly `k / sampling_rate` (millisecond-rounded timestamps, nanosecond
  datetimes, a stride period that is not a whole number of samples such as 1.07 s) that cast raised `TypeError:
  cannot safely cast non-equivalent object to int64` in the old `calc_spatio_temporal_features`. All event times are labels of
  the time index, so they are now converted by index position. On an exact grid starting at 0 the positions are
  identical to `time * sampling_rate`, so the results above are unchanged. The synthetic case with a 1.07 s stride
  period is stored in the reference as well: the old version crashes in the feature calculation there, its stride events are
  reproduced exactly and the stride times are within one sample of 1.07 s.

Fixed:

- `torso_bounce` (`body_posture_gait`) raised `TypeError: _apply_func_per_group() missing ... 'system'` and was not
  importable from `body_posture_gait` (`__init__` imported `_torso_bounce` but exported `torso_bounce`). It now takes
  `system` (default `"xsens"`), is exported, and returns the mean vertical (`z`) velocity per body part and channel
  (before: a mis-indexed `data["T8"]["vel"]["z"]`; the feature name is now `torso_bounce`, not `abs_max`).

The gait and TUG change does not affect COP results. For their changes see the postural sway section.

### ⚠️ Result correction: quaternion order of Xsens (MVNX) data in gait features (closes #5)

MVNX files store quaternions with the scalar first (`w, x, y, z`; the identity pose is `1 0 0 0`), but `StrideDetection`
and `TUG` read them as `x, y, z, w`. This inverts the angle between the segment and the floor and loses the heading. The
default of `quaternion_order` is now `"wxyz"`. The angle is now positive if the `x` axis of the segment (e.g. the toe)
points upwards, as in gaitmap, so that the initial contact is still assigned to the front foot.

| MVNX data, default settings | Before | Now |
| --- | --- | --- |
| Stride events before removing turns, `stride_time`, `stride_length`, ... of a single stride | correct | unchanged |
| `ic_angle`, `tc_angle` (synthetic example: toe 30° up at IC, 30° down at TC) | -30°, 30° | 30°, -30° |
| `turning_angle` | wrong | correct |
| Strides with a hip turning angle above `turning_threshold_deg` (synthetic example with a 90° turn) | kept: 36 strides | dropped: 28 strides |
| TUG features | correct, but the angles were documented with the wrong sign | unchanged |

- **All gait features of MVNX data must be recomputed.** Recordings with turns contain fewer strides now, which also
  changes the mean values of all gait features.
- `Head_*_angle` and `T8_*_angle` of `TUG` are negative if the person leans forward; the minimum is the strongest forward
  inclination.
- Orientation columns named `x`, `y`, `z`, `w` and data with an explicit `quaternion_order` were read correctly, but with
  them the old code swapped the initial and terminal contacts and inverted the TUG angles. Recompute the gait and TUG
  features in this case.
- Unnamed columns with the scalar last now need `quaternion_order="xyzw"`.

### ⚠️ Result correction: initial and terminal contacts in gait features

`StrideDetection` used the peak of the distance between both feet as initial contact (IC) of the front foot and as terminal
contact (TC) of the rear foot. In walking, however, both feet are on the floor at this time and the rear foot leaves it
later. Swing and stance were therefore always about 50 % of the stride. IC and TC are now the changes of the foot contacts
(heel or toe) that Xsens stores in the MVNX file. The peaks are only used to find the steps.

| Synthetic example (stride 1 s, 60 % stance) | Before | Now |
| --- | --- | --- |
| `swing_time` / `stance_time` | 0.5 s / 0.5 s | 0.4 s / 0.6 s |
| `tc_angle` (30° at the peak; sign see above) | -30° | -24.3° |

- **The gait features of MVNX data must be recomputed.** `swing_time`, `stance_time` and `tc_angle` change most. In real
  data the IC also moves by a few samples. This changes `ic_angle` by several degrees, because the foot rotates fast at
  landing, and `stride_time`, `gait_velocity` and `cadence` slightly.
- Start and end of the strides are unchanged, and so are all parameters that only depend on them (e.g. `stride_length`,
  `turning_angle`, knee and arm flexion).
- Contacts that are lost for a few samples during stance are ignored. Strides whose foot contact does not change before
  and after the middle of the swing are dropped.
- **Breaking:** the data must contain the columns `foot_contact` of the MVNX reader, otherwise a `ValueError` is raised.
- TUG features are not affected.

### Dependencies

- **`gaitmap` is now installed with the new extra `gait`** (`empkins-macro[gait]`, `gaitmap>=2.6,<3`). It is required for
  `StrideDetection` and `extract_spatio_temporal_features`.
- BioPsyKit `>=0.15,<1` is required and installed from PyPI (before: any version, from the git `main` branch). empkins-io
  is installed from its git repository instead of a local path, so a fresh clone can be installed.
- Packages that are used directly are now declared: `numpy>=1.26` (NumPy 2 is supported), `pandas>=2.1,<3`,
  `scipy>=1.11,<2`, `tpcp>=2.2,<3`, `scikit-learn>=1.3`, `typing-extensions>=4.5` and `pyyaml>=6.0` (new, for the
  configuration files). `tsfresh>=0.21,<1` is required (before: any version below 1). `stumpy` and `setuptools` are no
  longer direct dependencies.

### Documentation

- Example notebooks in `examples` with synthetic data: motion features, temporal change, gait and TUG, postural sway.
- Docstrings for all generic calculators, `extract_temporal_features`, `condition_difference` and the temporal-change
  functions. The docstring of `GenericFeatures` describes how every feature treats missing samples, those of
  `StrideDetection` and `TUG` list all parameters with units. No change of results.
- README sections for gait and TUG, postural sway and temporal-change features.

### Deprecated

- `extract_temporal_features` emits a `DeprecationWarning` and will be removed in a future version. Migration: replace
  `extract_temporal_features(data, feature_list, index_name)` by
  `TemporalChangeFeatures(feature_list, window_level=index_name).extract(data).features_.dropna()`. Without `dropna()`,
  results that cannot be computed are kept as NaN.
- `relative_to_baseline` and the metric functions in `empkins_macro.utils._metrics` no longer require an index level
  called `subject`. `subject` is still used if there is no level `participant` and `participant_level` is not set, but
  it emits a `DeprecationWarning`. Migration: rename the level to `participant` or pass `participant_level="subject"`.
  The numerical results do not change.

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
- **API:** the sampling rate (Hz) is required for these three features (`sampling_rate_hz` of `extract`) and for the
  helpers `start_end_array_indices_to_time` and `compute_params_from_start_end_time_array` (`sampling_rate`). There is no
  silent 60 Hz default anymore; a missing, non-positive or non-finite sampling rate raises an error. If the
  index of the data is in seconds (or datetime/timedelta) and both its median and its mean sample spacing deviate by
  more than 1 % from `1 / sampling_rate`, a `UserWarning` is issued (timestamps rounded to milliseconds do not warn).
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

### ⚠️ Result correction: rotary spectral analysis and spectral skewness (closes #6)

**All features computed with `RotarySpectralAnalysis` and all values of `spectral_skewness` must be recomputed.**

`RotarySpectralAnalysis` now follows the published method for COP data (Agostini et al., 2013,
https://doi.org/10.1123/mcj.17.4.355):

- **Filter:** band-pass of 0.05-10 Hz. Before, a 0.5 Hz low-pass was followed by a 0.5-20 Hz band-pass. Together, they
  only let through a narrow band around 0.5 Hz (about 6 % of the power at 0.5 Hz, less than 0.1 % below 0.3 Hz and above
  0.8 Hz), so the frequency features described the filter and not the sway.
- **Spectrum:** Welch's method with segments of 10 s and 50 % overlap (`segment_length_sec`) instead of a single
  periodogram. The frequencies are multiples of 0.01 Hz (`frequency_step_hz`) for every recording duration. Differences
  to the paper: Hann instead of Gaussian window, and a filter at 10 Hz instead of downsampling to 20 Hz.
- **Scaling:** power per Hz (`normalization="density"`), i.e. `total_power` of both directions adds up to the variance
  of x plus y. The former values are larger by the factor `sampling_rate_hz**2 / 4`.
- The directions of `PSD_CW` and `PSD_CCW` are unchanged and now documented: counterclockwise is from the positive x
  axis to the positive y axis.
- The parameters are keyword-only. Cutoff frequencies that are not below half the sampling rate raise a `ValueError`
  that names the parameter; with the defaults, the sampling rate has to be above 20 Hz.

The former results can be reproduced with `RotarySpectralAnalysis(lowpass_cutoff_hz=0.5, bandpass_cutoff_hz=(0.5, 20),
segment_length_sec=None, normalization="legacy")`. These settings should not be used for new analyses.

`spectral_skewness` of `PsdFeatureExtraction` is now the standardized skewness (third central moment divided by the
second central moment to the power of 1.5). Before, the moments were neither centered nor divided by the total power.
Therefore, the value was positive even for left-skewed spectra, and it depended on the unit and the sway amplitude (COP
in mm instead of cm: a tenth of the value). It is `NaN` if all power is at a single frequency.

Example (120 s at 100 Hz; counterclockwise rotations with 16 mm² at 0.2 Hz and 1 mm² at 1 Hz, clockwise rotation with
4 mm² at 0.4 Hz; before → after):

| Feature | Clockwise | Counterclockwise | True value (CW / CCW) |
| --- | --- | --- | --- |
| `total_power` | 134.9 → 4.14 mm² | 0.33 → 17.5 mm² | 4 / 17 mm² |
| `mean_frequency` | 0.404 → 0.389 Hz | 0.818 → 0.243 Hz | 0.4 / 0.247 Hz |
| `median_frequency` | 0.40 → 0.40 Hz | 0.51 → 0.20 Hz | 0.4 / 0.2 Hz |
| `mode_frequency` | 0.40 → 0.40 Hz | 1.00 → 0.20 Hz | 0.4 / 0.2 Hz |
| `spectral_skewness` | 0.47 → -1.91 | 21.97 → 3.29 | - / 3.75 |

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
  an error.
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
  a `ValueError` instead of silently returning only the first. `GenericFeatures` calls it once per aggregate.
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

### ⚠️ Result correction: missing samples in `zero_crossings` and `mean_crossings_norm`

**Both features must be recomputed for recordings with missing samples (NaN).** Without missing samples the results are
unchanged.

- **Before:** a missing sample counted as "not above the threshold" (0 or the mean of the norm). A gap within a section
  above the threshold therefore added two crossings, and a gap at the start or end of the recording next to such a
  section added one.
- **Now:** missing samples are skipped. A gap counts as one crossing if the values before and after it are on different
  sides of the threshold, as before. For the norm, a sample is missing if any axis is NaN.
- Without any valid sample the result is NaN (before: 0). In a group, such a body part no longer lowers the average.

Example (`2 + sin(2 * pi * 0.5 * t + 0.1)` on all axes, 10 s at 60 Hz; before / after):

| Missing samples | `zero_crossings` (per axis) | `mean_crossings_norm` |
| --- | --- | --- |
| none | 0 → 0 | 10 → 10 |
| the first sample | 1 → 0 | 11 → 10 |
| 4 samples (3 gaps) | 6 → 0 | 14 → 10 |
| 5 % of the samples (random) | 54 → 0 | 40 → 10 |
| all | 0 → NaN | 0 → NaN |

### ⚠️ Result correction: infinite values and window order (temporal change features)

- `linefit_1d(_half)` and `polyfit_2d(_half)`: one infinite value (e.g. `cov` of a signal with mean 0) made the
  coefficients of **all** series in the input NaN, and `extract_temporal_features` dropped them without a message. Now
  only the series with the infinite value is NaN. Finite input is not affected. Example with the series `mean = 0..5`
  and a second series with one infinite value: before no `linefit` results at all, after `linefit_a0 = 0` and
  `linefit_a1 = 1` for `mean`.
- `extract_temporal_features` now always sorts the windows. Before, they stayed in the order of the keys if the windows
  had been combined with `pd.concat({3: ..., 0: ...}, names=["window_count"])` in unsorted order. Example, value = window
  number for the order `5, 0, 1, 2, 3, 4`: `linefit_a1` 0.143 before, 1 after. Data that were read from a file are not
  affected, because their index was already sorted correctly.

Temporal-change features must be recomputed if one of these conditions applies.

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
Hence, in the old version `linefit_a0` was the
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

NaN and constant-zero signals are covered by the correction for
[#3](https://github.com/empkins/empkins-macro/issues/3) above.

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
- `RotarySpectralAnalysis`: see "rotary spectral analysis and spectral skewness" above for the new method and defaults.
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

Unchanged, verified against the old version, commit 271fbd5 (`tests/test_cop_parity.py`, reference
`tests/data/cop_main_reference.json`): sample-wise distances and total path lengths (with and without NaN rows), RSA on
the wide Zebris frame (only with the former settings, see above) and PSD features except `spectral_skewness` agree to
1e-10 relative tolerance or better. Windowed path lengths agree after subtracting the boundary step.
