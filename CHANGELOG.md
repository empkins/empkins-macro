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
