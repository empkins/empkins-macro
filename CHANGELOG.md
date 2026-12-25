# Changelog

## Unreleased

### Result correction: "no period detected" (requires BioPsyKit >= 0.15)

`static_periods`, `below_threshold` and `euclidean_distance` now return explicit values when no period is detected at
all: `count_per_min = 0`, `ratio_percent = 0`, and NaN for `max_duration_sec`, `mean_duration_sec` and
`std_duration_sec`. The output form (index levels, columns, rows) is unchanged; `euclidean_distance` always contains
the five period rows next to `mean` and `std`.

Before, the case "never below the threshold" / "nothing static" was counted as "100 % of the recording below the
threshold" (a bug caused by BioPsyKit < 0.15, which returned a `[[0, 0]]` / `end = -1` marker for "nothing found" that
wrapped around to the whole recording). Evidence: in the d07 `motion_features`, 1154 of 1680 `euclidean_distance`
groups had `ratio_percent >= 99` although the mean distance was above `distance_thres`.

**Features computed with older versions must be recomputed.** Results for recordings with at least one detected period
are unchanged (verified with regression tests against BioPsyKit 0.13.2).
