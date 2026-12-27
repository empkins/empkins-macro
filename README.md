# empkins-macro

Extract motion and postural features from EmpkinS data.

## Configuration file

`MotionFeatureSet` combines several features. They can be defined in a YAML file:

```yaml
parameters: # optional: values used several times (YAML anchors), otherwise ignored
  static: &static
    type: StaticPeriods
    data_format: mvnx_segment
    window_sec: 0.5
    body_parts: [Head, [LeftHand, RightHand]] # the head, and both hands as one group
features: # unique name -> class name of the algorithm ("type") and its parameters
  static_vel:
    <<: *static
    channel: vel
    threshold: 5e-5 # m^2/s^2
  static_gyr:
    <<: *static
    channel: gyr
    threshold: 5
  distances:
    type: EuclideanDistance
    data_format: mvnx_segment
    channel: pos
    distance_thres: 0.2
    pairs: [[LeftHand, RightHand], [LeftHand, Head]]
```

```python
from empkins_macro.feature_extraction import MotionFeatureSet

feature_set = MotionFeatureSet.from_config("features.yaml")
features = feature_set.extract(data, system="xsens", sampling_rate_hz=60).features_
feature_set.to_config("used_features.yaml")  # all parameters, including defaults
```

The motion capture system and the sampling rate describe the recording and are passed to `extract`. Files are read
according to YAML 1.2 (`5e-5` is a number, `yes`/`no`/`on`/`off` are strings), and duplicate keys are an error.

## Motion features in Python

The same classes can be used directly. The generic (statistical and spectral) features are combined in
`GenericFeatures`, its docstring lists all of them. The expert features are `StaticPeriods`, `BelowThreshold`,
`EuclideanDistance`, `Flexion`, `RangeOfMotion` and `AbsoluteMovement`.

```python
from empkins_macro.feature_extraction import GenericFeatures, MotionFeatureSet
from empkins_macro.feature_extraction.body_posture_expert import StaticPeriods

static = StaticPeriods(body_parts=["Head", ["LeftHand", "RightHand"]], data_format="mvnx_segment", channel="vel")
static.extract(data, system="xsens", sampling_rate_hz=60)
static.features_  # one result for the head and one for both hands together
static.periods_  # start and end of every static period

velocity = GenericFeatures(
    ["mean_norm", "std_norm"], data_format="mvnx_segment", channels=["vel"], body_parts=["Head", "LeftHand"]
)
feature_set = MotionFeatureSet([("static", static), ("velocity", velocity)])
features = feature_set.extract(data, system="xsens", sampling_rate_hz=60).features_
```

Every parameter of a feature set can be changed by the name of the feature, e.g. for a parameter search:

```python
import pandas as pd

results = {}
for threshold in [1e-5, 1e-4, 1e-3]:
    candidate = feature_set.clone().set_params(features__static__threshold=threshold)
    results[threshold] = candidate.extract(data, system="xsens", sampling_rate_hz=60).features_
results = pd.concat(results, names=["threshold"])
```

Missing samples (NaN) are treated differently by the generic features: some of them become NaN, others are computed from
the remaining samples. Interpolate gaps first, or see the notes in the docstring of `GenericFeatures`.

## Changes over time

To describe how features change during a recording, compute them for consecutive windows and pass them to
`TemporalChangeFeatures`:

```python
import pandas as pd

from empkins_macro.feature_extraction import GenericFeatures, TemporalChangeFeatures

velocity = GenericFeatures(["mean_norm"], data_format="mvnx_segment", channels=["vel"], body_parts=["Head"])
windows = {
    number: velocity.clone().extract(data.loc[start : start + 2], system="xsens").features_
    for number, start in enumerate([0, 2, 4, 6])  # seconds
}
features = pd.concat(windows, names=["window_count"])
changes = TemporalChangeFeatures(["linefit_1d", "diff_head_tail"]).extract(features).features_
```

`linefit_a0` is the intercept and `linefit_a1` the slope per window. The docstring of `TemporalChangeFeatures` describes
all available features. If the index level with the windows has another name, set it with `window_level`. Results that
cannot be computed are NaN. The class replaces the function `extract_temporal_features`, which is deprecated and drops
them; use `.features_.dropna()` for the same output.

## Gait and Timed-Up-and-Go (TUG)

Requires Xsens data. The gait parameters also need the foot contacts of the MVNX file and the extra `gait` (see "Optional
backends"). The sampling rate is always required.

```python
from empkins_macro.feature_extraction import extract_spatio_temporal_features
from empkins_macro.feature_extraction.spatio_temporal import StrideDetection
from empkins_macro.feature_extraction.tug import TUG

strides = StrideDetection(turning_threshold_deg=5).extract(data, sampling_rate_hz=60)
strides.features_  # all gait parameters of every stride
strides.stride_events_["left"]  # start, end, initial and terminal contact in seconds

mean_features, strides = extract_spatio_temporal_features(data, sampling_rate_hz=60)  # mean over the strides

tug = TUG().extract(data, sampling_rate_hz=60)
tug.features_  # e.g. duration and time to stand up
tug.start_, tug.end_
```

The docstrings of `StrideDetection` and `TUG` list all parameters with their units. Orientations are read in the order of
MVNX files (scalar first); for other data, name the columns `x`, `y`, `z`, `w` or set `quaternion_order`.

## Postural sway

The algorithms for center of pressure (COP) data are configured in the constructor, `apply` returns the instance, and
the result is in `output_`. `cop` is a data frame with the columns `x` and `y`:

```python
from empkins_macro.feature_extraction.postural_sway import SlidingWindowComputation
from empkins_macro.feature_extraction.postural_sway.cop_path import CopPathLengthCalculation
from empkins_macro.feature_extraction.postural_sway.frequency import PsdFeatureExtraction
from empkins_macro.feature_extraction.postural_sway.rsa import RotarySpectralAnalysis
from empkins_macro.feature_extraction.postural_sway.utils import ButterworthFilter

lowpass = ButterworthFilter(N=5, Wn=10, btype="low", fs=60)
filtered = lowpass.apply(cop).output_  # filter the whole recording before windowing to avoid edge effects
path_length = CopPathLengthCalculation().apply(filtered).output_

windowed = SlidingWindowComputation(algorithm=CopPathLengthCalculation(), window_size_sec=2, overlap_percent=50)
path_length_windows = windowed.apply(filtered, sampling_rate_hz=60).output_

spectrum = RotarySpectralAnalysis().apply(cop, sampling_rate_hz=60).output_
spectral_features = PsdFeatureExtraction().apply(spectrum).output_
```

`CopPathZeroCrossings` and `CopBackwardsLeaning` are used in the same way; the latter expects only the sagittal axis
(e.g. `cop[["y"]]`) and requires `sampling_rate_hz`. `RotarySpectralAnalysis` estimates the spectra of the clockwise and
the counterclockwise component with Welch's method (segments of 10 s, 0.05-10 Hz); its docstring describes the method,
the definition of the directions and how to reproduce old results.

## Example notebooks

The notebooks in [`examples`](examples) show the most important features with plots, using synthetic data:

- [Motion features](examples/Motion_Features_Example.ipynb): static periods, distances, statistical features, feature sets
  and configuration files
- [Temporal change](examples/Temporal_Change_Example.ipynb): how features change over the course of a recording
- [Gait and TUG](examples/Gait_TUG_Example.ipynb): strides, gait parameters and the Timed-Up-and-Go test
- [Postural sway](examples/Postural_Sway_Example.ipynb): path length, sliding windows and rotary spectral analysis

To run them, install the notebook tools and register the kernel once:

```bash
uv sync --all-extras --group dev --group notebooks
uv run --no-sync poe register_ipykernel
```

The plots use the font FAUSans Office, which must be installed on the system.

## Migration from feature dictionaries

`extract_generic_features`, `extract_expert_features` and the feature functions were removed. Every parameter dictionary
becomes one named entry of a configuration file. The values and the labels in the output stay the same. For example,
these two dictionaries

```json
{"mean_norm": {"data_format": "mvnx_segment", "param_dict": {"vel": ["Head", "LeftHand"]}}}
```

```json
{
  "static_periods": {
    "data_format": "mvnx_segment", "channel": "vel", "body_part": ["LeftHand", "RightHand"],
    "sampling_rate": 60, "overlap_percent": 50
  },
  "euclidean_distance": {
    "data_format": "mvnx_segment", "channel": "pos", "body_part": ["LeftHand", "Head"], "distance_thres": 0.2
  }
}
```

become one file, and the sampling rate is passed to `extract`:

```yaml
features:
  velocity:
    type: GenericFeatures
    features: [mean_norm]
    data_format: mvnx_segment
    channels: [vel]
    body_parts: [Head, LeftHand] # two results
  static_hands:
    type: StaticPeriods
    data_format: mvnx_segment
    channel: vel
    body_parts: [[LeftHand, RightHand]] # one group
    overlap_fraction: 0.5
  hand_to_head:
    type: EuclideanDistance
    data_format: mvnx_segment
    channel: pos
    pairs: [[LeftHand, Head]]
    distance_thres: 0.2
```

| Before | Now |
| --- | --- |
| `extract_generic_features`, `extract_expert_features` | `MotionFeatureSet.from_config("features.yaml").extract(...).features_` |
| `static_periods`, `below_threshold`, `euclidean_distance`, `flexion`, `range_of_motion`, `absolute_movement` | `type: StaticPeriods`, `BelowThreshold`, `EuclideanDistance`, `Flexion`, `RangeOfMotion`, `AbsoluteMovement` |
| `mean`, `std_norm`, ... (one entry per feature) | `type: GenericFeatures` with `features: [mean, std_norm]` |
| `param_dict: {vel: [A, B]}` (generic: two results) | `channels: [vel]`, `body_parts: [A, B]` |
| `param_dict: {vel: [[A, B]]}` (generic: one group) | `channels: [vel]`, `body_parts: [[A, B]]` |
| `param_dict: {vel: [A], pos: [B]}` (different body parts per channel) | one entry per channel |
| `body_part: [A, B]` (static periods, below threshold, absolute movement: one group) | `body_parts: [[A, B]]` |
| `body_part: A` or `[A]` | `body_parts: [A]` |
| `body_part: [A, B]` (Euclidean distance) | `pairs: [[A, B]]` |
| no `body_part` (absolute movement) | `body_parts: [TotalBody]` |
| `overlap_percent: 50` or `0.5` | `overlap_fraction: 0.5` |
| `sampling_rate: 60` | `extract(data, system="xsens", sampling_rate_hz=60)` |
| list of parameter dictionaries for one feature | one named entry per dictionary |
| `suffix`, `min_distance_cutoff`, `axis` (except for flexion), `data_format` of absolute movement | removed: no effect on the values (`suffix` and `axis` only changed the labels) |

## Development

Requires Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/empkins/empkins-macro.git
cd empkins-macro
uv sync --locked --all-extras
uv run poe ci_check
uv run poe test
uv build --no-sources
```

`uv run poe lint` checks fatal errors across the legacy codebase. `lint_strict` runs the
full existing rule set; remaining legacy findings are not suppressed in configuration.
`uv run poe format` formats source and tests. CI runs the fatal check and formatter check.

Notebook tools are separate: `uv sync --group notebooks`, followed by
`uv run poe register_ipykernel`. Runtime installations do not request BioPsyKit's Jupyter extra.

To add a dependency, use `uv add <package>`; after metadata changes run `uv lock`.

## Result corrections

**Several features give different values than in older versions and must be recomputed.** The most important ones:

- `static_periods`, `below_threshold` and `euclidean_distance`: durations, count and ratio, for every recording. If no
  period is detected, `count_per_min` and `ratio_percent` are 0 (before: 100 % of the recording) and the durations NaN.
- `linefit_*` and `polyfit_2d_*`: the labels of the coefficients were swapped. The names are the same, but `linefit_a0`
  is now the intercept and `linefit_a1` the slope. `diff_head_tail` includes the last window.
- COP path length in sliding windows, in particular with `prepro_algo`, which had no effect before.

The [CHANGELOG](CHANGELOG.md) starts with a table of all affected features and explains every correction.

## Dependencies

`pyproject.toml` and `uv.lock` only reference remote sources (PyPI / git): BioPsyKit (`>=0.15,<1`) from PyPI and
empkins-io as a direct git reference to its `main` branch (no tags; the lock pins the commit). To pick up a newer
empkins-io, run `uv lock --upgrade-package empkins-io`.

## Optional backends

Install `empkins-macro[gait]` for gait analysis (`StrideDetection`).

## Local development against sibling repositories

To work against local checkouts of sibling repositories (for example BioPsyKit or empkins-io), overlay them as
editable installs, configured through environment variables (for example with [direnv](https://direnv.net)):

```bash
cp .envrc.example .envrc   # adapt UV_LOCAL_EDITABLES, then: direnv allow
```

- `UV_NO_SYNC=1` keeps `uv run` from resetting the environment to the lock.
- `UV_LOCAL_EDITABLES` lists checkout paths (separated by `:`; relative paths are relative to the project root). Only
  packages that are already installed are replaced.
- `deps_local` and `deps_remote` refuse to run in a git worktree (`uv sync` could modify the main checkout's
  environment) unless `UV_DEPS_ALLOW_WORKTREE=1` is set.

Tasks (run with `uv run poe <task>`):

- `deps_local`: sync to the lock, then install the checkouts from `UV_LOCAL_EDITABLES` as editables, and show the status.
- `deps_remote`: sync to the lock with all extras and show the status (back to PyPI / git versions).
- `deps_status`: show version, source, git branch/dirty state and requirement check of the relevant packages.

A plain `uv sync` also restores the remote versions but drops the extras of this project (`gait`); use
`poe deps_remote` instead (or `uv sync --locked --all-extras --group dev`). The sync arguments can be overridden with
`UV_DEPS_SYNC_ARGS`, which must still include the group that provides poe and `packaging` (e.g. `--group dev`).
