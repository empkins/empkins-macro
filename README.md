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

## Result correction (see [CHANGELOG](CHANGELOG.md))

`static_periods`, `below_threshold` and `euclidean_distance` no longer report "100 % of the recording" when nothing is
detected (BioPsyKit < 0.15 bug); they return `count_per_min = 0`, `ratio_percent = 0` and NaN durations. Recompute
features that were created with older versions. Event durations are now half-open and use the real sampling rate
(required parameter `sampling_rate`, e.g. `extract_expert_features(data, feature_dict, system="xsens", sampling_rate=60)`;
see CHANGELOG). Missing samples (NaN) no longer invalidate `below_threshold` and `euclidean_distance`; if the result is
undefined (no valid sample, or a constant-zero signal in `below_threshold`), all features are NaN instead of 0 % or 100 %.

## Dependencies

`pyproject.toml` and `uv.lock` only reference remote sources (PyPI / git): BioPsyKit (`>=0.15,<1`) from PyPI and
empkins-io as a direct git reference to its `main` branch (no tags; the lock pins the commit). To pick up a newer
empkins-io, run `uv lock --upgrade-package empkins-io`.

## Optional backends

Install `empkins-macro[gait]` for gait and TUG analysis.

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
