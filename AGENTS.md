# Repository instructions

empkins-macro extracts motion and postural features from EmpkinS data. Source code lives in `src/empkins_macro`
(import `empkins_macro`) and tests in `tests`. Example notebooks with synthetic data live in `examples`; commit them
without outputs. `tests/test_example_notebooks.py` runs their code.
The dependency chain is BioPsyKit -> empkins-io -> empkins-macro -> d03/d07 analysis repositories. Changes to the
API or scientific results here propagate into those analyses.

## Environment

- Use the existing project environment in `.venv` (Python 3.11, the `gait` extra for gaitmap and the `dev` group
  installed). The `notebooks` dependency group is optional. Do not create new virtual environments, conda environments,
  or tox/nox environments, and do not use `pip install`.
- Run every tool through uv without syncing: `uv run --no-sync <command>`.
- Never run a plain `uv sync`: it removes the `gait` extra from the environment. If dependencies really have to change,
  ask first. In the main checkout, edit `pyproject.toml` (or use `uv add`) and run
  `uv sync --all-extras --group dev`. Include `--group notebooks` if notebook tools are required. In a worktree, see
  below.
- Do not run `uv lock --upgrade` or bump dependency bounds unless the task asks for it.

### Git worktrees

A git worktree has no `.venv` of its own. Use the main checkout's environment and put the worktree's sources first on
the import path, otherwise the editable install imports the main checkout's code. Shell state does not persist between
tool calls, so prefix **every** command with all three variables in the same call:

```bash
export UV_PROJECT_ENVIRONMENT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv" \
  UV_NO_SYNC=1 PYTHONPATH="$(git rev-parse --show-toplevel)/src" && \
  uv run --no-sync pytest tests/test_imports.py
export UV_PROJECT_ENVIRONMENT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv" \
  UV_NO_SYNC=1 PYTHONPATH="$(git rev-parse --show-toplevel)/src" && \
  uv run --no-sync poe ci_check
```

- Never omit a variable. Without `UV_PROJECT_ENVIRONMENT`, uv creates an empty `.venv` in the worktree. Without
  `UV_NO_SYNC=1`, nested uv calls may sync, re-point the main environment's editable install at the worktree, and may
  change installed packages. Without `PYTHONPATH`, the main checkout's code is imported.
- `poe format`, `poe lint`, and `poe test` work the same way.
- Never run `uv sync` or `uv add` in a worktree: with `UV_PROJECT_ENVIRONMENT` set they modify the main checkout's
  environment. `uv lock` only writes `uv.lock` and is safe.
- Dependency changes in a worktree (after asking first): edit `pyproject.toml`, run `uv lock`, and tell the user to run
  `uv sync --all-extras --group dev` in the main checkout after merge (add `--group notebooks` if required).
- Verify the setup: `uv run --no-sync python -c "import empkins_macro; print(empkins_macro.__file__)"` (with the
  variables above) must print a path inside the worktree, and no `.venv` may appear in the worktree.

### Local dependency overlays

The project metadata and lockfile use remote dependencies (BioPsyKit from PyPI, empkins-io from git).
For local development in the main checkout, copy `.envrc.example` to `.envrc`, set `UV_LOCAL_EDITABLES` to the sibling
checkout paths (colon-separated), and run `direnv allow`. Keep `UV_NO_SYNC=1` set.

- `uv run --no-sync poe deps_local` syncs to remote dependencies, then overlays installed packages with the local
  editables in `UV_LOCAL_EDITABLES` and reports their status.
- `uv run --no-sync poe deps_remote` restores the locked remote dependencies with all extras and reports their status.
- `uv run --no-sync poe deps_status` reports versions and sources, plus git state and requirement checks
  for local editable installs. Check the actual import path as well when using a worktree.
- Never run `deps_local` or `deps_remote` inside a worktree, even with the worktree guard override. They sync the main
  environment. The read-only `deps_status` is safe in a worktree with the prefix above.

## Commands

In a worktree, run each command with the variable prefix from "Git worktrees".

- Targeted tests first: `uv run --no-sync pytest tests/test_imports.py` (or the relevant test file)
- Full test suite with coverage: `uv run --no-sync poe test`
- Format: `uv run --no-sync poe format`
- Format check: `uv run --no-sync poe format_check`
- Lint: `uv run --no-sync poe lint` (only checks E9, F63, F7, F82, NPY201)
- Optional stricter lint: `uv run --no-sync poe lint_strict` (full configured Ruff rule set,
  including legacy findings)
- CI lint and format checks: `uv run --no-sync poe ci_check`

CI also runs the tests, builds the package, and smoke-tests the wheel on Python 3.10, 3.11, and 3.12.

Before finishing a task, run the relevant tests and `poe ci_check`, and report what you ran and the result.

## Code style

- Format and lint with Ruff (`.ruff.toml`): line length 120, target Python 3.10. Do not add other formatters or
  linters.
- NumPy-style docstrings for all public functions, classes, and methods.
- Use type hints for public APIs. Python 3.10 is supported; import `Self` and other newer typing helpers from
  `typing_extensions` where needed.
- New feature extraction, COP, and gait algorithms should follow the tpcp algorithm conventions already used by the
  COP and other postural sway algorithms: actions return `self`, store results in attributes with a trailing
  underscore, and must not modify constructor parameters.
- Add or update tests in `tests` for every behavior change. Regression tests must fail on main and pass with the fix.
  When preserving results, prove parity against main using a reference generator committed in the repository and run
  on main. Compare with a tolerance across platforms (macOS and Linux can differ in the last bits).
- Quantify any change to numerical or scientific results with a before/after comparison on a small reproducible
  example, pin the corrected results in tests, document the change in `CHANGELOG.md`, and flag it to the user.
- Record user-facing and result-relevant changes under "Unreleased" in `CHANGELOG.md`. For result changes, state the
  before/after behavior and explicitly state that features must be recomputed when applicable.

## Handoff between agents

- Keep a `HANDOFF.md` in the root of your worktree (it is git-ignored, never commit it).
- If it exists when you start, read it first and continue from there.
- Update it after each meaningful step and before you stop for any reason (finished, blocked, usage or rate
  limit): goal, what is done, what is open, decisions made and why, commands/tests run with results, next step.
- If you learn something that holds for the whole repository, propose an addition to `AGENTS.md` in your final report
  instead of editing it.

## Lanes

Every change goes through one of three lanes. When in doubt, take the stricter lane.

- **Direct to main:** only documentation, typos, comments outside `src`/`tests`, `AGENTS.md`, and `CHANGELOG.md`;
  no code in `src` or `tests`, no dependency changes. The orchestrator shows the diff and pushes to `main` only after
  explicit user approval.
- **Small PR:** a local change (roughly <= 3 files and <= 150 changed lines) with no change to the public API,
  dependencies, or numerical/scientific results. Draft PR, one reviewer, at most 3 review rounds.
- **Full PR:** everything else, in particular public API changes, changes to numerical or scientific results,
  dependency changes, and new algorithms. Draft PR, reviewer, and the change is explicitly flagged to the user.

## Git and pull requests

- Work only on your own feature branch (in a worktree). Never commit to, push to, or rebase `main`, except for a
  direct-to-main lane change that the user explicitly approved.
- The GitHub repository `empkins/empkins-macro` is public. PRs, issues, commits, and test data must contain no
  participant data, internal study results, or unpublished paper names. Use synthetic data for regression tests.
- Commit in logical chunks with imperative commit messages. Stage explicit paths, never use blind `git add -A`, and
  check `git show --stat` before pushing.
- Push your branch and open a pull request only when told to. Then use `git push -u origin <branch>` and
  `gh pr create --draft`; the PR description lists what changed and why, tests run with results, and open questions.
- Never merge PRs, mark them ready for review, force-push, or delete remote branches.
- Never commit generated files (`coverage.xml`, `.coverage`, `htmlcov`, `build`, `dist`, `__pycache__`) or `HANDOFF.md`.
- On macOS, use `sed -i ''` for in-place edits.
