# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Quick Start Commands

### Python environment

This project uses **uv** (Python 3.12, pinned in `.python-version`; the dev tools are the
`dev` group in `pyproject.toml`). Always run Python tooling through `uv run` — never bare
`pytest`/`python3`, never `uvx`, and never create a new virtualenv. Doing so produces a
second, divergent environment: the repo already accumulated a stray 523 MB `.venv-docs/`
that way, duplicating what `uv run tox -e docs` already does.

```bash
uv sync                 # one-time setup
uv run python -c "import sys; print(sys.executable)"   # confirm the env
```

### Testing
```bash
# Run all tests (add -n auto to run across CPU cores via pytest-xdist, ~5x faster)
uv run pytest tests/
uv run pytest tests/ -n auto

# Run single test file
uv run pytest tests/test_pmv_ppd_iso.py

# Run specific test
uv run pytest tests/test_pmv_ppd_iso.py::test_pmv_ppd

# Run tests matching pattern
uv run pytest -k "pmv"

# Run with coverage
uv run pytest tests/ --cov --cov-report=term-missing -vv

# Full test suite via tox (tests Python 3.11-3.14)
uv run tox

# Build the docs (do NOT hand-roll a sphinx venv — this env already exists)
uv run tox -e docs
```

### Linting and Formatting
```bash
# Check formatting
uv run ruff format --check ./pythermalcomfort ./tests

# Apply formatting (in-place)
uv run ruff format ./pythermalcomfort ./tests

# Lint check
uv run ruff check ./pythermalcomfort ./tests

# Lint with auto-fix
uv run ruff check --fix ./pythermalcomfort ./tests

# Format docstrings
uv run docformatter -r -i --wrap-summaries 88 --wrap-descriptions 88 pythermalcomfort

# Run pre-commit hooks manually
uv run pre-commit run --all-files
```

### CI/CD Workflow
- **Pull Request (development branch)**: Runs the format job on Python 3.13 and the test matrix on Python 3.11 only, for fast feedback. numba's `llvmlite` dependency has no prebuilt wheel for very new Python versions yet (e.g. 3.14), so including them here would build from source on every PR run (~4 min vs ~1 min). The full `3.11`-`3.14` matrix on Ubuntu, macOS and Windows runs in `build-test-publish.yml` on every release tag instead, RC tags included, so full compatibility is verified before the final release ships. Before 4.7.0 that job ran every matrix entry on Ubuntu, so macOS and Windows were never actually tested.
- **Tag `v*rc*` on development**: Runs tests and deploys to TestPyPI
- **Tag `v*` (non-RC) on master**: Runs full test matrix and deploys to PyPI

### Release Process

Use the **`/release`** skill (`.claude/skills/release/SKILL.md`). It carries the full
procedure with a verification gate at each step, so it is not repeated here.

Shape of it: an RC tag (`vX.Y.ZrcN`) cut from `development` publishes to TestPyPI; a
final tag (`vX.Y.Z`) cut from `master` publishes to PyPI. `bump-my-version`
auto-commits and auto-tags, and picks the `rc` vs plain format on its own.

Two things that bite, both covered in detail by the skill:

- The final-release workflow triggers on `v*` and does **not** verify the tag is on
  `master` (only the RC workflow checks its branch). A final tag pushed from
  `development` still publishes to PyPI — check the branch yourself.
- Before releasing, confirm `tests/conftest.py`'s `unit_test_data_prefix` still points
  at the current `validation-data-comfort-models` tag. See `CONTRIBUTING.rst`'s
  "Keeping the validation-data-comfort-models pin current".

### Issues and triage

Follow `CONTRIBUTING.rst`, "Issue types, labels and triage (maintainers)". In short:
GitHub **issue type** (Bug / Feature / Task, not a label) + one `area: …` label + one
`priority: high|medium|low` label; `needs decision` / `blocked` / `help wanted` only
when they apply. High and medium go in the "Next release" milestone. For example:

```bash
gh issue create --type Bug --label "area: models" --label "priority: high" \
  --milestone "Next release" --title "utci: ..." --body "..."
gh issue edit 410 --type Bug --add-label "priority: high"
```

Before starting work on an issue, check whether a PR already addresses it, open or
recently closed (`gh pr list --state all --search "<n>"`, plus the PRs linked in the
issue's timeline). If one exists, build on it and keep the contributor's commits rather
than opening a new PR. #595 duplicated #538 and #544 because nobody checked.

Before closing an issue as fixed, check the fix is merged (`gh pr view <n>`) and still
holds on `development`. A "Closes #n" in a commit only auto-closes once it reaches
`master`, so issues fixed on `development` are closed by hand with a link to the commit.

## Architecture Overview

### Codebase Organization

**Main package structure** (`pythermalcomfort/`):

1. **`models/`** - Thermal comfort calculation functions (39 modules)
   - Core models: `pmv_ppd_iso.py`, `pmv_ppd_ashrae.py`, `utci.py`, `adaptive_ashrae.py`, `adaptive_en.py`
   - Physiological models: `two_nodes_gagge.py`, `two_nodes_gagge_sleep.py`, `jos3.py`
   - Specialized indices: `heat_index_lu.py`, `wbgt.py`, `pet_steady.py`, `phs.py`, `set_tmp.py`
   - All functions support both scalar and array inputs, accept optional `units` parameter ('SI' or 'IP'), and return dataclass objects

2. **`plots/matplotlib/`** - Plotting utilities for visualization
   - `threshold.py`: `ThresholdPlot` class for threshold-region charts (e.g., comfort zones)
   - `summary.py`: `SummaryPlot` class for horizontal/vertical summaries from DataFrames
   - `adaptive.py`: `AdaptivePlot` for adaptive comfort visualization
   - `psychrometric.py`: `PsychrometricPlot` for psychrometric charts
   - `_shared.py`: Shared utilities, configuration dataclasses, and visual defaults
   - All plotting classes are fluent APIs that return Matplotlib handles for customization

3. **`classes_input.py`** - Input validation layer
   - `BaseInputs` dataclass with metadata-driven field validation
   - Model-specific subclasses (e.g., `PMVPPDInputs`, `UTCIInputs`, `GaggeTwoNodesInputs`)
   - Validation via `__post_init__()` checks types, allowed values, and normalizes units
   - Handles pandas Series conversion to lists transparently

4. **`classes_return.py`** - Output value objects
   - Frozen dataclasses for all model outputs (e.g., `PMVPPD`, `UTCI`, `AdaptiveASHRAE`)
   - `AutoStrMixin` provides aligned, multi-line `__str__()` with array summarization
   - Supports dict-like access via `__getitem__()` (e.g., `result['pmv']`)

5. **`utilities.py`** - Stable general utilities and enums
   - Enums: `Models`, `Units`, `Sex`, `Postures`
   - Unit conversion, body-surface-area calculation, constants, and data tables
   - Temporary deprecation wrappers for public functions moved to focused packages

6. **Focused calculation packages**
   - `environment/`: ambient and physical-environment calculations
   - `psychrometrics/`: moist-air property calculations
   - `clothing/`: clothing insulation calculations

7. **`_internal/`** - Private implementation helpers
   - `_valid_range()`: Filters array values to valid ranges (sets out-of-range to NaN)
   - `_mapping()`: Maps numeric arrays to categorical stress categories (using dict of bin edges)
   - `_finalize_scalar_or_array()`: Converts 0-d arrays to Python scalars while preserving NaN
   - ASHRAE 55 validation and adaptive cooling-effect helpers

8. **`jos3_functions/`** - JOS-3 physiological model submodules
   - `construction.py`: Body model initialization and validation
   - `thermoregulation.py`: Physiological response calculations
   - `matrix.py`: Node and segment indexing constants

### Design Patterns

**Function signatures** - All model functions follow this pattern:
```python
def model_name(
    tdb: float | list[float],           # input (scalar or array)
    tr: float | list[float],            # ...
    # ... additional parameters
    units: str = Units.SI.value,        # optional: 'SI' or 'IP'
    limit_inputs: bool = True,          # optional: enforce standard applicability limits
    round_output: bool = True,          # optional: round results
) -> OutputDataclass:                   # returns frozen dataclass
```

**Calling convention** (#441): call functions with keyword arguments, e.g.
`pmv_ppd_iso(tdb=25, tr=25, vr=0.1, rh=50, met=1.2, clo=0.5)`, in package code and in
docstring examples. Swapped same-typed arguments (`tdb`/`tr`) run silently and return
plausible numbers. `tests/test_call_site_arguments.py` fails on 3+ positional arguments
to a package function and on arguments that look swapped. The exception is numba
`@vectorize` kernels (e.g. `_pmv_ppd_optimized`), which reject keyword arguments;
`np.vectorize` wrappers accept them and are not exempt. Public signatures do not use `*`: that would break positional callers, so it
is deferred to a major version.

**Input validation flow**:
1. Function receives raw inputs
2. Instantiates input dataclass (e.g., `PMVPPDInputs(tdb=tdb, tr=tr, ...)`)
3. Dataclass `__post_init__()` validates types, values, units via metadata
4. Raises exceptions for invalid inputs
5. Function proceeds with validated, normalized inputs

**Array handling**:
- Functions convert inputs to numpy arrays via `np.asarray()`
- Use `np.where()` for conditional logic on arrays
- Use `np.isnan()` to filter/validate ranges
- Return scalar for scalar input, array for array input (via `_finalize_scalar_or_array()`)

**Numba optimization**:
- Performance-critical functions (e.g., UTCI) use `@vectorize` and `@jit` decorators
- Allows element-wise operations without explicit Python loops
- "Should we rewrite in Rust?" was benchmarked in 2026-10 and the answer was no: see `docs/contributing/performance.rst` before re-asking

### Key Module Interactions

```
models/*.py (thermal calculations)
  ├─ imports environment/, psychrometrics/, clothing/
  ├─ imports _internal/ (private validation helpers)
  ├─ imports classes_input.py and classes_return.py
  └─ imports utilities.py (enums, constants, unit conversion)

plots/matplotlib/*.py imports the focused public packages and model outputs
```

### Testing Architecture

**Test structure** (`tests/`):
- `conftest.py`: Pytest fixtures for fetching remote validation data
  - `get_test_url()`: Builds URLs to JSON test data from external repo
  - `retrieve_data()`: Fetches remote JSON via HTTP
  - `validate_result()`: Compares function output to reference with tolerance
  - `is_equal()`: Tolerant comparison for scalars and arrays
- 30+ test files with pattern `test_<model>.py`
- **Data-driven**: Each test retrieves reference data from https://github.com/FedericoTartarini/validation-data-comfort-models
  - Allows validation against academic reference implementations
  - Tests multiple inputs per model in a single JSON payload

## Docstring Style

All functions use **NumPy docstring format**:
- `Parameters` section: type hints and descriptions
- `Returns` section: type and description of output
- `Examples` section: executable code blocks
- `Notes` section: warnings and applicability limits
- Citations: References as `[AuthorYear]_` (sphinx bibliography)

Example from `pmv_ppd_iso()`:
```python
def pmv_ppd_iso(
    tdb: float | list[float],
    ...
) -> PMVPPD:
    """Calculate PMV and PPD per ISO 7730.

    Parameters
    ----------
    tdb : float or list of floats
        Dry bulb air temperature, [°C] in [°F] if `units` = 'IP'
    ...

    Returns
    -------
    PMVPPD
        A dataclass containing pmv, ppd, tsv. Access via result.pmv

    Examples
    --------
    .. code-block:: python

        result = pmv_ppd_iso(tdb=25, tr=25, vr=0.1, rh=50, met=1.4, clo=0.5)
        print(result.pmv)  # 0.17
    """
```

## Development Notes

### When adding a new model

Use the **`/add-model`** skill (`.claude/skills/add-model/SKILL.md`). It walks the
seven files that must change in lockstep and includes the verification commands,
including a parity check for `models/__init__.py` that no test covers.

### When modifying models

1. **Maintain input/output contracts**: Model functions must accept scalar and array inputs, return dataclass with same attributes
2. **Use limit_inputs consistently**: If model has applicability limits, enforce via `_valid_range()` and return NaN
3. **Update classes_input.py**: Add validation rules for new parameters in dataclass metadata
4. **Update classes_return.py**: Create/update output dataclass for return values
5. **Test with arrays**: Ensure model works with both single values and 1-D arrays
6. **Add docstring examples**: Include both scalar and array examples

### When adding new plots

1. Use the fluent API pattern from `plots/matplotlib/`: setters return `self`, final `plot()` returns figure/axis
2. Pass `thresholds`, `labels`, and `colors` directly to `set_regions` (no wrapper dataclass needed)
3. Return Matplotlib handles (`ax`, lines, patches) for user customization
4. Document via docstrings and examples in `plots/README.md`

### Branch naming convention

- Features: `Feature/short-description`
- Bugfixes: `Fix/short-description`
- Documentation: `Documentation/doc-name`

### Pre-PR checklist

- Run `tox` or `pytest tests/` to verify all tests pass
- Run `ruff format` and `ruff check --fix` for code style
- Run `docformatter` for docstring formatting
- Add/update docstrings with NumPy style
- **Update CHANGELOG.rst** with all user-facing changes (required before release)
- Ensure new functions have parameter and return type hints

## Key Files Reference

| File | Purpose |
|------|---------|
| `setup.py` | Package metadata, dependencies, entry points |
| `ruff.toml` | Linting and formatting rules (Black-compatible) |
| `.pre-commit-config.yaml` | Pre-commit hooks (ruff format/check) |
| `tox.ini` | Test environments for Python 3.11-3.14 |
| `.github/workflows/pull-request.yml` | CI for PRs to development branch |
| `.github/workflows/build-test-publish.yml` | Full CI + PyPI publish on master push |
| `pythermalcomfort/__init__.py` | Package version and public API |
| `pythermalcomfort/models/__init__.py` | Exports all model functions |
