============
Contributing
============

Contributions are welcome and greatly appreciated!
Every bit helps, and credit will always be given.

Bug, Feature, Discussions, and Documentation Issues
===================================================

Bug Reports
-----------

When `reporting a bug <https://github.com/pythermalcomfort/pythermalcomfort/issues>`_, please complete
the issue template with as much relevant information as possible, including:

* Your operating system name and version.
* Any details about your local setup that might be helpful in troubleshooting.
* Detailed steps to reproduce the bug (minimal reproducible example preferred).
* Relevant error messages and a shortened traceback.

Documentation Improvements
--------------------------

pythermalcomfort can always use more documentation: docs, docstrings, examples,
and tutorials are all valuable. Hence, if you find something missing or unclear,
please consider contributing an improvement!
The documentation is built using Sphinx and reStructuredText, all the files are
located in the `docs/` folder.

Features, Feedback, and Discussions
-----------------------------------

The best way to suggest a new feature is to open an `issue <https://github.com/pythermalcomfort/pythermalcomfort/issues>`_.
Alternatively, you can start a discussion in the `Discussions section <https://github.com/pythermalcomfort/pythermalcomfort/discussions>`_.

If you are proposing a feature, please use the `Feature request` template and:

* Explain in detail how it would work and why it's useful.
* Keep the scope narrow so it is easier to review and implement.
* Consider opening a discussion first for larger changes.

Issue types, labels and triage (maintainers)
--------------------------------------------

Every issue gets one **issue type** and, once triaged, one **area** and one
**priority** label. Status labels are added only when they apply.

* **Type** (GitHub issue type, not a label): ``Bug`` for wrong results or crashes,
  ``Feature`` for new functionality, models or speed-ups, ``Task`` for refactoring,
  documentation, CI, dependencies and tests. The issue templates set the type for bug
  reports and feature requests.
* **Area**: ``area: models``, ``area: plots``, ``area: jos3`` or ``area: infra`` (CI,
  dependencies, release, tests, tooling).
* **Priority**: ``priority: high`` (wrong results or security, fix first),
  ``priority: medium`` (should be done soon) or ``priority: low`` (nice to have).
  High and medium issues go into the "Next release" milestone.
* **Topic** (optional): ``new model``, ``documentation``, ``performance``.
* **Status** (only when it applies): ``needs decision`` (waiting on a maintainer
  design decision; tag the maintainer in a comment that states the question),
  ``blocked`` (waiting on another issue, repository or external event) and
  ``help wanted`` (open to new contributors).

``dependencies`` and ``python`` are applied by Dependabot to its pull requests.

Keep issues small enough to finish in one pull request. When a large issue is partly
done, close it with a comment that lists what shipped, and open one scoped issue per
remaining item, each linking back to the original. Close duplicates and questions that
need no change with GitHub's "duplicate" or "not planned" close reasons rather than
labels.

Contributing - Code
===================

This section explains how to set up your development environment,
run tests, format code, and contribute code changes via pull requests (PRs).
If you want to contribute a new model or function, please see also the detailed guide
at the end of this file.

Setting up your development environment:

1. Fork the repository on GitHub and clone your fork locally:

.. code-block:: bash

    git clone git@github.com:your-username/pythermalcomfort.git
    cd pythermalcomfort
    git remote add upstream git@github.com:pythermalcomfort/pythermalcomfort.git
    git fetch upstream
    git checkout development

2. Set up a virtual environment and install the development dependencies with `uv <https://docs.astral.sh/uv/>`_ 0.8.18 or later (it installs Python 3.12 for you if needed):

.. code-block:: bash

    uv sync

   Then run any tool through the environment, for example ``uv run pytest tests`` or ``uv run tox -e py312``.

3. Create a feature branch based on the development branch, with a descriptive name for example:

.. code-block:: bash

    git checkout -b Feature/short-description
    # or for bug fixes
    git checkout -b Fix/short-description

Branch naming
-------------

* Feature branches: ``Feature/your-feature-name``
* Bugfix branches: ``Fix/your-bug-name``
* Documentation: ``Documentation/doc-name``

Pre-commit & local checks
-------------------------

Run these checks before committing and opening a PR:

.. code-block:: bash

    # run tests quickly (subset)
    uv run pytest -k test_fragment

To run the rest with tox and a specific Python version:

.. code-block:: bash

    uv run tox -e pyXXX  # replace XXX with your Python version, e.g., 312

    # alternatively run full test suite via tox, you will need to have different Python versions installed
    uv run tox

Formatting and linting

.. code-block:: bash

    # formatting & linting (preferred)
    uv run ruff check --fix
    uv run ruff format
    uv run docformatter -r -i --wrap-summaries 88 --wrap-descriptions 88 pythermalcomfort
    # optional; install pre-commit hooks (uv run pre-commit install)
    # uv run pre-commit run --all-files

Pull request checklist
----------------------

When opening a pull request, include:

* A clear summary of the change and motivation.
* Tests for new behavior and updates for any affected tests.
* Relevant documentation updates (docstrings or docs/).
* A CHANGELOG entry (if applicable).
* Add yourself to AUTHORS.rst (optional).
* If your change touches ``tests/conftest.py``'s ``unit_test_data_prefix``
  or any test relying on `validation-data-comfort-models
  <https://github.com/FedericoTartarini/validation-data-comfort-models>`_,
  check that repo's latest tag and bump the pin if a newer one exists —
  see "Keeping the validation-data-comfort-models pin current" below.

Contributing a New Function
===========================

Above we have already covered how to set up your development environment,
run tests, and format/lint your code.

Use this checklist and follow the detailed steps to add a new, well-tested,
documented function consistent with the project's conventions.
Please have a look at existing functions for reference, for example in
``pythermalcomfort/models/pmv_ppd_iso.py`` and associated tests and utilities.

Quick checklist (use before opening a PR)

- [ ] Function added under an appropriate module, if it is a thermal index/model, please add under ``pythermalcomfort/models/``.
- [ ] Input dataclass created/updated with validation in __post_init__. See ``pythermalcomfort/classes_input.py``.
- [ ] Return dataclass created/updated if applicable. See ``pythermalcomfort/classes_return.py``.
- [ ] NumPy-style docstring with units, examples, and applicability limits.
- [ ] Tests added (scalars, arrays, broadcasting, invalid inputs).
- [ ] Documentation (autofunction/autodoc) updated.
- [ ] CHANGELOG and AUTHORS updated (if applicable).
- [ ] All tests pass and formatting/linting applied.
- [ ] Add the function to ``__init__.py`` which is located in the ``pythermalcomfort/models/`` folder.
- [ ] The function should accept both scalar and vectorized inputs (lists, numpy arrays) and return outputs of matching shape.
- [ ] Optional but important: optimise for performance using Numba and NumPy vectorized operations.

Step-by-step guide
------------------

1) Pick the module/function location
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- If function is a new model, add under: ``pythermalcomfort/models/<module_name>.py``
- If generic utility, consider: ``pythermalcomfort/utilities.py``
- Use a descriptive module name.

2) Implement the function
^^^^^^^^^^^^^^^^^^^^^^^^^

When implementing the function, follow these guidelines:

- Keep it simple, documented, and readable.
- Accept both scalar and vectorized inputs (lists, numpy arrays).
- Use numpy vectorized operations for performance (e.g., ``np.log``) rather than ``math``.
- Add a NumPy-style docstring including: Parameters, Raises, Returns, Examples, References.
- Check in the BaseInputs how inputs are typically named, typed, and validated.
- Call functions with keyword arguments, both in your own code and in docstring
  examples: ``pmv_ppd_iso(tdb=25, tr=25, vr=0.1, rh=50, met=1.2, clo=0.5)``, not
  ``pmv_ppd_iso(25, 25, 0.1, 50, 1.2, 0.5)``. Swapping two same-typed arguments
  (e.g. ``tdb`` and ``tr``) still runs and returns a plausible number, so nothing
  else catches it. ``tests/test_call_site_arguments.py`` fails if code in the package
  passes 3 or more positional arguments to a package function. The one exception is
  numba ``@vectorize`` functions, which do not accept keyword arguments (#441).
  ``np.vectorize`` wrappers do accept them, so call those by keyword too.
- Example skeleton for a new function:

.. code-block:: python

     # pythermalcomfort/models/my_func.py
     import numpy as np
     from dataclasses import dataclass
     from pythermalcomfort.classes_input import MyFuncInputs
     from pythermalcomfort.classes_return import DataClassResult

     def my_func(x: float | np.ndarray) -> DataClassResult:
        """Short description.

        Add more detailed description here in a new paragraph and include
        citations.

        Parameters
        ----------
        x: float | np.ndarray
            Description of x (include units).

        Returns
        -------
        DataClassResult
            Description of return value (include units).

        Raises
        ------
        ValueError
            If x is negative.

        Examples
        --------
        .. code-block:: python

            from pythermalcomfort.models import my_func

            tdb = 25
            result = my_func(x=tdb)
            print(result)  # Expected output: ...
        """

        # validate and normalize inputs via dataclass
        MyFuncInputs(x=x)

        x_arr = np.atleast_1d(x)
        if np.any(x_arr < 0):
            raise ValueError("x must be non-negative")

        # simple example computation
        value = x_arr * 2
        return DataClassResult(result=value)


3) Create / update an input dataclass for functions of models.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

As previously mentioned, input validation is centralized via dataclasses, see ``pythermalcomfort/classes_input.py``. Follow these steps:

- Add input dataclasses to ``pythermalcomfort/classes_input.py``
- Put type checks and physical/applicability checks in ``__post_init__``. See for example, ``THIInputs``.
- Types are automatically validated by the dataclass, so focus on value checks (e.g., ranges, non-negativity).

4) Return types and classes_return
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

As a convention, functions should return structured dataclasses where applicable.

- Return a dataclass from ``classes_return.py`` to provide structured outputs.
- Keep the public API clear and documented.

5) Tests
^^^^^^^^

- Add tests under ``tests/test_<function>.py``.
- Example pytest skeleton:

.. code-block:: python

   import numpy as np
   import pytest
   from pythermalcomfort.models.my_func import my_func

   def test_my_func_scalar():
       assert my_func(1.0) == pytest.approx(2.0)

   def test_my_func_array():
       arr = np.array([1.0, 2.0])
       out = my_func(arr)
       assert out.shape == arr.shape

   def test_my_func_invalid():
       with pytest.raises(ValueError):
           my_func(-1.0)


- Keep tests deterministic and small. Use numpy.testing where helpful.

6) Documentation & autodoc
^^^^^^^^^^^^^^^^^^^^^^^^^^

- Add a short example to the function docstring.
- Add an ``.. autofunction:: pythermalcomfort.models.my_func.my_func`` entry in the relevant docs source file (e.g., ``docs/reference.rst`` or the file that collects API references).
- Add the return data class to the documentation if new.

7) CHANGELOG and AUTHORS
^^^^^^^^^^^^^^^^^^^^^^^^

- Add a short line to the changelog describing the new function.
- Optionally add yourself to AUTHORS.rst when contributing a new feature.

Release process (maintainers only)
===================================

After each release, the version-bump commit on ``master`` must be merged back
into ``development`` so the two branches stay in sync:

.. code-block:: bash

    git checkout development && git pull
    git merge origin/master --no-edit
    git push origin development

Failing to do this means ``development`` will be behind ``master`` and the next
RC tag will be rejected by the CI ``merge-base`` check.

See ``CLAUDE.md`` for the full step-by-step release process.

Keeping the validation-data-comfort-models pin current
--------------------------------------------------------

Test fixtures are fetched from `validation-data-comfort-models
<https://github.com/FedericoTartarini/validation-data-comfort-models>`_ at a
tagged release, pinned via ``unit_test_data_prefix`` in ``tests/conftest.py``
(e.g. ``.../validation-data-comfort-models/v1.0.0/``). It is **not** pinned to
``main``, on purpose: a fixture change there would otherwise silently change
what our CI validates against, on every branch and PR, before anyone here
reviewed it.

This means the pin can drift behind that repo's actual latest tag. Before
cutting a pythermalcomfort release, and whenever a PR here depends on new or
changed reference data:

1. Check the `latest tag <https://github.com/FedericoTartarini/validation-data-comfort-models/tags>`_
   and its `CHANGELOG.md <https://github.com/FedericoTartarini/validation-data-comfort-models/blob/main/CHANGELOG.md>`_.
2. If it's newer than the tag in ``tests/conftest.py``, bump the pin in the
   same PR and note in the PR description which changelog entries motivated
   the bump.
3. Re-run the affected tests (e.g. ``pytest tests/test_phs.py``) against the
   new tag before merging — a MAJOR bump there (see that repo's README for
   its semver rules) can mean renamed/removed keys that break our assertions.

Running against a tag that's several releases behind is treated as a bug to
flag/fix, not a "leave it be" — open an issue if you notice this and can't fix
it in the same PR.

Keeping jsthermalcomfort in sync
--------------------------------

`jsthermalcomfort <https://github.com/FedericoTartarini/jsthermalcomfort>`_ is a
JavaScript port of the models here, so a change to a model's outputs, inputs,
defaults or limits usually needs the same change there. Rather than one issue per
PR, jsthermalcomfort keeps one open issue, labelled ``pythermalcomfort sync``, with
one line per merged PR that may need porting.

Three steps decide whether a PR gets a line:

1. The Claude review recommends ``jsthermalcomfort: needed`` or ``not needed`` at
   the end of its summary, and adds the ``js: needed`` or ``js: not needed`` label
   if the PR has neither.
2. Before merging, the maintainer keeps the label or swaps it. The label on the PR
   at merge time is the final decision.
3. When the PR merges into ``development``, ``.github/workflows/js-sync.yml`` adds
   a line unless the PR is labelled ``js: not needed``. It also skips PRs that
   touched no model code and have no ``js: needed`` label. A PR with no label that
   touched model code still gets a line, marked "not triaged", because a missed
   port costs more than an extra line.

When a final ``vX.Y.Z`` tag is pushed, the workflow opens the next issue with
every unticked line, then closes the old one. Ticked lines stay in the closed
issue as the record of that release.

The workflow uses the ``JS_SYNC_TOKEN`` repository secret, a fine-grained token
with "Issues: read and write" on jsthermalcomfort only. To try it without changing
anything, run it from the Actions tab with ``dry_run`` ticked. GitHub only offers
this manual run once the workflow file is on ``master``:

.. code-block:: bash

    gh workflow run js-sync.yml -f mode=merge -f pr_number=514 -f dry_run=true

Since 2 December 2026 GitHub blocks the ``pull_request_target`` event in public
repositories unless an Actions policy allows it, so the merge runs need the
repository policy "Allow js-sync triggers" (Settings, Actions, Policies). It
applies only to ``js-sync.yml`` and allows ``pull_request_target``, ``push`` and
``workflow_dispatch``. The rule is an allowlist, so a trigger added to the workflow
must also be added to the policy, or its runs will be blocked. A blocked run ends in
"Startup failure" with no jobs and no logs, and the Policy insights page under
Settings, Actions lists it. GitHub cannot re-run a startup failure, so after fixing
the policy, add each missed PR with a manual run. That run also adds other missed
PRs, but it only looks at the 50 most recently updated closed PRs on ``development``,
so after a long outage run it once for each older missed PR.

Dispatch these runs one at a time. Every js-sync run shares one concurrency group,
and GitHub keeps only one run waiting in that group, so a run dispatched while
another is still waiting cancels the waiting one, and its PR never reaches the
tracking issue. After each dispatch, wait for the run to finish and check that it
succeeded rather than being cancelled before you dispatch the next one.
``gh workflow run`` prints the URL of the run it created, and the run ID is the
number at the end of that URL. Watch that run rather than picking one from
``gh run list``, because the list also shows runs started by merged PRs and tags:

.. code-block:: bash

    gh workflow run js-sync.yml -f mode=merge -f pr_number=541 -f dry_run=false
    gh run watch <run-id> --exit-status   # non-zero exit if cancelled or failed

8) Formatting, linting and tests locally
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- Apply project formatters and linters:

.. code-block:: bash

    uv run ruff check --fix
    uv run ruff format
    uv run docformatter -r -i --wrap-summaries 88 --wrap-descriptions 88 pythermalcomfort

    # optional; install pre-commit hooks (uv run pre-commit install)

- Run tests:

.. code-block:: bash

    uv run tox -e pyXXX  # replace XXX with your Python version, e.g., 312

9) Open a PR
^^^^^^^^^^^^

When opening a pull request, follow these guidelines:

- Title: short descriptive title (e.g., "feat: add my_func for X calculation")
- Include in PR description:
   - What the function does and why.
   - Applicability limits and physical constraints.
   - How it was tested (mention key tests).
   - Notes about numeric stability or edge cases.
- Ensure CI passes and add reviewers as appropriate.

PR checklist (add to your PR description)

- [ ] New tests added and passing.
- [ ] Docstring updated with examples and applicability limits.
- [ ] Documentation (autofunction) updated if public API changed.
- [ ] CHANGELOG updated (if applicable).
- [ ] Linting and formatting applied.
- [ ] All CI checks pass.

Where to get help
-----------------

* Open an issue on GitHub with a minimal reproduction for bugs.
* Ask questions in PR comments for implementation guidance.
* See the CONTRIBUTING.rst file for development and testing guidelines.
* For API reference and examples, consult the online docs:
  `Full documentation <https://pythermalcomfort.readthedocs.io/en/latest>`_

License
-------

pythermalcomfort is released under the MIT License.
