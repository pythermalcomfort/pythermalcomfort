---
name: release
description: Cut a pythermalcomfort release - RC to TestPyPI from development, or a final version to PyPI from master. Use when asked to release, publish, cut an RC, bump the version, or ship a new version of the package.
---

# Releasing pythermalcomfort

Two-stage process: an RC from `development` publishes to **TestPyPI**, then a final
tag from `master` publishes to **PyPI**. Both are triggered by pushing a git tag.

`bump-my-version` auto-commits and auto-tags (`commit = true`, `tag = true`), and
picks between the `Xrc{N}` and plain `X.Y.Z` formats on its own via `pre_n`'s
`optional_value`. In the normal case you do not touch git yourself after running
it — just push.

Always invoke it through the project environment: `uv run bump-my-version`.

## Guardrails - read before starting

**CI does not catch a final tag cut from the wrong branch.** The RC workflow
verifies its tag is on `development` (`git merge-base --is-ancestor`). The final
workflow has **no equivalent check for `master`** — it triggers on `v*` and gates
only on the name not containing `rc`. A final tag pushed from `development` will
publish to PyPI regardless. Verify the branch yourself at step 7.

**`allow_dirty = false`.** Any uncommitted change aborts the bump. Check
`git status` is clean before every bump.

**Never re-tag or force-push a published version.** PyPI rejects re-uploads of an
existing version. If a release is broken, bump to a new patch version instead.

**Do not run any step's command until the previous step's verification passed.**
Each gate below exists because skipping it produces a broken or unpublishable
release.

## 0. Preflight

Confirm the validation-data pin is current. `tests/conftest.py` pins
`unit_test_data_prefix` to a tag of `validation-data-comfort-models`, not `main`.

```bash
# current pin
grep -o 'validation-data-comfort-models/[^/]*' tests/conftest.py
# latest available tag
git ls-remote --tags --refs https://github.com/FedericoTartarini/validation-data-comfort-models.git \
  | sed 's#.*refs/tags/##' | sort -V | tail -3
```

If the pin is behind, read that repo's `CHANGELOG.md`, bump the pin, and re-run the
affected tests **before** continuing. Do not ship a release pointed at a stale tag.

Then confirm the tree is healthy:

```bash
git checkout development && git pull
git status --short          # must be empty
uv run pytest tests/ -x -q
uv run ruff format --check ./pythermalcomfort ./tests
uv run ruff check ./pythermalcomfort ./tests
```

**Gate:** tests pass, format and lint clean, working tree empty.

## 1. Update CHANGELOG.rst

Add an entry covering every user-facing change since the last release. Get the
range with:

```bash
git log --oneline "$(git describe --tags --abbrev=0)"..HEAD
```

Commit it on its own (`docs: add CHANGELOG entry for X.Y.Z`). Ask the user before
committing.

**Gate:** `CHANGELOG.rst` describes this release and is committed.

## 2. Cut the RC (publishes to TestPyPI)

On `development`. Pick the part that reflects the change; it lands on `X.Y.Zrc1`
automatically.

```bash
uv run bump-my-version bump minor    # or patch / major
git push origin development --tags
```

If `bump-my-version` fails to commit because a pre-commit hook (e.g. `ruff format`)
modified a file mid-commit, recover manually — do not re-run the bump, which would
double-increment:

```bash
git add <reformatted-file>
git commit -m "Bump version: A.B.C → X.Y.Zrc1"   # exact message bump-my-version printed
git tag vX.Y.Zrc1 -m "Bump version: A.B.C → X.Y.Zrc1"
```

**Gate:** tag `vX.Y.Zrc1` exists and is pushed, and `git merge-base --is-ancestor
<tag-sha> origin/development` succeeds — CI enforces this and the push fails
otherwise.

## 3. Verify the RC

Confirm the `deploy-testpypi` job passed and the package is on TestPyPI.

```bash
gh run list --limit 5
```

**Gate:** green CI and the version visible on TestPyPI. Do not proceed on a red or
still-running build.

## 4. Need another RC?

Only increment the RC number — never re-tag an existing one:

```bash
uv run bump-my-version bump pre_n
git push origin development --tags
```

`pre_n` **only works when the current version is already an RC.** Run it on a plain
version and it aborts with:

```
ValueError: The given value 0 is lower than the first value 1 and cannot be bumped.
```

That means you are not mid-RC — go to step 2 instead.

Do **not** reach for `bump minor`/`patch` here. From `4.5.0rc1` that yields
`4.6.0rc1`, silently skipping 4.5.0 altogether.

Then return to step 3.

## 5. Merge development into master

Open a PR from `development` to `master`.

```bash
gh pr create --base master --head development --title "Release X.Y.Z"
```

**Wait for both automated reviewers before merging — do not merge right after
opening the PR.** Copilot's review is auto-requested by the repo's branch
ruleset; use the `copilot-review` skill to poll for it and confirm it's against
the current commit before treating it as done.

CodeRabbit's GitHub App is installed on this repo and `.coderabbit.yaml`'s
`auto_review.base_branches` includes `master`, so it also reviews this PR
automatically — give it a minute or two, then check. Compare the review's
`commit_id` against the PR's current head — a review is only current if the two
match; a review left over from an earlier push does not cover the latest commit:

```bash
gh api repos/pythermalcomfort/pythermalcomfort/pulls/<n>/reviews \
  --jq '.[] | select(.user.login | test("coderabbit")) | {commit: .commit_id, state}'
gh pr view <n> --json headRefOid -q .headRefOid   # compare against this
```

If a new commit is pushed after CodeRabbit already reviewed, it re-reviews
automatically on the next push — unlike Copilot, which needs an explicit
re-request (see the `copilot-review` skill).

If it hasn't posted (e.g. `.coderabbit.yaml` changes, rate limits), fall back to
running it locally against the diff:

```bash
coderabbit review --agent --base master --committed
```

The base is `master`, not `development`: this PR's diff *is* development
against master, so basing on `development` would compare the branch with
itself and review nothing.

Treat its findings the same way as Copilot's. See the `git-task-tracking` skill
if a finding should become a tracked issue instead of a same-PR fix.

**Gate:** Copilot's review posted and addressed, CodeRabbit's review (bot or local) run
and its findings addressed, PR merged, CI green on `master`.

## 6. Check out master

```bash
git checkout master && git pull
```

**Gate:** `git rev-parse --abbrev-ref HEAD` prints `master`, and `git status` is
clean.

## 7. Finalize the release (publishes to PyPI)

Dropping the RC suffix is not a single-word part bump, so pass the target
explicitly.

**Verify the branch first — CI will not do it for you:**

```bash
test "$(git rev-parse --abbrev-ref HEAD)" = master || { echo "STOP: not on master"; exit 1; }
uv run bump-my-version bump --new-version X.Y.Z
git push origin master --tags
```

**Gate:** tag `vX.Y.Z` (no `rc`) pushed from `master`.

## 8. Confirm publication

Check the `Test and publish pythermalcomfort` action succeeded and the version is
live on PyPI.

**Gate:** green action, package installable.

## 9. Sync master back into development

Do not skip this — the version-bump commit lives only on `master` until you do, and
the next RC will be cut from a stale base.

```bash
git checkout development && git pull
git merge origin/master --no-edit
git push origin development
```

**Gate:** `git log origin/development -1` includes the bump commit.

## 10. Remind the maintainer about conda-forge

pythermalcomfort is also on conda-forge, but a PyPI release does not reach it by
itself. Some hours after the release reaches PyPI, `regro-cf-autotick-bot` opens a PR
in
[conda-forge/pythermalcomfort-feedstock](https://github.com/conda-forge/pythermalcomfort-feedstock/pulls)
that bumps the version. It took about 2.5 hours for 4.9.0 and about 4.5 hours for
4.8.1. Until a maintainer merges that PR, conda users stay on the old version. The
session that releases usually ends before the PR appears, so this step is a reminder,
not a merge.

1. Check whether the bot's PR for the new version is already open:

   ```bash
   gh pr list -R conda-forge/pythermalcomfort-feedstock --state open
   ```

2. If it is open and its checks pass, ask the maintainer whether to merge it. Close
   any older open version PR without merging, because the new version contains it.
3. If it is not open yet, tell the maintainer to merge it once it appears, and help
   them set a reminder for the next day in whatever task tool they use.
4. If no PR has appeared after a day, edit the open bot PR, or the recipe on a
   branch, to the new version. Set `version` and the `sha256` of the PyPI source
   distribution in `recipe/recipe.yaml`, then open or update the PR.

**Gate:** the maintainer knows the conda-forge PR is due and has a reminder, or the
PR is merged.

## Quick reference

| Stage | Branch | Tag | Publishes to | Branch checked by CI |
|---|---|---|---|---|
| RC | `development` | `vX.Y.ZrcN` | TestPyPI | yes (`merge-base`) |
| Final | `master` | `vX.Y.Z` | PyPI | **no — verify yourself** |

Version progression (verified against this repo's `.bumpversion.toml`):

| From | Command | To |
|---|---|---|
| `4.4.2` | `bump patch` | `4.4.3rc1` |
| `4.4.2` | `bump minor` | `4.5.0rc1` |
| `4.5.0rc1` | `bump pre_n` | `4.5.0rc2` |
| `4.5.0rc2` | `bump --new-version 4.5.0` | `4.5.0` |
| `4.5.0rc1` | `bump minor` | `4.6.0rc1` ← skips 4.5.0, almost never what you want |

Check any bump before running it for real:

```bash
uv run bump-my-version bump <part> --dry-run -v | grep -i "new version"
```
