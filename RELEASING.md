# Releasing emmykit

Pushing a `v*` tag to GitHub is what publishes to PyPI.
`.github/workflows/release.yml` builds the package, checks it, and uploads it.
Nothing is uploaded from a laptop, and no API token is needed.

## One-time setup (done 2026-10-19, recorded so it can be redone)

PyPI publishes through **Trusted Publishing** (OIDC). There is no token in the
repository, in GitHub secrets, or on any machine.

- **PyPI:** <https://pypi.org/manage/project/emmykit/settings/publishing/> has a
  GitHub publisher with these settings:

  | Field | Value |
  | --- | --- |
  | Owner | `killett` |
  | Repository name | `emmykit` |
  | Workflow name | `release.yml` |
  | Environment name | `pypi` |

- **GitHub:** the repository has an environment named `pypi` (Settings →
  Environments). The publish job declares `environment: pypi` and
  `permissions: id-token: write`; without both, PyPI rejects the upload.

Renaming the workflow file or the environment breaks publishing until the PyPI
entry is changed to match.

## Cutting a release

1. Make sure everything for the release is on `main`, and the full suite passes:
   `pixi run -q python -m pytest`. That runs one version of LiteLLM, so also run
   the LLM tests with the lowest one that the `llm` extra allows (1.112.0) and
   with the current one. This installs both into new scratch folders. Nothing
   should fail or be skipped:

   ```bash
   old=$(mktemp -d)
   new=$(mktemp -d)
   uv venv --python 3.13 "$old"
   uv venv --python 3.13 "$new"
   uv pip install -p "$old" \
     litellm==1.112.0 tiktoken pytest
   uv pip install -p "$new" \
     litellm tiktoken pytest
   export LITELLM_LOCAL_MODEL_COST_MAP=True
   PYTHONPATH=src "$old"/bin/python \
     -m pytest tests/test_llm*.py -q -rs
   PYTHONPATH=src "$new"/bin/python \
     -m pytest tests/test_llm*.py -q -rs
   unset LITELLM_LOCAL_MODEL_COST_MAP
   ```

   When the lowest allowed version changes in `pyproject.toml`, change it here and
   in `MINIMUM_LITELLM` in `src/emmykit/llm/litellm_transport.py`.

   Among those tests is the decoy test of strict mode,
   `tests/test_llm_strict_decoy.py`: every known redirect is set, and a decoy
   server must not receive a single request. It cannot know of a new redirect. So
   if LiteLLM has had a release since the last time, look through its release
   notes for a new variable or setting that sends requests to another address or
   model, or adds headers or keys. Add each to the test and, if the decoy then
   receives something, to `library_redirects()` in `litellm_transport.py` or
   `redirect_variables()` in `catalogue.py`.
2. Refresh the bundled model catalogue:
   `pixi run -q python -m emmykit.llm refresh --snapshot`, which writes three
   files: the catalogue, Epoch's index and the benchmarks. Then run
   `pixi run -q python tools/llm_ranking.py` and review the diff of
   `tests/data/llm_ranking.json` before committing it: that diff is the change
   in which models get chosen. If `refresh --snapshot` exits 1, run it again
   before committing: it can leave a new catalogue beside old scores. Run the
   suite, and commit as `chore: refresh the bundled model catalogue`. If the
   suite fails now, see the next section.
3. Bump `__version__` in `src/emmykit/_version.py`. It is the only place the
   number lives; hatchling reads it at build time. Rename the CHANGELOG's
   `[Unreleased]` items to `## [X.Y.Z] - YYYY-MM-DD`, leaving an empty
   `## [Unreleased]` above them. Commit both as `chore(release): X.Y.Z`.
4. Tag it with an annotated tag: `git tag -a vX.Y.Z -m "emmykit X.Y.Z"`.
5. Optionally check the build first: `pixi run -q python -m build`, then
   `uvx twine check --strict dist/*`. A local tag is cheap to delete and redo.
6. Push `main`, then the tag: `git push origin main vX.Y.Z`. **The tag push is
   the irreversible step.**
7. Watch the run with `gh run watch`. The build job:
   - checks that the tag equals `__version__`;
   - checks that the wheel is pure Python;
   - imports the wheel with no extras installed;
   - runs `twine check --strict`.

   The publish job runs only after all of that passes.
8. Check the release from outside with `scripts/smoke_pypi.sh --pypi --version
   X.Y.Z`, and again with `--bare`. Wait a minute first, because PyPI's index is
   cached and can lag.

## When the suite fails after the snapshot refresh

The new data itself can be the reason. A test in `tests/test_llm_snapshot.py` or
`tests/test_llm_cli.py` then shows one of these messages:

| Message | What to do |
| --- | --- |
| `newer version available: <metric>` | At least 8 models have a score for a newer version of a benchmark. Move the rule to it, as described below. |
| `ambiguous Epoch names: <names>` | Epoch lists two names that differ only in case, spaces or punctuation. In `data/scores_rule.toml`, add an alias from the model's name to the right one, spelt exactly as Epoch does. |
| `alias target not in the Epoch index: <name>` or `alias matches no model: <name>` | A name in an alias has changed at its source. Correct the alias, or remove it. |
| `metric has fewer than 8 scores: <metric>`, or the test that wants 20 scores per metric | Look the benchmark up in <https://models.dev/models.json>. If its version or variant was renamed, change the rule. |
| `unclassified lab: <lab>` | Decide whether the lab is cleared, and add it to `cleared_labs` or `denied_labs` in `data/cleared_policy.toml`. |

If there is no good answer yet, restore the three snapshots with `git restore`
and release with the old data.

## Changing the scoring rule

1. Edit `src/emmykit/llm/data/scores_rule.toml`.
2. Regenerate the snapshots with
   `pixi run -q python -m emmykit.llm refresh --snapshot`. This is needed for
   any change to a metric, because the files hold scores only for the metrics of
   the rule.
3. Run `pixi run -q python tools/llm_ranking.py` and review the diff of
   `tests/data/llm_ranking.json`.
4. Edit the sentence that states the rule ("Terminal-Bench 4.1, else DeepSWE
   1.1") in the docstring of `src/emmykit/llm/__init__.py`, and regenerate the
   README with `pixi run -q python tools/generate_readme.py`.
5. Update the tests that pin the rule: `sample_rule()` in
   `tests/_llm_samples.py`, which
   `test_the_packaged_rule_is_the_accepted_one` compares with the packaged rule,
   and the two tests in `tests/test_llm_snapshot.py` that name or count the rule
   metrics.
6. Add a line to `CHANGELOG.md`.

## PyPI is immutable

A filename uploaded to PyPI can never be reused, not even after a yank or a
delete.

- **Nothing uploaded yet** (the build failed, or the publish job failed before
  transferring a file): delete the tag with `git tag -d vX.Y.Z` and
  `git push origin :refs/tags/vX.Y.Z`, fix the problem, and tag the same
  version again.
- **Something uploaded:** that version number is spent. Fix the problem and
  release the next patch version.
