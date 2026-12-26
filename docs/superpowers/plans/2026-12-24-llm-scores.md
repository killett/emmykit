# LLM Modernization, Stage 2 (Scores) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers-extended-cc:subagent-driven-development (recommended) or superpowers-extended-cc:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every catalogue row gets a `general_skill` and a `code_skill` from open benchmark data, each with its provenance, under the rule the owner accepted, so that the skill-based strategies choose by measured skill again.

**Architecture:** Two more cached documents sit beside the catalogue: Epoch AI's capability index and the benchmark entries of models.dev. Each is reduced, validated, cached and bundled exactly as the catalogue is, through one shared cache-layer implementation. A pure module turns the two documents plus a small hand-maintained rule file into skills for catalogue rows. `LLMs` and the command line read the result; nothing else changes.

**Tech Stack:** Python 3.12 standard library only (`zipfile`, `csv`, `tomllib`, `json`, `urllib`); pytest; pixi. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-23-llm-modernization-design.md`, section 5.3. The accepted rule and the ranking it gives: `docs/superpowers/specs/2026-12-24-llm-scores-spike.md`. The trial code the rule was measured with: `scripts/llm_scores_spike.py`.

**Scope:** design stage 2, preceded by Task 0, which closes what the whole-branch review of stage 1 left open. It is built on branch `llm-catalogue-and-policy`, which stays open until this plan is done; stages 1 and 2 are released together as 0.8.0, and the release itself is the owner's and not part of this plan. The Artificial Analysis overlay, speed and time to first token are stage 5.

## Global Constraints

- **Environment.** Run everything through pixi: `pixi run -q python -m pytest ...`. Never run bare `pixi install`, `pixi add` or `pixi update` (see `AGENTS.md`); this plan adds no dependency.
- **No network and no keys in tests.** Every fetch is injected as a function argument. No test may import `litellm` at module level. No provider key ever enters this environment and no live provider call is made. Task 4 reads three downloads that are already on disk and makes no request.
- **New modules are stdlib-only** at import time.
- **Red/green TDD** for every behaviour (`CLAUDE.md`), following the `test-design` skill: each test's docstring says what would make it fail.
- **Quality gates for every new or changed file under `src/emmykit/llm/` except `__init__.py`, and for every new test file:** `pixi run -q ruff check <files>` clean, `pixi run -q ruff format <files>` applied, and `pixi run -q python -m mypy --follow-imports=silent <source files>` reports no issues. Never run `pixi run format` or `ruff format` on the whole repo or on `llm/__init__.py`: that file is not ruff-formatted and must not be reformatted.
- **Type hints and Google-style docstrings** on every new function, method and class.
- **The README is generated.** After any change under `src/emmykit/`, run `pixi run -q python tools/generate_readme.py` and commit `README.md` in the same commit. Check freshness with `pixi run -q python -m pytest tests/test_readme_generator.py -q`, never with `--check`.
- **Public surface changes** update, in the same commit: `tests/_baseline_signatures.json`, `tools/_layout.json` and a line under `## [Unreleased]` in `CHANGELOG.md`. The stage 1 plan's Global Constraints hold the snippet that regenerates a baseline entry.
- **Commits.** Conventional Commits, imperative mood. Run `pixi run -q pre-commit run --all-files` before each commit. End every commit message with a `Co-Authored-By:` line naming the model that wrote it. Never stage `old_conversation/`, `.claude/`, `AGENTS.md` or `.gitignore`.
- **Generated versus hand-maintained.** The cache files and the three snapshot files are only ever written by code. `scores_rule.toml` and `cleared_policy.toml` are only ever written by a person.
- **Unknown is never a default.** A model the data does not score has skill `None` and source `"none"`. A skill of `0.0` is a known value: it is the lowest percentile, not "unknown". Test for `is None`, never for truth.
- **Scores are never guessed.** A name that matches two models, a metric with fewer than two scores, and a version or variant other than the one the rule names all give no score.
- **A scores failure never breaks a call.** A failed or malformed download keeps the last good copy; with no copy at all that part of the scores is absent, every skill it would have given is unknown, and one warning is logged.
- **Strict-mode invariant** (from stage 1). With `only_cleared_models=True`, a row that is not cleared never appears in `model_info`, `list_candidates()` or `describe_selection()`, scores included.
- **A reduction that starts to extract a new field bumps its file's `format` number.** A "not modified" answer re-stamps the cached reduction, so without the bump the new field never arrives on a machine that already has a cache.
- **Keep `PROGRESS.md` current**: refresh its "Next action" line in each task's commit.

**User decisions (already made):**

- The scoring rule: "I like your recommendations" (2026-12-24), accepting these recommendations: coding skill is the percentile in Terminal-Bench 4.1 (max effort), else in DeepSWE 1.1, never a mean; Epoch's "Mistral Small 3.1" counts for Mistral's current Small models; Epoch's "Mistral 5 Flash Preview" and "Nano Preview" do not count for the released models. General skill is the percentile in Epoch's capability index.
- The branch: "stay open" (2026-12-24): stage 2 is built on `llm-catalogue-and-policy`.
- From the approved design: skills are `float | None` with a provenance; a measured skill is a percentile from 0 to 1 among all models the metric covers; precedence is override, measured, inherited, unknown; versions of a benchmark are never pooled.

**Calls made while writing this plan** (the owner can overturn each):

- **Three cached documents, not one.** The Epoch index and the benchmark entries are separate files with their own freshness, so one source being down never blocks the other.
- **Only what the rule uses is kept.** The benchmarks file keeps the benchmarks whose names the rule lists, and the Epoch file keeps names and index values. This limits what third-party data the package redistributes.
- **`check` has no flagship test.** The design gives "a current flagship with no score" as an example of what `check` reports. No data says which model is a flagship, and the most expensive model is a poor stand-in (OpenAI's is `gpt-5.5-pro`, which no coding benchmark in the rule covers). `check` instead reports a host on which no model has a measured skill, a rule metric that has lost its data, a newer version of a rule benchmark, and stale or missing scores data.
- **Local models get no score from open data.** A served id is an arbitrary string, so matching it by name would be a guess. `LLMConfig.model_scores` scores a local model.
- **`LLMs(catalogue=...)` without `scores=` loads no scores.** A caller who supplies the catalogue supplies the scores too; this keeps every existing test offline.
- **The trial script is deleted at the end** (Task 7). The product code reproduces its ranking, and a stored ranking takes over as the regression check.

## Review Focus

Inputs the design implies but does not spell out, most likely first. Each has a test in the task named.

1. **A skill of exactly 0.0.** The lowest-ranked model of a metric is known, not unknown. Expected: it ranks above every unknown model, `show` prints `0.000`, and its source is not `"none"`. Tasks 2, 5 and 6.
2. **One of the two score downloads fails or is not what it should be** (a zip without the index file, a CSV without its columns, JSON that is a list). Expected: the last good copy of that document is kept, the other document is unaffected, and `apply_config()` does not raise. Tasks 1 and 3.
3. **Epoch lists two names that differ only in punctuation** ("GPT 6 Sol" and "GPT-6 Sol"). Expected: neither is matched to a row, `check` names both, nothing raises. Task 2.
4. **A model has scores for other variants or versions of a rule benchmark only** (Terminal-Bench 4.1 at "xhigh effort"). Expected: that metric gives it nothing; the next metric in the rule, or inheritance, or unknown. Task 2.
5. **The rule names a benchmark the cached file was not reduced with** (the rule changed in a new release). Expected: the cached file is not treated as fresh, the next refresh downloads it in full even if the server would answer "not modified", and until then `check` says to run `refresh`. Tasks 3 and 6.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/emmykit/llm/scores_data.py` | The two scores documents: reduce a download to the file format, validate, parse. |
| `src/emmykit/llm/scores.py` | The rule file, percentiles, joining rows to scores, inheritance, rule problems. |
| `src/emmykit/llm/refresh.py` | Cache layers for all three documents through one implementation. |
| `src/emmykit/llm/data/scores_rule.toml` | The accepted rule. Hand-maintained. |
| `src/emmykit/llm/data/epoch_index_snapshot.json`, `benchmarks_snapshot.json` | Bundled snapshots. Generated. |
| `src/emmykit/llm/data/THIRD_PARTY_NOTICES.md` | Gains Epoch AI's attribution (CC BY 4.0). |
| `src/emmykit/llm/__init__.py` | `LLMs` loads scores and carries them, with provenance, into `ModelInfo`. |
| `src/emmykit/llm/__main__.py` | `refresh` covers three documents; `show` and `check` report skills. |
| `tools/llm_ranking.py`, `tests/data/llm_ranking.json` | The ranking of the bundled snapshots, stored so a code change that reorders it fails a test. |
| `tests/_llm_samples.py` | Gains miniature scores data. |
| `tests/test_llm_scores_data.py`, `tests/test_llm_scores.py`, `tests/test_llm_scores_refresh.py`, `tests/test_llm_ranking.py` | New test files; existing ones are extended. |

## The sample data every task uses

Task 1 adds these to `tests/_llm_samples.py`. They are designed against the rows of the existing `sample_catalogue()`.

`EPOCH_SAMPLE: dict[str, float]` — display name to index value:

| name | value | percentile |
|---|---|---|
| `Mistral Small 3.1` | 100.0 | 0.0 |
| `Claude Haiku 5` | 110.0 | 0.25 |
| `GPT-6 Luna` | 120.0 | 0.5 |
| `GPT-6 Sol` | 150.0 | 0.75 |
| `Claude Sonnet 5.6` | 160.0 | 1.0 |

`epoch_zip_sample(scores: Mapping[str, float] = EPOCH_SAMPLE) -> bytes` — a zip that holds `epoch_capabilities_index/eci_scores.csv` with the columns `Model`, `Display name`, `eci`, `date`, `Organization`, plus one unrelated member.

`models_json_sample() -> dict[str, Any]` — models.dev's `models.json` in miniature. Every entry has `name`, `family`, `release_date` and `benchmarks`; each benchmark item has `name`, `score`, `source` and, where given, `version` and `variant`. "TB" is `Terminal-Bench`, version `4.1`; "DS" is `DeepSWE`, version `1.1`, no variant.

| key | name | family | released | benchmark items |
|---|---|---|---|---|
| `openai/gpt-6-sol` | GPT-6 Sol | gpt-sol | 2026-06-01 | TB `max effort` 60.0 from `https://www.tbench.ai/a`; TB `max effort` 55.0 from `https://openai.com/a`; TB `max effort` 99.0 from `https://artificialanalysis.ai/a` |
| `openai/gpt-6-luna` | GPT-6 Luna | gpt-luna | 2026-06-01 | TB `max effort` 30.0 |
| `openai/gpt-5-luna` | GPT-5 Luna | gpt-luna | 2025-12-01 | TB `max effort` 20.0 |
| `anthropic/claude-sonnet-5-6` | Claude Sonnet 5.6 | claude-sonnet | 2026-06-01 | TB `max effort` 60.0; DS 70.0; `SWE-Bench Pro` (no version) 50.0 |
| `anthropic/claude-haiku-5` | Claude Haiku 5 | claude-haiku | 2026-01-15 | DS 40.0 |
| `mistral/mistral-large-4` | Mistral Large 4 | mistral-large | 2026-06-01 | DS 50.0; TB `xhigh effort` 80.0 |
| `mistral/mistral-small-3-1` | Mistral Small 3.1 24B | mistral-small | 2025-03-17 | none |
| `zhipuai/glm-5.4` | GLM-5.4 | glm | 2026-06-01 | TB `max effort` 45.0; TB `max effort` 46.0 from `https://data.openrouter.ai/a` |

Items with no source shown come from `https://www.tbench.ai/a`.

`sample_scores() -> ScoresData` — both documents reduced with benchmark names `{"Terminal-Bench", "DeepSWE"}` and `fetched_at=FETCHED`, parsed with layer `"memory"`.

`sample_rule() -> ScoreRule` — code metrics TB 4.1 `max effort`, then DS 1.1; one general alias, `"Mistral Small 3.1 24B"` to `"Mistral Small 3.1"`.

**What the sample must give** for the rows of `sample_catalogue()`. Tasks 2, 5 and 6 assert against this table.

| row | general_skill | source | code_skill | source |
|---|---|---|---|---|
| `openai/gpt-6-sol` | 0.75 | `measured` | 0.875 | `measured` |
| `openai/gpt-6-luna` | 0.5 | `measured` | 0.25 | `measured` |
| `openai/gpt-5-mini` | None | `none` | None | `none` |
| `openai/gpt-4o` | None | `none` | None | `none` |
| `openai/gpt-free` | None | `none` | 0.0 | `inherited:openai/gpt-5-luna` |
| `anthropic/claude-sonnet-5-6` | 1.0 | `measured` | 0.875 | `measured` |
| `anthropic/claude-haiku-5-5` | 0.25 | `inherited:anthropic/claude-haiku-5` | 0.0 | `inherited:anthropic/claude-haiku-5` |
| `mistral/mistral-large-4` | None | `none` | 0.5 | `measured` |
| `mistral/mistral-small-2603` | 0.0 | `inherited:mistral/mistral-small-3-1` | None | `none` |
| `mistral/deepseek-v4-1-flash-1017` | None | `none` | None | `none` |
| `mistral/zai-glm-5-4` | None | `none` | 0.5 | `measured` |
| `mirror/claude-sonnet-5-6` | 1.0 | `measured` | 0.875 | `measured` |
| `mirror/mistral-small-2512` | 0.0 | `inherited:mistral/mistral-small-3-1` | None | `none` |
| `mirror/gpt-5-mini-turbo`, `mirror/mystery-1` | None | `none` | None | `none` |

Why these values: Terminal-Bench 4.1 `max effort` holds 60, 60, 45, 30 and 20, so the two 60s share 0.875 (the mean, 0.9375, of Sonnet's two metrics must not appear, nor DeepSWE's 1.0); `openai/gpt-free` shares its release date with `openai/gpt-6-luna` and so inherits from the earlier `openai/gpt-5-luna` only; `mistral/mistral-large-4` has Terminal-Bench only at another variant, so DeepSWE scores it.

---

### Task 0: Leftovers from the stage 1 review

**Goal:** The LiteLLM proxy switch cannot redirect a cleared host unnoticed, and two small defects that the review's fixes left behind are gone.

**Files:**
- Modify: `src/emmykit/llm/catalogue.py`, `src/emmykit/llm/__init__.py`, `src/emmykit/llm/__main__.py`
- Modify: `tests/test_llm_catalogue.py`, `tests/test_llm.py`, `tests/test_llm_cli.py`
- Modify: `CHANGELOG.md`

**Background.** Since commit `c34f6bb`, a remote host whose address a variable such as `OPENAI_BASE_URL` redirects is left out in strict mode: `redirect_variables()` in `catalogue.py` finds the variables, and `LLMs` checks it at load, before each send and in the paid probe; `check` reports it. The re-review of those fixes found one more route to the same end. With `USE_LITELLM_PROXY=True` and `LITELLM_PROXY_API_BASE` set, the installed LiteLLM (1.73.6) sends every host's models to the proxy: `litellm.get_llm_provider("openai/some-model")` then answers provider `litellm_proxy` with the proxy's address. From LiteLLM's source, the module attribute `litellm.use_litellm_proxy = True` does the same.

**Acceptance Criteria:**
- [ ] With the environment variable `USE_LITELLM_PROXY` set to anything but blank, `0`, `false`, `no` or `off` (in any letter case), `redirect_variables()` includes `"USE_LITELLM_PROXY"` for every remote host and never for a local one. Every place that already uses `redirect_variables()` therefore treats all remote hosts as redirected: in strict mode their rows are not loaded and a send is refused with `NotClearedError` naming the variable; outside strict mode there is one warning per host; `check` reports each host in view and exits 1.
- [ ] Before every send to a remote row, a true `use_litellm_proxy` attribute on the `litellm` module in use is treated exactly as a non-empty `litellm.api_base` is today.
- [ ] An `LLMs` object whose catalogue was loaded with refresh `"never"` only because there was no internet or `only_local_models` was set loads the catalogue again, with the refresh allowed, at the first `apply_config()` where neither holds.
- [ ] The warning that a redirected host is unavailable is logged once per host for the life of the `LLMs` object, with the paid availability probe on or off.

**Verify:** `pixi run -q python -m pytest tests/test_llm_catalogue.py tests/test_llm.py tests/test_llm_cli.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Write the failing tests.** At least:
  - `test_the_proxy_switch_redirects_every_remote_host`, parametrized: for `"True"`, `"true"`, `"1"`, `"yes"` and `"anything"` the result for the sample's `openai` host contains `"USE_LITELLM_PROXY"`; for `""`, `" "`, `"0"`, `"false"`, `"False"`, `"no"` and `"off"` it does not; a local host never has it.
  - `test_strict_mode_loads_no_remote_row_behind_the_proxy_switch`: no remote model is in `model_info`, a warning names `USE_LITELLM_PROXY` and no value, and a declared local model is still loaded.
  - `test_a_send_is_refused_when_the_switch_is_set_after_loading`: `NotClearedError`, and the fake `litellm.completion` was not called.
  - `test_the_module_switch_is_refused_in_strict_mode`: a fake `litellm` module with `use_litellm_proxy = True`; and outside strict mode one warning and the request is sent.
  - `test_check_reports_the_proxy_switch`: `redirected host: openai (USE_LITELLM_PROXY is set)`, exit 1.
  - `test_a_catalogue_first_loaded_offline_is_loaded_again_online`: with a recording stand-in for `load_catalogue`, a first config with `only_local_models=True` loads with `"never"`, and a second config with remote models loads again with `"auto"`; a third `apply_config()` does not load again.
  - `test_the_redirect_warning_is_logged_once_per_host`: paid probe on, a host with four rows, two selections: one warning.
- [ ] **Step 2: Run them and see each fail.**
- [ ] **Step 3: Implement.** `src/emmykit/llm/__init__.py` keeps its layout style; do not reformat it.
- [ ] **Step 4: Add the CHANGELOG lines. Run the Verify command, the full suite and the quality gates.**
- [ ] **Step 5: Commit** as three commits: `fix: treat the LiteLLM proxy switch as a redirect of every remote host`, `fix: refresh a catalogue that was first loaded offline`, `fix: warn about a redirected host once`.

---

### Task 1: The two scores documents

**Goal:** `emmykit/llm/scores_data.py` turns Epoch's archive and models.dev's `models.json` into two small validated files and parses them.

**Files:**
- Create: `src/emmykit/llm/scores_data.py`
- Create: `tests/test_llm_scores_data.py`
- Modify: `tests/_llm_samples.py` (the samples above, except `sample_rule`)

**Acceptance Criteria:**
- [ ] The Epoch file holds every display name with a finite index value, and nothing else from the archive.
- [ ] The benchmarks file holds every entry's name, family and release date, and the scores of the benchmarks whose names were asked for, without items whose source is on `artificialanalysis.ai` or `openrouter.ai` (or a subdomain) or that have no source.
- [ ] Several items of one metric for one model keep the highest score.
- [ ] A malformed download raises `ScoresDataError` and names what is wrong; a file with fewer than half the previous file's entries is rejected.
- [ ] Reducing, validating and parsing the samples gives exactly the metrics listed under "The sample data".

**Verify:** `pixi run -q python -m pytest tests/test_llm_scores_data.py -q -p no:cacheprovider` → all pass.

**Interfaces:**

```python
EPOCH_URL: Final = "https://epoch.ai/data/benchmark_data.zip"
EPOCH_MEMBER: Final = "epoch_capabilities_index/eci_scores.csv"
EPOCH_MEMBER_MAX_BYTES: Final = 8 * 1024 * 1024
BENCHMARKS_URL: Final = "https://models.dev/models.json"
EXCLUDED_SOURCES: Final = ("artificialanalysis.ai", "openrouter.ai")  # no redistribution
FILE_FORMAT: Final = 1

class ScoresDataError(ValueError): ...

@dataclass(frozen=True)
class MetricId:
    name: str
    version: str | None = None
    variant: str | None = None
    dataset: str | None = None        # the task set, when the source names one
    @property
    def label(self) -> str: ...       # "Terminal-Bench / 4.1 / max effort", "DeepSWE / 1.1 / no variant",
                                      # "X / no version / no variant / task set: public"

@dataclass(frozen=True)
class LabEntry:                        # one models.dev per-lab entry
    key: str                           # "lab/model"
    name: str
    family: str | None
    release_date: str | None
    @property
    def lab(self) -> str: ...          # the text before the first "/"

@dataclass(frozen=True)
class EpochIndex:
    scores: Mapping[str, float]        # display name -> index value
    fetched_at: datetime | None = None
    layer: str = "memory"

@dataclass(frozen=True)
class Benchmarks:
    entries: Mapping[str, LabEntry]
    metrics: Mapping[MetricId, Mapping[str, float]]   # metric -> entry key -> raw score
    names: frozenset[str]              # the benchmark names the file was reduced with
    fetched_at: datetime | None = None
    layer: str = "memory"

@dataclass(frozen=True)
class ScoresData:
    epoch: EpochIndex | None = None    # None: no usable copy anywhere
    benchmarks: Benchmarks | None = None

def reduce_epoch_index(body: bytes, *, fetched_at: datetime, etag: str | None = None) -> dict[str, Any]: ...
def validate_epoch_index_file(data: Mapping[str, Any], *, previous: Mapping[str, Any] | None = None) -> None: ...
def parse_epoch_index_file(data: Mapping[str, Any], *, layer: str) -> EpochIndex: ...
def reduce_benchmarks(body: bytes, *, benchmark_names: Collection[str], fetched_at: datetime,
                      etag: str | None = None) -> dict[str, Any]: ...
def validate_benchmarks_file(data: Mapping[str, Any], *, previous: Mapping[str, Any] | None = None) -> None: ...
def parse_benchmarks_file(data: Mapping[str, Any], *, layer: str) -> Benchmarks: ...
```

File formats (JSON objects):

- Epoch: `format` (1), `source` (`EPOCH_URL`), `fetched_at` (ISO, with zone), `etag`, `scores` (name to number).
- Benchmarks: `format` (1), `source` (`BENCHMARKS_URL`), `fetched_at`, `etag`, `benchmark_names` (sorted list), `excluded` (count of dropped items of those benchmarks), `entries` (key to `{name, family, release_date}`), `metrics` (list of `{name, version, variant, dataset, scores}`, sorted by label).

Rules the signatures do not settle:

- `reduce_epoch_index`: `body` is the zip. Not a zip, no `EPOCH_MEMBER`, a member larger than `EPOCH_MEMBER_MAX_BYTES`, no `Display name` or `eci` column, the same display name twice, or no usable row: `ScoresDataError`. A row with a blank name or an `eci` that is not a finite number is skipped.
- `reduce_benchmarks`: `body` is JSON text and must decode to an object. An entry is kept when it is an object with a non-empty string `name`. A benchmark item counts when its `name` is asked for, its `score` is a finite number, and its `source` is a URL whose host is not an excluded site or a subdomain of one. The metric is the item's `name`, `version`, `variant` and `dataset`.
- Validation: `format` is 1; `scores` (Epoch) has at least two names, all finite numbers and no booleans; `entries` (benchmarks) is not empty and every score is a finite number. Against `previous`: fewer than half as many Epoch names, or fewer than half as many entries, is rejected.

**Steps:**

- [ ] **Step 1: Write the samples and the failing tests.** In `tests/test_llm_scores_data.py`, at least:
  - `test_the_epoch_sample_reduces_to_its_names_and_values`: `reduce_epoch_index(epoch_zip_sample(), fetched_at=FETCHED)["scores"] == EPOCH_SAMPLE`, and the unrelated member leaves no trace.
  - `test_a_malformed_archive_is_rejected`, parametrized: `b"not a zip"`; a zip without the member; a CSV without `eci`; a CSV without `Display name`; the same display name twice; only blank or non-numeric rows. Each raises `ScoresDataError`.
  - `test_an_unscored_epoch_row_is_skipped`: a row with `eci` `""` or `"nan"` beside good rows is absent and the rest are kept.
  - `test_the_benchmarks_sample_keeps_only_the_named_benchmarks`: the parsed metrics are exactly `MetricId("Terminal-Bench", "4.1", "max effort")` with `{"openai/gpt-6-sol": 60.0, "openai/gpt-6-luna": 30.0, "openai/gpt-5-luna": 20.0, "anthropic/claude-sonnet-5-6": 60.0, "zhipuai/glm-5.4": 45.0}`, `MetricId("DeepSWE", "1.1")` with `{"anthropic/claude-sonnet-5-6": 70.0, "anthropic/claude-haiku-5": 40.0, "mistral/mistral-large-4": 50.0}`, and `MetricId("Terminal-Bench", "4.1", "xhigh effort")` with `{"mistral/mistral-large-4": 80.0}`; `excluded == 2`; `names == {"Terminal-Bench", "DeepSWE"}`; all eight entries are present with their names, families and dates.
  - `test_an_item_without_a_source_is_dropped`.
  - `test_a_collapsed_download_is_rejected`: one test per document, with a `previous` more than twice the size.
  - `test_metric_labels`: the three label forms in the Interfaces block.
  - `test_a_file_round_trips`: `parse(reduce(...))` after a `json.dumps`/`json.loads` round trip equals the parse of the original, for both documents.
- [ ] **Step 2: Run them and see each fail** because the module does not exist.
- [ ] **Step 3: Implement `scores_data.py`.**
- [ ] **Step 4: Run the Verify command and the quality gates.**
- [ ] **Step 5: Commit** as `feat: reduce and validate the two scores documents`.

---

### Task 2: The rule and the join

**Goal:** `emmykit/llm/scores.py` reads the rule file and gives each catalogue row its two skills with their provenance.

**Files:**
- Create: `src/emmykit/llm/scores.py`
- Create: `src/emmykit/llm/data/scores_rule.toml`
- Create: `tests/test_llm_scores.py`
- Modify: `tests/_llm_samples.py` (`sample_rule`)

**Acceptance Criteria:**
- [ ] `score_rows(sample_catalogue().entries.values(), sample_scores(), sample_rule())` gives exactly the table under "The sample data", for every row of the sample catalogue.
- [ ] The packaged rule file loads and equals `sample_rule()` in its metrics and its alias.
- [ ] A local row, and every row when a document is `None`, gets `Skill(None, "none")` for the skills that document feeds.
- [ ] `scores_problems` reports each condition listed below and nothing for the sample.

**Verify:** `pixi run -q python -m pytest tests/test_llm_scores.py -q -p no:cacheprovider` → all pass.

**Interfaces:**

```python
RULE_PATH: Final = Path(__file__).parent / "data" / "scores_rule.toml"
MIN_NEWER_VERSION_MODELS: Final = 8

class ScoreRuleError(ValueError): ...

@dataclass(frozen=True)
class ScoreRule:
    code_metrics: tuple[MetricId, ...]          # in order; the first that scores a model wins
    general_aliases: Mapping[str, str]          # a models.dev or host display name -> an Epoch display name
    source: str                                 # the file it came from
    @property
    def benchmark_names(self) -> frozenset[str]: ...

@dataclass(frozen=True)
class Skill:
    value: float | None
    source: str        # "measured", "inherited:<lab/model>" or "none"

@dataclass(frozen=True)
class RowScores:
    general: Skill
    code: Skill

UNKNOWN: Final = Skill(None, "none")

def load_rule(path: Path | None = None) -> ScoreRule: ...
def normalize_name(name: str) -> str: ...                    # lower case, letters and digits only
def percentiles(scores: Mapping[str, float]) -> dict[str, float]: ...
def score_rows(rows: Iterable[CatalogueEntry], data: ScoresData, rule: ScoreRule) -> dict[str, RowScores]: ...
def scores_problems(data: ScoresData, rule: ScoreRule, *,
                    min_models: int = MIN_NEWER_VERSION_MODELS) -> list[str]: ...
```

`data/scores_rule.toml`, with a header comment that says it is hand-maintained, that the owner accepted it on 2026-12-24, and where the report is:

```toml
[general.aliases]
"Mistral Small 3.1 24B" = "Mistral Small 3.1"

[[code.metrics]]
name = "Terminal-Bench"
version = "4.1"
variant = "max effort"

[[code.metrics]]
name = "DeepSWE"
version = "1.1"
```

`load_rule` rejects, with a `ScoreRuleError` that names the file: an unreadable or malformed file, an unknown table or key, no code metric, a metric without a `name`, and any empty or padded string.

**The algorithm.** It is the trial script's (`load`, `general_measured`, `code_measured`, `with_inheritance` in `scripts/llm_scores_spike.py`), with the differences marked.

- `percentiles`: with `n` scores, a score's rank is `(below + tied / 2) / (n - 1)`, where `below` counts lower scores and `tied` counts other equal ones. Fewer than two scores give `{}`.
- **Rows.** Local rows get `UNKNOWN` for both skills *(new)*. For the others, per host: group the rows by display name with a trailing `" (latest)"` removed. A row's twins are the rows of its group, but only when the group holds a row whose display name is exactly the plain name. A row's keys are, for itself and then each twin, `canonical or f"{host}/{model_id}"`, kept when `data.benchmarks.entries` has it, without repeats. A row's names are its display name, the entry names of its keys, and its twins' display names.
- **The pool** is every entry of `data.benchmarks.entries`: one key, one name, `lab`, `family`, `release_date`.
- **General skill, measured.** Rank `data.epoch.scores`. A normalized Epoch name that two display names share matches nothing *(new: the script raised)*. A model's value is the rank of the first of its names that matches, where a name is first replaced by its alias if `rule.general_aliases` has one (both sides compared normalized).
- **Code skill, measured.** Rank each rule metric on its own. A model's value in a metric is that of the first of its keys that has one. The skill is the value in the first metric of the rule that has one.
- **Inherited**, for each skill separately, for a row with no measured value: among pool models that have a measured value, whose `lab` and `family` equal the row's (both known), and whose `release_date` is known and earlier than the row's, take the one with the greatest `(release_date, key)`. The source is `f"inherited:{key}"`. A row without a release date inherits nothing.
- Otherwise `UNKNOWN`.

`scores_problems` returns one line for each of:

- `no scores data: Epoch index`, `no scores data: benchmarks` (a document is `None`);
- `ambiguous Epoch names: <A>, <B>` (display names that normalize alike, sorted);
- `alias target not in the Epoch index: <name>`;
- `benchmark not in the data: <name>; run refresh` (a rule metric's name is not in `data.benchmarks.names`);
- `metric has fewer than 2 scores: <label>` (its name is there, its scores are not);
- `newer version available: <label> (<n> models)`: a metric of the data with the same name, variant and dataset as a rule metric, a higher version (compared as dotted integers; a version that is not dotted integers is ignored) and at least `min_models` scores. Only the highest such version is reported.

**Steps:**

- [ ] **Step 1: Write the failing tests.** In `tests/test_llm_scores.py`, at least:
  - `test_percentiles_share_the_mean_rank_among_ties`: `percentiles({"a": 60, "b": 60, "c": 45, "d": 30, "e": 20}) == {"a": 0.875, "b": 0.875, "c": 0.5, "d": 0.25, "e": 0.0}`; one score gives `{}`.
  - `test_the_sample_rows_get_the_expected_skills`: the whole table, one assertion per row and skill, values with `pytest.approx`.
  - `test_the_first_metric_wins_over_a_better_later_one`: `anthropic/claude-sonnet-5-6` has code 0.875, not 1.0 and not 0.9375.
  - `test_another_variant_is_another_metric`: with the DeepSWE item removed from `mistral/mistral-large-4`, its code skill is `None`.
  - `test_a_parent_must_be_strictly_earlier`: `openai/gpt-free` inherits from `openai/gpt-5-luna`, not from `openai/gpt-6-luna`.
  - `test_the_most_recent_scored_parent_is_chosen`: with a further entry `openai/gpt-4-luna` (family `gpt-luna`, released 2025-01-01, Terminal-Bench 4.1 `max effort` 90.0) in the data, `openai/gpt-free` still names `openai/gpt-5-luna` as its parent; and of two scored parents released on the same day, the one whose key sorts last is named.
  - `test_another_version_is_another_metric`: a Terminal-Bench `4.0` `max effort` score of 99.0 for `openai/gpt-5-mini`'s entry gives that row no code skill and changes no other row's percentile.
  - `test_a_skill_of_zero_is_known`: `mistral/mistral-small-2603` general is `0.0` with a source other than `"none"`.
  - `test_the_alias_is_needed`: with an empty alias table, `mistral/mistral-small-2603` general is `None`.
  - `test_a_latest_row_uses_its_plain_twin`: on one host, rows named `"Zed 1 (latest)"` (no canonical) and `"Zed 1"` (canonical `lab/zed-1`, scored in both documents) give the first row the second's measured skills; with the plain row removed it gets nothing.
  - `test_two_epoch_names_that_normalize_alike_match_nothing`: an index with `"GPT 6 Sol"` and `"GPT-6 Sol"` leaves `openai/gpt-6-sol` general unknown, and `scores_problems` reports `ambiguous Epoch names: GPT 6 Sol, GPT-6 Sol`.
  - `test_a_row_without_lab_family_or_date_inherits_nothing`, parametrized over the three.
  - `test_local_rows_are_not_scored`: a local row named exactly like an Epoch model gets `UNKNOWN` twice.
  - `test_a_missing_document_makes_its_skill_unknown`: `ScoresData(epoch=None, benchmarks=...)` gives every general skill `UNKNOWN` and the code skills of the table; and the reverse.
  - `test_the_packaged_rule_is_the_accepted_one`: `load_rule()` has the two metrics in order and the one alias.
  - `test_a_bad_rule_file_is_an_error`, parametrized over the rejections listed above.
  - `test_scores_problems`, one case per line listed above (use `min_models=2` and a metric `MetricId("Terminal-Bench", "4.2", "max effort")` with two scores for the newer version; a `"5.0-beta"` version is ignored), and `scores_problems(sample_scores(), sample_rule()) == []`.
- [ ] **Step 2: Run them and see each fail.**
- [ ] **Step 3: Implement `scores.py` and write `scores_rule.toml`.**
- [ ] **Step 4: Run the Verify command and the quality gates.**
- [ ] **Step 5: Commit** as `feat: score catalogue rows from the accepted rule`.

---

### Task 3: Cache layers for the scores documents

**Goal:** The two scores documents are cached, refreshed and bundled through the same code as the catalogue.

**Files:**
- Modify: `src/emmykit/llm/refresh.py`
- Create: `tests/test_llm_scores_refresh.py`
- Unchanged, and must stay green: `tests/test_llm_refresh.py`

**Acceptance Criteria:**
- [ ] `tests/test_llm_refresh.py` passes without any edit: `load_catalogue`, `refresh_cache` and `write_snapshot` keep their signatures, behaviour and log messages.
- [ ] The freshness, clock-skew, lock, last-good-copy, retry-after-failure (`REFRESH_RETRY_AFTER`, with one marker file per document) and half-size rules exist once in `refresh.py`, used by all three documents.
- [ ] Each scores document has the catalogue's layers: fresh cache, refresh when allowed, last good copy, snapshot. With none of them usable, that part of `ScoresData` is `None` and one warning is logged; nothing raises.
- [ ] A failure of one document leaves the other untouched.
- [ ] A cached benchmarks file reduced with other benchmark names than those asked for is not fresh at any age, and its ETag is not sent.

**Verify:** `pixi run -q python -m pytest tests/test_llm_refresh.py tests/test_llm_scores_refresh.py -q -p no:cacheprovider` → all pass.

**Interfaces** (new; the three existing public functions are unchanged):

```python
EPOCH_CACHE_FILENAME: Final = "epoch_index.json"
BENCHMARKS_CACHE_FILENAME: Final = "benchmarks.json"
EPOCH_SNAPSHOT_PATH: Final = Path(__file__).parent / "data" / "epoch_index_snapshot.json"
BENCHMARKS_SNAPSHOT_PATH: Final = Path(__file__).parent / "data" / "benchmarks_snapshot.json"

def load_scores(cache_dir: Path, *, max_age: timedelta, refresh: str, now: datetime,
                benchmark_names: Collection[str], fetch: Fetcher = http_fetch,
                epoch_snapshot: Path = EPOCH_SNAPSHOT_PATH,
                benchmarks_snapshot: Path = BENCHMARKS_SNAPSHOT_PATH) -> ScoresData: ...

def refresh_scores(cache_dir: Path, *, now: datetime, benchmark_names: Collection[str],
                   fetch: Fetcher = http_fetch) -> dict[str, bool]: ...
    # {"Epoch index": True, "benchmarks": False}: whether each cache file was updated

def write_scores_snapshots(dest_dir: Path, *, now: datetime, benchmark_names: Collection[str],
                           fetch: Fetcher = http_fetch) -> None: ...
    # writes epoch_index_snapshot.json and benchmarks_snapshot.json into dest_dir
```

How the shared implementation is shaped (a description of one document: its URL, file names, snapshot path, and its reduce, validate and parse functions) is left to the implementer. Each document has its own lock file. The existing download limits (`FETCH_TOTAL_SECONDS`, `FETCH_MAX_BYTES`) apply to every document. Log messages for the scores documents name the document ("Epoch index", "benchmarks").

**Steps:**

- [ ] **Step 1: Write the failing tests** in `tests/test_llm_scores_refresh.py`, with a fake `fetch` that serves `epoch_zip_sample()` and `json.dumps(models_json_sample()).encode()` by URL and records its calls, and `tmp_path` as the cache folder. At least:
  - `test_fresh_caches_are_used_without_a_request`.
  - `test_old_caches_are_refreshed_with_their_etags`: each URL is requested once with that document's stored ETag.
  - `test_not_modified_keeps_the_data_and_renews_the_date`.
  - `test_a_failed_download_keeps_the_last_good_copy`: per document; one warning; the layer is `"stale-cache"`.
  - `test_one_document_failing_does_not_touch_the_other`: Epoch's fetch raises `OSError`, the benchmarks cache is replaced, the Epoch cache file's bytes are unchanged.
  - `test_a_malformed_download_is_not_written`: a zip without the member; a JSON list.
  - `test_without_a_cache_the_snapshot_is_used`: layer `"snapshot"`, with snapshot paths under `tmp_path`.
  - `test_with_nothing_usable_the_part_is_none`: no cache, missing snapshots, failing fetch: `ScoresData(None, None)`, two warnings, no exception.
  - `test_refresh_never_makes_no_request`.
  - `test_other_benchmark_names_force_a_full_download`: a young cache reduced with `{"Terminal-Bench"}`, loaded with `{"Terminal-Bench", "DeepSWE"}`: the benchmarks URL is requested with ETag `None`, and the new file has both names. With `refresh="never"` the old file is returned as it is.
  - `test_a_held_lock_skips_one_document_only`.
  - `test_a_failed_refresh_is_not_retried_within_the_hour`: per document, with its own marker; the other document is still refreshed.
  - `test_a_half_size_download_is_accepted_once_the_copy_is_stale`: per document, as for the catalogue.
  - `test_write_scores_snapshots_writes_two_valid_files`, and that a failed download writes neither.
- [ ] **Step 2: Run them and see each fail.**
- [ ] **Step 3: Restructure `refresh.py`** so one implementation serves three documents, then add the three functions. Run `tests/test_llm_refresh.py` after the restructuring and before adding anything: it must pass unedited.
- [ ] **Step 4: Run the Verify command and the quality gates.**
- [ ] **Step 5: Commit** as `feat: cache and refresh the scores documents like the catalogue`.

---

### Task 4: Bundled snapshots and the stored ranking

**Goal:** The package ships the two scores snapshots with their licence notice, and the ranking they give for the bundled catalogue is stored and checked by a test.

**Files:**
- Create: `src/emmykit/llm/data/epoch_index_snapshot.json`, `src/emmykit/llm/data/benchmarks_snapshot.json` (generated)
- Modify: `src/emmykit/llm/data/THIRD_PARTY_NOTICES.md`
- Create: `tools/llm_ranking.py`, `tests/data/llm_ranking.json` (generated), `tests/test_llm_ranking.py`
- Modify: `tests/test_llm_snapshot.py`, `RELEASING.md`

**Acceptance Criteria:**
- [ ] Both snapshots are written by `write_scores_snapshots` from the downloads in the git-ignored folder `.superpowers/sdd/llm-spike-data/` (`benchmark_data.zip`, `models.json`; their checksums are in the scores report), through a `fetch` that serves those files, with `now` set to `2026-12-24T16:10:00+00:00`. No request is made.
- [ ] Both snapshots load through `load_scores` as the last layer, and `scores_problems` on them with the packaged rule reports nothing.
- [ ] `THIRD_PARTY_NOTICES.md` credits Epoch AI as CC BY 4.0 asks: the title "Capabilities & benchmarking", the author Epoch AI, the source <https://epoch.ai/benchmarks>, the licence and its URL, that the retrieval time is the `fetched_at` inside the snapshot file, and that the data was reduced to model names and index values. The hand-written date in the existing models.dev notice is replaced the same way, and `RELEASING.md` no longer asks for that date to be edited. It says the benchmarks file is derived from models.dev under the MIT notice already there.
- [ ] `tools/llm_ranking.py` writes `tests/data/llm_ranking.json`: for every chat row that is not deprecated on `openai`, `anthropic` and `mistral` in the bundled catalogue snapshot, its name, both skills rounded to six places and both sources, sorted by name. `--check` exits 1 when the file differs.
- [ ] **The ranking reproduces the owner's.** For every row that is also in the `## Ranking` table of `docs/superpowers/specs/2026-12-24-llm-scores-spike.md`, `general_skill` equals the table's value to three places and `code_skill` equals the table's last column ("narrower code rule"), except `mistral/mistral-small-2603` and `mistral/mistral-small-latest`, whose general skill is now 0.316, inherited. Every other difference, and every row present on one side only, is listed in the task report with its cause.
- [ ] The built wheel contains both snapshots and the rule file.

**Verify:** `pixi run -q python -m pytest tests/test_llm_snapshot.py tests/test_llm_ranking.py -q -p no:cacheprovider` → all pass; `pixi run -q python tools/llm_ranking.py --check` → exit 0.

**Steps:**

- [ ] **Step 1: Write the failing tests.** In `tests/test_llm_snapshot.py`: the two snapshots are valid, load as the snapshot layer, cover both rule metrics with at least 20 scores each and at least 250 Epoch names, give `scores_problems == []`, and the notice names Epoch AI and CC BY 4.0. In `tests/test_llm_ranking.py`: the ranking computed from the three bundled files equals `tests/data/llm_ranking.json`; every value is `None` or within 0 to 1; a source is `"none"` exactly when its value is `None`; at least 30 rows have a general skill.
- [ ] **Step 2: Generate the two snapshots** with a throwaway script kept outside the repository, and write the notice.
- [ ] **Step 3: Write `tools/llm_ranking.py`**, loaded by the test the way `tests/test_readme_generator.py` loads `tools/generate_readme.py`, and generate the fixture.
- [ ] **Step 4: Compare with the report's table** and put the comparison in the task report.
- [ ] **Step 5: Add to `RELEASING.md`'s snapshot step:** `python -m emmykit.llm refresh --snapshot` now writes three files (Task 6); afterwards run `python tools/llm_ranking.py` and review the diff of `tests/data/llm_ranking.json` before committing it, because that diff is the change in which models get chosen.
- [ ] **Step 6: Build the wheel** (`uv build --wheel` into a folder outside the repository) and list the three data files in it.
- [ ] **Step 7: Run the Verify commands and the quality gates. Commit** as `feat: bundle scores snapshots and pin the ranking they give`.

---

### Task 5: Skills in `LLMs`

**Goal:** `LLMs` loads the scores with the catalogue and every model it reports carries its two skills and where each came from.

**Files:**
- Modify: `src/emmykit/llm/__init__.py` (`ModelInfo`, `_old_shape`, `LLMs.__init__`, `_load_models`, `_set_loaded`, `_build_model_info`, `describe_selection`)
- Modify: `tests/test_llm.py`, `tests/test_llm_selection.py`
- Modify: `tests/_baseline_signatures.json`, `CHANGELOG.md`, `README.md` (generated)

**Acceptance Criteria:**
- [ ] `LLMs(catalogue=..., scores=...)` uses the scores given. `LLMs(catalogue=...)` loads none: every skill is `None` unless overridden. `LLMs()` loads them with `load_scores`, using the config's cache folder, maximum age and refresh mode and the packaged rule's benchmark names, in the same `apply_config()` that loads the catalogue.
- [ ] Skills are computed with `score_rows` over all chat rows of the hosts in use, deprecated ones included, before the policy is applied, and are kept only for the rows that are loaded.
- [ ] `ModelInfo` has `code_skill_source` and `general_skill_source` (`str`, default `"none"`). `model_info[name]` has `code_skill`, `general_skill`, `code_skill_source` and `general_skill_source`.
- [ ] A value from `LLMConfig.model_scores` or `$LLM_MODEL_SCORES_JSON` wins and has the source `"override"`; the other skill of that model keeps its own value and source.
- [ ] `describe_selection()` gives both sources for each considered model, and a `"scores"` entry: `{"epoch": {"layer", "fetched_at"}, "benchmarks": {"layer", "fetched_at"}}`, with `None` values for a part that is absent.
- [ ] A scores document that is `None` changes nothing but the skills; `apply_config()` does not raise.
- [ ] The scores are loaded with the refresh mode the catalogue load used in that `apply_config()`, so nothing is downloaded when the catalogue was loaded with `"never"` (offline, or `only_local_models`).
- [ ] The steps from a catalogue to the loaded rows (hosts in use, a redirected host left out in strict mode, chat rows, deprecated rows left out unless named, overrides of rows left out removed, `apply_policy`, `score_rows`) are one function, which `_load_models` calls and Task 6 will call. Its name and home are the implementer's choice; `LLMs` behaves as before.
- [ ] `describe_selection()` gives, for each considered model, where its catalogue fields came from: `source` (`"models.dev"` or the local host id) and `lab_source`, which today are only in `ModelInfo.meta`.

**Verify:** `pixi run -q python -m pytest tests/test_llm.py tests/test_llm_selection.py -q -p no:cacheprovider` → all pass; then the full suite.

**Steps:**

- [ ] **Step 1: Write the failing tests**, with `LLMs(catalogue=sample_catalogue(), scores=sample_scores())` and keys for `openai`, `anthropic` and `mistral` set by `monkeypatch`. At least:
  - `test_model_info_carries_skills_and_sources`: `openai/gpt-6-sol` has `0.75`, `"measured"`, `0.875`, `"measured"`; `anthropic/claude-haiku-5-5` has `0.25` and `0.0`, both `"inherited:anthropic/claude-haiku-5"`.
  - `test_code_skill_strategy_picks_the_best_measured_model`: `hosts=["openai"]`, `code_skill_then_price` → `openai/gpt-6-sol`.
  - `test_a_tie_in_skill_goes_to_the_cheaper_model`: all three hosts, `code_skill_then_price` → `anthropic/claude-sonnet-5-6` (it ties `openai/gpt-6-sol` at 0.875 and costs less).
  - `test_a_known_zero_beats_unknown`: `hosts=["mistral"]`, `only_cleared_models=True`, `general_skill_then_price` → `mistral/mistral-small-2603`; with `code_skill_then_price` → `mistral/mistral-large-4`.
  - `test_an_override_wins_and_says_so`: `model_scores={"openai/gpt-6-luna": {"code": 0.99}}` → that model's `ModelInfo` has `code_skill == 0.99`, `code_skill_source == "override"`, `general_skill == 0.5`, `general_skill_source == "measured"`.
  - `test_a_catalogue_without_scores_leaves_skills_unknown`: `LLMs(catalogue=sample_catalogue())` → every loaded model has `None` and `"none"` twice.
  - `test_strict_mode_keeps_no_scores_for_refused_models`: with `only_cleared_models=True`, `mistral/zai-glm-5-4` is in neither `model_info` nor `describe_selection()`.
  - `test_describe_selection_reports_sources_and_the_scores_layers`.
  - `test_scores_load_with_the_catalogue`: with `emmykit.llm.load_catalogue` and `emmykit.llm.load_scores` replaced by recorders that return the samples, `LLMs().apply_config(LLMConfig(cache_dir=tmp_path, catalogue_refresh="never"))` calls `load_scores` once with that folder, `refresh="never"` and `benchmark_names == {"Terminal-Bench", "DeepSWE"}`.
  - `test_absent_scores_do_not_break_apply_config`: `scores=ScoresData()`.
- [ ] **Step 2: Run them and see each fail.**
- [ ] **Step 3: Implement.** Keep the file's existing layout style; do not reformat it.
- [ ] **Step 4: Update the baseline entry for `ModelInfo`, add the CHANGELOG lines** (the two new fields; skills now come from Epoch AI's index and models.dev's benchmark entries; `LLMs(scores=...)`), **and regenerate the README.**
- [ ] **Step 5: Run the Verify commands. Commit** as `feat: give every model its skills and where they came from`.

---

### Task 6: Skills on the command line

**Goal:** `refresh` keeps all three documents current, `show` prints both skills with their sources, and `check` reports what in the scores needs attention.

**Files:**
- Modify: `src/emmykit/llm/__main__.py`
- Modify: `tests/test_llm_cli.py`
- Modify: `CHANGELOG.md`

**Acceptance Criteria:**
- [ ] `main()` takes `scores: ScoresData | None = None`, used instead of loading, as `catalogue` is. Otherwise `show` and `check` load the scores with the same cache folder and refresh mode as the catalogue.
- [ ] `refresh` updates the catalogue and both scores documents, prints one line for each, and exits 1 if any was not updated. `refresh --snapshot [PATH]` also writes the two scores snapshots into the folder of the catalogue snapshot.
- [ ] `show` adds four columns after the release date: general skill, its source, code skill, its source. A skill prints with three decimals, or `?` when unknown. After the `catalogue:` line it prints `epoch index: <layer>, fetched <date>` and `benchmarks: <layer>, fetched <date>`, or `<name>: none` for an absent document.
- [ ] `check` prints, after its `checked:` line, `skills: general known for <g> of <n>, code for <c> of <n>`, and adds these problems: every line of `scores_problems`, each prefixed `scores: `; `scores: no measured general skill on host <id>` and `scores: no measured code skill on host <id>` for a host in view none of whose chat rows has the source `"measured"` (skipped for a skill whose document is absent, which is already reported); and `stale data: the <document> is <n> days old` past `STALE_WARNING_AGE`.
- [ ] `show` and `check` build their view with the function Task 5 extracted, so the command line and `LLMs` cannot drift apart. `show` still lists deprecated rows (marked) and rows with an unknown price (as `?`). `show --strict` no longer lists the rows of a host that a base-URL variable redirects, since `LLMs` does not load them.
- [ ] `show` prints a header row that names every column, with the unit of the two prices (USD per million tokens).

**Verify:** `pixi run -q python -m pytest tests/test_llm_cli.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Write the failing tests**, with `catalogue=sample_catalogue()`, `scores=sample_scores()` and `now=FETCHED + timedelta(hours=1)`. At least:
  - `test_show_prints_skills_and_sources`: `show --all-hosts --no-strict`: the line of `openai/gpt-6-sol` ends `0.750  measured  0.875  measured`; that of `mistral/mistral-small-2603` ends `0.000  inherited:mistral/mistral-small-3-1  ?  none`; the output has `epoch index: memory, fetched 2026-12-24` and `benchmarks: memory, fetched 2026-12-24`.
  - `test_check_counts_known_skills`: `environ={"OPENAI_API_KEY": "k"}` → `checked: 5 models on openai`, `skills: general known for 2 of 5, code for 3 of 5`, `ok`, exit 0.
  - `test_check_reports_a_host_with_no_measured_skill`: `environ={"MISTRAL_API_KEY": "k"}` → `skills: general known for 1 of 4, code for 2 of 4`, the problem `scores: no measured general skill on host mistral`, no such line for code, exit 1.
  - `test_check_reports_rule_problems`: scores whose benchmarks were reduced with `{"Terminal-Bench"}` only → `scores: benchmark not in the data: DeepSWE; run refresh`, exit 1.
  - `test_check_reports_absent_and_stale_scores`: `scores=ScoresData()` → the two `scores: no scores data:` lines and no "no measured" lines; scores fetched 31 days before `now` → the two `stale data:` lines.
  - `test_refresh_updates_three_documents`: a fake `fetch` serving all three URLs → three lines, exit 0; with the Epoch URL failing → exit 1 and the other two files written.
  - `test_refresh_snapshot_writes_three_files` into `tmp_path`.
  - `test_show_without_scores_prints_question_marks`.
  - `test_show_has_a_header_row`: the first line names the columns, in order.
  - `test_show_and_llms_agree`: for the sample catalogue, the packaged policy and keys for `openai`, `anthropic` and `mistral`, the names `show --strict` prints without a deprecated mark equal the keys of `LLMs.model_info` under `only_cleared_models=True`; and both give each of them the same two skills.
- [ ] **Step 2: Run them and see each fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Add the CHANGELOG lines. Run the Verify command and the quality gates.**
- [ ] **Step 5: Commit** as `feat: report skills in the llm command line`.

---

### Task 7: Wrap up the stage

**Goal:** The repository's records match what was built, the trial script is gone, and the stage is verified from a clean state.

**Files:**
- Delete: `scripts/llm_scores_spike.py`
- Modify: `docs/superpowers/specs/2026-12-24-llm-scores-spike.md` (the paragraph that says how to reproduce it), `CHANGELOG.md`, `PROGRESS.md`, `docs/superpowers/specs/2026-12-23-llm-modernization-design.md` (status line only)

**Acceptance Criteria:**
- [ ] `pixi run -q python -m pytest -q -p no:cacheprovider` passes with no failures and no skips.
- [ ] `pixi run -q python -m pytest --cov -q -p no:cacheprovider` reports `scores_data`, `scores`, `refresh` and `__main__` at 90% line coverage or better.
- [ ] `pixi run -q ruff check` and `mypy --follow-imports=silent` are clean on every module under `src/emmykit/llm/` except `__init__.py`, and on `tools/llm_ranking.py`.
- [ ] The report says that its generated sections came from a script removed in this commit, names the commit that last held it, and says the rule now lives in `src/emmykit/llm/scores.py` and `data/scores_rule.toml`.
- [ ] The module docstring of `emmykit.llm` says what the module does and describes the command line, the `EMMYKIT_LLM_*` variables, where the cache is and how to turn the downloads off, how to write a policy file, how to declare a local endpoint, and where skills come from; the generated README carries it.
- [ ] `CHANGELOG.md`'s `[Unreleased]` section describes skills from open data, the three `refresh` documents, the new `show` columns and `check` lines, and the two `ModelInfo` fields.
- [ ] `PROGRESS.md` names the next action (the owner's release of 0.8.0 and the live smoke script for stage 3), lists what this plan deferred, and records the calls listed at the top of this plan under "Cross-cutting decisions".
- [ ] `git status --short` shows only the pre-existing untracked and modified entries.

**Verify:** `pixi run -q python -m pytest --cov -q -p no:cacheprovider | tail -30` → no failures, the four modules at ≥ 90%.

**Steps:**

- [ ] **Step 1: Run the full verification** and fix what it shows, with a test first for any behaviour change.
- [ ] **Step 2: Delete the script and bring the report, the CHANGELOG, `PROGRESS.md` and the design's status line up to date.**
- [ ] **Step 3: Commit** as `docs: close out the scores stage of the LLM work`.

---

## Rulings made while carrying out this plan

Decisions taken on the owner's behalf while the plan was carried out, in the order they were made, copied from the execution ledger. Each gives what was decided, why, and what it costs if it is wrong. The owner can overturn any of them. "T5", "I-1", "M-6" and the like are task numbers of this plan and finding numbers of its reviews.

1. score_rows never uses a deprecated row as a twin, and a deprecated row is scored from its own key and display name only — the trial ranking the owner accepted took twins among current rows, and "X (latest)" no longer means a deprecated X — costs a missed score for a latest-alias whose dated row was just deprecated if wrong
2. with benchmarks=None every code skill is unknown and a general skill is measured only where the row's own display name matches Epoch; nothing is inherited (no pool) — the entries live in the benchmarks document — costs nothing if wrong
3. T6's show tests compare cells (split on runs of spaces), not literal spacing — show pads to column width — costs nothing if wrong
4. I2 is fixed in Task 1 — against a previous file reduced with the same benchmark names, a benchmarks file with fewer than half as many scores in total is rejected — the design requires a collapsed download to keep the last good copy, and the plan's rule counted entries only — costs a rejected refresh if a rule benchmark really loses half its scores (accepted again once the copy is 30 days old)
5. I2 — the pre-flight ruling is amended, not the code: with benchmarks=None a row's names are its own display name and its twins' display names (catalogue data); only entry names and inheritance are lost — the twin rule is part of the accepted algorithm and the value is the right model's — costs nothing if wrong; a test must pin it
6. a deprecated row is scored from its own key, that key's entry name and its own display name (the reviewer asked to confirm) — "own key" includes the entry it names — costs nothing if wrong
7. in strict mode a skill's source may read inherited:<lab/model> for a benchmark entry whose host row the policy refused — the source names where a number came from (an entry of the same, cleared lab), not a model that is loaded or callable — costs a refused model's name appearing in describe_selection() if wrong; the two docstrings that say it cannot happen are corrected in Task 7
8. in Task 7 the implementer changes only PROGRESS.md's "Next action" line; the controller writes its deferred list and decisions after the whole-branch review — the list lives in this ledger, which the implementer does not read — costs nothing if wrong
9. Task 7's four Important findings are text corrections and join the single fix wave of the whole-branch review instead of a fix round of their own — the final review is already reading the same head, and one wave rebuilds context once — costs a slightly larger wave if wrong
10. I-1 — the benchmarks document knows the rule's metrics; a download in which a rule metric has under 8 scores is refused when the copy it would replace (cache, else the bundled snapshot) has 8 or more, with no expiry by age; LLMs warns once per starved rule metric; check's minimum rises from 2 to 8 — an upstream relabel must not silently change which model is chosen — costs a refused refresh while a benchmark genuinely loses its data if wrong (the last good copy keeps serving)
11. M-6/M-8 — the benchmarks file keeps scores for the rule's metrics only and a count for the other metrics of the named benchmarks (format 2); a cache reduced for another rule is never fresh, and a snapshot that serves the rule beats a cache that does not — the plan's call was "only what the rule uses is kept", and it cuts the redistributed third-party scores to a fifth — costs a download after every rule change if wrong
12. I-2 — the stored ranking covers all six default hosts and a coding skill names the metric that gave it; whether a fallback-metric score should be capped, marked or left is put to the owner with the 35 added rows; the default hosts stay six meanwhile — every value follows the accepted rule, and the release is the owner's act — costs a surprising choice for a user with a Google key if the owner releases without deciding
13. M-1 — a broken rule file is caught: one warning, every skill unknown; check and refresh report it and exit 1 — the plan's constraint is that a scores failure never breaks a call — costs a quieter failure of a broken install if wrong
14. M-5 — among equally recent scored parents the lowest value is inherited; dates are compared only at full-day precision; the 60 rows of the three main hosts must not change — picking by spelling is a guess — costs a slightly lower inherited skill for a few rows if wrong
15. M-2 and recommendation 3 — scores are loaded with refresh never when the catalogue's own refresh just failed, and are refreshed at most weekly — one failed source must not cost three timeouts, and skills move slowly — costs up to a week's delay for a new benchmark result if wrong
16. M-3, M-4, the two fix-before-merge items and Task 7's documentation findings join the wave; M-6 part 1 (the metric's unit field) and the rest of the triage are deferred to PROGRESS.md — costs nothing if wrong

Findings left open with a ruling:

- Fix wave: parked — two Epoch names that collide where no known model has that name cannot be settled in the rule file (the alias then reports "alias matches no model"); check would exit 1 for everyone and block the release suite — Ruling: real, not in today's data (no collision exists), no skill is wrong; deferred with its suggested fix (report a collision only when an entry or row has that name) — costs a code change at the release where Epoch first adds such a pair
- Fix wave: parked — a source URL with a tab or newline inside an excluded host is kept by the new substring test — Ruling: theoretical, none in the data; deferred with its fix (also search the parsed host)
- Fix wave: parked — once the bundled Epoch snapshot is over 30 days old, a first run with no cache accepts a much smaller Epoch download — Ruling: as the brief settled for the size rule; a minimum count that age never lifts is deferred
