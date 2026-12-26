# LLM Modernization, Stages 0–1 (Package, Catalogue, Cleared Policy) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers-extended-cc:subagent-driven-development (recommended) or superpowers-extended-cc:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `emmykit.llm` takes its candidate models from a cached, validated catalogue (models.dev plus local servers) under a fail-closed cleared policy, with the hand-written model table and the Ollama code deleted; and a scores trial run is ready for the owner's review.

**Architecture:** `llm.py` becomes the package `emmykit/llm/`. The existing code moves unchanged into `llm/__init__.py` and stays there in this plan; new single-purpose modules sit beside it (`catalogue`, `models_dev`, `refresh`, `policy`, `local`, `__main__`). `LLMs` keeps its methods but builds its candidates from catalogue rows through a read-only `model_info` view, so the retry, failover and throttle code is untouched until its own later plan.

**Tech Stack:** Python 3.12 standard library only in new modules (`urllib`, `tomllib`, `dataclasses`, `json`, `argparse`); pytest; pixi. LiteLLM stays a lazy, optional import inside functions.

**Spec:** `docs/superpowers/specs/2026-12-23-llm-modernization-design.md` (approved 2026-12-24). Facts and measurements: `docs/superpowers/specs/2026-12-23-llm-modernization-research.md`.

**Scope:** design stages 0 and 1, plus the scores spike of stage 2 (data only). Stage 2's implementation, stage 3 (transport and client), stage 4 (limiter) and stage 5 each get their own plan, because they depend on inputs that do not exist yet: the owner's accepted scoring rule, and the fixtures from the owner's live smoke script. Nothing in this plan is released; the version stays 0.7.0.

**Deferred from design section 5.2 to the stage 3 plan**, where the transport seam arrives: filling a missing limit or price from LiteLLM's cost map and reading its `deprecation_date`; and asking the transport, not models.dev's variable names, whether a host's credentials are present. For the owner's three hosts models.dev lacks no limit or price today, and each host's single key variable is the right check.

## Global Constraints

- **Environment.** Run everything through pixi: `pixi run -q python -m pytest ...`. Never run bare `pixi install`, `pixi add` or `pixi update` (see `AGENTS.md`); this plan adds no dependency.
- **No network and no keys in tests.** Every fetch is injected as a function argument. No test may import `litellm` at module level. No provider key ever enters this environment and no live provider call is made. The only network access allowed is in Tasks 1 and 13: public, key-less downloads (the data files, and the build backend that `uv build` fetches), sent with a generic `User-Agent` and nothing about the owner or project.
- **New modules are stdlib-only** at import time. Third-party imports go inside functions.
- **Red/green TDD** for every behaviour (`CLAUDE.md`), following the `test-design` skill: each test's docstring says what would make it fail. Task 1 is a spike and is exempt.
- **Quality gates for every new or changed file under `src/emmykit/llm/` except `__init__.py`, and for every new test file:**
  `pixi run -q ruff check <files>` clean, `pixi run -q ruff format <files>` applied, and `pixi run -q python -m mypy --follow-imports=silent <source files>` reports no issues. Never run `pixi run format` or `ruff format` on the whole repo or on `llm/__init__.py`: the existing code is not ruff-formatted and must not be reformatted.
- **Type hints and Google-style docstrings** on every new function, method and class.
- **The README is generated.** After any change under `src/emmykit/`, run `pixi run -q python tools/generate_readme.py` and commit `README.md` in the same commit. Check freshness with `pixi run -q python -m pytest tests/test_readme_generator.py -q`, never with `--check` (it fails in any container). The two `COMPUTER_NAME` lines will change to this container's hostname; that is expected.
- **Public surface changes** update, in the same commit: `tests/_baseline_signatures.json`, `__all__` and the import block in `src/emmykit/__init__.py`, `tools/_layout.json`, and a line under `## [Unreleased]` in `CHANGELOG.md`. Breaking commits use `!`. Regenerate a baseline entry with:

  ```bash
  pixi run -q python - <<'EOF'
  import inspect, json
  from pathlib import Path
  import emmykit
  names = ["LLMConfig"]  # the names whose surface changed or were added
  path = Path("tests/_baseline_signatures.json")
  base = json.loads(path.read_text())
  for name in names:
      obj = getattr(emmykit, name)
      entry = {"kind": type(obj).__name__}
      try:
          entry["signature"] = str(inspect.signature(obj)).replace(str(Path.home().resolve()), "~")
      except (TypeError, ValueError):
          pass
      base[name] = entry
  path.write_text(json.dumps(base, indent=2, sort_keys=True) + "\n")
  EOF
  ```

  The baseline was recorded with `only_cleared_models: 'bool' = False`; keep that literal if this machine computes something else. Delete a removed name's entry by hand.
- **Commits.** Conventional Commits, imperative mood. Run `pixi run -q pre-commit run --all-files` before each commit. End every commit message with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`. Never stage `model_registry/`, `old_conversation/`, `.claude/`, `AGENTS.md` or `.gitignore`.
- **Generated versus hand-maintained.** `catalogue_snapshot.json` and cache files are only ever written by code. `cleared_policy.toml` is only ever written by a person.
- **Strict-mode invariant.** With `only_cleared_models=True`, a row that is not cleared never becomes a candidate, never appears in `model_info`, `list_candidates()` or `describe_selection()`, and is never sent.
- **Unknown is never a default.** A missing limit, price, lab or skill is `None` in catalogue data. No 0.5 skill, 8,192 context or 9e9 price is ever invented.
- **Keep `PROGRESS.md` current**: refresh its "Next action" line in each task's commit.

**User decisions (already made):**

- Endpoints: "I uaw OpenAI, Anthropic and Mistral directly, and I want to use local llama.cpp or vLLM eventually. I wrote this code before learning that using Ollama is not a good idea. I do not have plans to use a cloud platform, an aggregator or an institutional gateway."
- Reach: "I might use a handful of endpoints today but I was hoping to use more soon."
- Approach: "the revised C works for me" (LiteLLM stays the default transport behind a seam; `model_registry.py` is reworked, not discarded).
- Design and live calls: "Approved. And I'll run a small script." (The owner makes all live provider calls on their own machine.)
- Approved with the design: canonical `host/model_id` names; `cleared` is a fail-closed allowlist of labs and hosts; a local model is cleared only by explicit declaration; an unknown price is not zero; stages 1 and 2 are released together.

## Review Focus

Inputs the design implies but does not spell out, most likely first. Each has a test in the task named.

1. **Two active hosts offer the same bare model id** (`claude-sonnet-5-6` on `anthropic` and on a mirror). Expected: the bare id is refused with a `ValueError` naming both canonical names; the canonical name works. Tasks 3 and 11.
2. **The cache file is truncated, or the cache folder cannot be written.** Expected: one warning, the next layer is used, no exception reaches the caller. Task 5.
3. **The user's policy file is malformed, has an unknown key, or lists a lab as both cleared and denied.** Expected: an error naming the file, on every machine; never a silent fall-back to the packaged policy. Task 6.
4. **A local server serves an id containing `/`** (`meta-llama/Llama-3.1-8B`) **or answers with junk.** Expected: the id round-trips through the canonical name and bare-id lookup; junk yields no rows and no exception. Tasks 3 and 8.
5. **An API key variable is set but empty.** Expected: the host is not active. Tasks 3 and 10.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/emmykit/llm/__init__.py` | The existing module, moved. `LLMs`, `LLMConfig`, `ModelInfo`, strategies. |
| `src/emmykit/llm/catalogue.py` | `HostInfo`, `CatalogueEntry`, `Catalogue`, name resolution, credential check. |
| `src/emmykit/llm/models_dev.py` | Turn models.dev data into the catalogue file format; validate; parse. |
| `src/emmykit/llm/refresh.py` | Cache layers, conditional fetch, safe replace, snapshot writer. |
| `src/emmykit/llm/policy.py` | The cleared policy: load, judge, apply, errors. |
| `src/emmykit/llm/local.py` | `LocalEndpoint` and discovery of a local server's models. |
| `src/emmykit/llm/__main__.py` | `python -m emmykit.llm refresh / show / check`. |
| `src/emmykit/llm/data/cleared_policy.toml` | The packaged policy. Hand-maintained. |
| `src/emmykit/llm/data/catalogue_snapshot.json` | The bundled snapshot. Generated. |
| `src/emmykit/llm/data/THIRD_PARTY_NOTICES.md` | models.dev's MIT notice. |
| `scripts/llm_scores_spike.py` | The scores spike. Not packaged. |
| `tests/_llm_samples.py` | Miniature models.dev data shared by the tests. |
| `tests/test_llm_*.py` | One test file per new module, plus `test_llm_selection.py`. |

---

### Task 0: Make `llm` a package

**Goal:** `src/emmykit/llm.py` becomes `src/emmykit/llm/__init__.py` with no change in behaviour, and the README generator understands packages and dotted submodules.

**Files:**
- Move: `src/emmykit/llm.py` → `src/emmykit/llm/__init__.py` (with `git mv`)
- Modify: `tools/generate_readme.py` (`_read_module_source`, `_gather`'s error text, the two `[source ↗]` links)
- Modify: `tests/test_readme_generator.py`
- Regenerate: `README.md`

**Acceptance Criteria:**
- [ ] `git show --stat -M HEAD` reports the move as a 100% rename.
- [ ] The full suite passes with the same count as before the task (4640 passed).
- [ ] `_module_path("a")`, `_module_path("pkg")` and `_module_path("pkg.sub")` resolve to `a.py`, `pkg/__init__.py` and `pkg/sub.py`.
- [ ] The README's `llm` source links point at `src/emmykit/llm/__init__.py`.

**Verify:** `pixi run -q python -m pytest -q -p no:cacheprovider` → `4642 passed` (two new tests), no failures.

**Interfaces:**
- `tools/generate_readme.py`: `_module_path(module: str) -> Path`. Tries `SRC_DIR / (module.replace(".", "/") + ".py")`, then `SRC_DIR / module.replace(".", "/") / "__init__.py"`; raises `FileNotFoundError(f"no source file for module {module!r} under {SRC_DIR}")`. Later tasks add layout keys such as `"llm.policy"`.

**Steps:**

- [ ] **Step 1: Write the failing generator tests** in `tests/test_readme_generator.py`, importing the generator module the way that file already does.

```python
def test_module_path_finds_files_packages_and_submodules(tmp_path, monkeypatch):
    """A module name maps to a.py, pkg/__init__.py or pkg/sub.py.

    Fails if only flat `<module>.py` files are understood.
    """
    (tmp_path / "pkg").mkdir()
    for rel in ("a.py", "pkg/__init__.py", "pkg/sub.py"):
        (tmp_path / rel).write_text("")
    monkeypatch.setattr(generate_readme, "SRC_DIR", tmp_path)

    assert generate_readme._module_path("a") == tmp_path / "a.py"
    assert generate_readme._module_path("pkg") == tmp_path / "pkg" / "__init__.py"
    assert generate_readme._module_path("pkg.sub") == tmp_path / "pkg" / "sub.py"
    with pytest.raises(FileNotFoundError, match="no source file for module 'missing'"):
        generate_readme._module_path("missing")


def test_llm_source_links_point_into_the_package():
    """Fails if a link still names src/emmykit/llm.py, which no longer exists."""
    readme = build_readme()
    assert f"{GITHUB_BASE}/src/emmykit/llm/__init__.py#L" in readme
    assert f"{GITHUB_BASE}/src/emmykit/llm.py" not in readme
```

- [ ] **Step 2: Run them; confirm both fail** (`AttributeError: _module_path`; the second on the first assertion).

Run: `pixi run -q python -m pytest tests/test_readme_generator.py -q -p no:cacheprovider`

- [ ] **Step 3: Move the module.** `mkdir src/emmykit/llm && git mv src/emmykit/llm.py src/emmykit/llm/__init__.py`. Change nothing inside it.

- [ ] **Step 4: Add `_module_path` to `tools/generate_readme.py`** and use it in `_read_module_source`; build both `[source ↗]` links and the `_gather` error text from `_module_path(module).relative_to(ROOT).as_posix()`.

- [ ] **Step 5: Regenerate the README and run the whole suite.**

Run: `pixi run -q python tools/generate_readme.py && pixi run -q python -m pytest -q -p no:cacheprovider`
Expected: `4642 passed`.

- [ ] **Step 6: Commit.**

```bash
git add src/emmykit/llm tools/generate_readme.py tests/test_readme_generator.py README.md PROGRESS.md
git commit -m "refactor: turn emmykit.llm into a package"
```

---

### Task 1: Scores spike

**Goal:** A reproducible report shows, for OpenAI, Anthropic and Mistral, how well each open skill source covers and joins the current chat models, proposes one rule each for `general_skill` and `code_skill`, and lists the ranking that rule produces.

**Files:**
- Create: `scripts/llm_scores_spike.py`
- Create: `docs/superpowers/specs/2026-12-24-llm-scores-spike.md`

**Acceptance Criteria:**
- [ ] `git diff --stat HEAD~1` touches only `scripts/`, `docs/` and `PROGRESS.md`; no file under `src/` or `tests/` changes.
- [ ] The report has these sections, in this order: `## Sources`, `## Coverage`, `## Proposed rule`, `## Ranking`, `## Unmatched models`, `## Open issues`. The script generates `## Coverage`, `## Ranking` and `## Unmatched models`; the other three are written by hand.
- [ ] `## Coverage` is a table with one row per host and source: chat models, models with a general score, models with a coding score.
- [ ] `## Proposed rule` states each rule in ten lines or fewer and names every metric it uses as *benchmark name + version + variant*; no rule pools two versions of one benchmark.
- [ ] `## Ranking` lists every non-deprecated chat model of the three hosts with `general_skill`, `code_skill` (0 to 1, or `unknown`) and the provenance of each (`measured`, `inherited:<model>`, none).
- [ ] Rerunning the script on the same downloads reproduces the three generated sections byte for byte.

**Verify:** `pixi run -q python scripts/llm_scores_spike.py --data-dir "$D" --check docs/superpowers/specs/2026-12-24-llm-scores-spike.md` → prints `report matches` and exits 0.

**Steps:**

- [ ] **Step 1: Download the inputs** into a fresh scratch folder `$D` (not in the repo), each with `curl -sS -A "generic-client"`:
  `https://models.dev/api.json`, `https://models.dev/models.json`, `https://epoch.ai/data/benchmark_data.zip`. Record each file's size and the download time in `## Sources`, with the licences (models.dev MIT; Epoch AI CC BY 4.0).

- [ ] **Step 2: Write `scripts/llm_scores_spike.py`**. `--data-dir DIR` prints the three generated sections as Markdown, each under its `## ` heading. `--check REPORT` instead exits 0 and prints `report matches` when each generated section appears verbatim in `REPORT`, else exits 1 naming the section that differs. The rule under test is a constant at the top of the script. It must, using only the standard library:
  - take chat rows as: `type` absent or `chat`, `"text"` in output modalities, `status != "deprecated"`;
  - join models.dev `benchmarks[]` (in `models.json`, keyed `lab/model`) to host rows by `canonical_model_id`;
  - join Epoch's `epoch_capabilities_index/eci_scores.csv` to host rows by normalized display name (lower-case, non-alphanumerics removed) against models.dev's `name`, and report the misses;
  - treat a metric as *benchmark name + version + variant* and report, per metric, how many of the three hosts' chat models it covers;
  - express a measured skill as the model's percentile rank, 0 to 1, among **all** models that metric covers;
  - apply inheritance: a model with no score takes the score of the most recent earlier-released model with the same lab and `family` that has one;
  - print the tables.

- [ ] **Step 3: Choose the rule.** Compare at least: Epoch's index alone for general skill; for coding skill, each coding metric that covers eight or more of the three hosts' chat models, and the mean percentile across them. Pick the rule with the best coverage that keeps each lab's flagship above its smallest current model, and say in `## Open issues` where it does not.

- [ ] **Step 4: Write the report**, placing the script's three sections among the hand-written ones in the order above, then run the Verify command.

- [ ] **Step 5: Commit.**

```bash
git add scripts/llm_scores_spike.py docs/superpowers/specs/2026-12-24-llm-scores-spike.md PROGRESS.md
git commit -m "docs: report the scores spike for the LLM catalogue"
```

---

### Task 2: Owner reviews the scores ranking

**Goal:** The owner's reply accepting or changing the proposed scoring rule is quoted in `PROGRESS.md` under "Cross-cutting decisions" on a line beginning `- **Scores rule (owner,`.

> **USER-ORDERED GATE — NON-SKIPPABLE.** This task was requested by the user in the current conversation. It MUST NOT be closed by walking around it, by declaring it "verified inline", or by substituting a cheaper check. Close only after every item in `acceptanceCriteria` has been re-validated independently, with output captured.

**Files:**
- Modify: `PROGRESS.md`

**Acceptance Criteria:**
- [ ] The owner has been shown the path of the spike report and a summary of its `## Proposed rule` and `## Ranking` sections, and has replied in the conversation.
- [ ] `PROGRESS.md` contains a line starting `- **Scores rule (owner, <date>):**` that quotes the owner's reply verbatim.
- [ ] If the owner asked for changes, the report has been updated and the owner has replied again; the quoted reply is the final one.

**Verify:** `rg -n '^- \*\*Scores rule \(owner, ' PROGRESS.md` → exactly one line.

**Steps:**

- [ ] **Step 1: Ask the owner** to review `docs/superpowers/specs/2026-12-24-llm-scores-spike.md`, giving the proposed rule and the top and bottom five of the ranking in the message. Do not proceed on silence.
- [ ] **Step 2: Record the reply** in `PROGRESS.md`, run the Verify command, and commit as `docs: record the owner's decision on the scores rule`.

This task does not block Tasks 3 to 14. The plan for stage 2 is written after it closes.

---

### Task 3: Catalogue data model

**Goal:** `emmykit/llm/catalogue.py` defines hosts, rows and a catalogue with canonical names, bare-id resolution and a credential check.

**Files:**
- Create: `src/emmykit/llm/catalogue.py`
- Create: `tests/test_llm_catalogue.py`

**Acceptance Criteria:**
- [ ] `CatalogueEntry.name` is `f"{host}/{model_id}"`, including when `model_id` itself contains `/`.
- [ ] `Catalogue.resolve` returns the row for a canonical name, and for a bare id offered by exactly one host.
- [ ] A bare id offered by two hosts raises `AmbiguousModelError` (a `ValueError`) whose message lists both canonical names; an unknown name raises `KeyError`.
- [ ] `credentials_present` is true only when at least one of the host's variables is set to a non-blank string, and always true for a local host.
- [ ] `is_chat`, `is_deprecated` and `price_known` behave as the Interfaces block says.

**Verify:** `pixi run -q python -m pytest tests/test_llm_catalogue.py -q -p no:cacheprovider` → all pass.

**Interfaces:**

```python
class AmbiguousModelError(ValueError): ...

@dataclass(frozen=True)
class HostInfo:
    id: str                       # "openai", or "local:<name>"
    name: str                     # display name, "OpenAI"
    env: tuple[str, ...] = ()     # credential variable names
    api: str | None = None        # base URL when the source declares one
    openai_compatible: bool = False
    is_local: bool = False

@dataclass(frozen=True)
class CatalogueEntry:
    host: str
    model_id: str
    display_name: str
    family: str | None = None
    canonical: str | None = None          # "lab/model" from the source
    lab: str | None = None                # resolved lab; None = unknown
    lab_source: str | None = None         # "canonical", "family" or "declared"
    release_date: str | None = None       # ISO date
    context: int | None = None
    max_output: int | None = None
    price_input: float | None = None      # USD per token
    price_output: float | None = None
    type: str | None = None               # None or "chat" means chat
    status: str | None = None             # "deprecated", "beta", "alpha" or None
    accepts_temperature: bool | None = None
    open_weights: bool | None = None
    output_modalities: tuple[str, ...] = ("text",)
    is_local: bool = False
    parameters: float | None = None
    # properties:
    #   name -> f"{host}/{model_id}"
    #   is_chat -> type in (None, "chat") and "text" in output_modalities
    #   is_deprecated -> status == "deprecated"
    #   price_known -> is_local, or both prices are not None and at least one is > 0

@dataclass(frozen=True)
class Catalogue:
    hosts: Mapping[str, HostInfo]
    entries: Mapping[str, CatalogueEntry]     # keyed by canonical name
    family_labs: Mapping[str, str]
    fetched_at: datetime | None = None
    layer: str = "memory"                     # "cache", "stale-cache", "snapshot", "memory"
    def resolve(self, name: str) -> CatalogueEntry: ...
    def restrict(self, host_ids: Collection[str]) -> Catalogue: ...
    def extended(self, hosts: Iterable[HostInfo], entries: Iterable[CatalogueEntry]) -> Catalogue: ...

def credentials_present(host: HostInfo, environ: Mapping[str, str]) -> bool: ...
```

**Steps:**

- [ ] **Step 1: Write the failing tests.**

```python
from emmykit.llm.catalogue import (AmbiguousModelError, Catalogue, CatalogueEntry,
                                   HostInfo, credentials_present)

def _cat(*entries: CatalogueEntry) -> Catalogue:
    hosts = {e.host: HostInfo(id=e.host, name=e.host.title()) for e in entries}
    return Catalogue(hosts=hosts, entries={e.name: e for e in entries}, family_labs={})

A = CatalogueEntry(host="anthropic", model_id="claude-sonnet-5-6", display_name="Claude Sonnet 5.6")
M = CatalogueEntry(host="mirror", model_id="claude-sonnet-5-6", display_name="Claude Sonnet 5.6")
L = CatalogueEntry(host="local:vllm", model_id="meta-llama/Llama-3.1-8B", display_name="x", is_local=True)

def test_canonical_name_joins_host_and_model_id():
    assert A.name == "anthropic/claude-sonnet-5-6"
    assert L.name == "local:vllm/meta-llama/Llama-3.1-8B"

def test_resolve_accepts_a_canonical_name_and_a_unique_bare_id():
    cat = _cat(A, L)
    assert cat.resolve("anthropic/claude-sonnet-5-6") is A
    assert cat.resolve("claude-sonnet-5-6") is A
    assert cat.resolve("meta-llama/Llama-3.1-8B") is L          # bare id containing "/"

def test_bare_id_on_two_hosts_is_refused_naming_both():
    with pytest.raises(AmbiguousModelError) as err:
        _cat(A, M).resolve("claude-sonnet-5-6")
    assert "anthropic/claude-sonnet-5-6" in str(err.value) and "mirror/claude-sonnet-5-6" in str(err.value)
    assert _cat(A, M).resolve("mirror/claude-sonnet-5-6") is M

def test_unknown_name_is_a_key_error():
    with pytest.raises(KeyError):
        _cat(A).resolve("gpt-nope")

@pytest.mark.parametrize(("environ", "expected"), [
    ({"K": "sk-1"}, True), ({"K": ""}, False), ({"K": "   "}, False), ({}, False), ({"K2": "x"}, True)])
def test_credentials_need_a_non_blank_variable(environ, expected):
    assert credentials_present(HostInfo(id="h", name="H", env=("K", "K2")), environ) is expected

def test_a_local_host_needs_no_credentials():
    assert credentials_present(HostInfo(id="local:x", name="x", is_local=True), {}) is True

@pytest.mark.parametrize(("kwargs", "known"), [
    ({"price_input": 1e-6, "price_output": 2e-6}, True), ({"price_input": 0.0, "price_output": 0.0}, False),
    ({"price_input": None, "price_output": 2e-6}, False), ({"is_local": True}, True)])
def test_price_is_unknown_when_missing_or_zero_on_a_remote_host(kwargs, known):
    assert CatalogueEntry(host="h", model_id="m", display_name="m", **kwargs).price_known is known

@pytest.mark.parametrize(("kwargs", "chat"), [
    ({}, True), ({"type": "chat"}, True), ({"type": "embedding"}, False), ({"output_modalities": ("audio",)}, False)])
def test_only_text_chat_rows_are_chat(kwargs, chat):
    assert CatalogueEntry(host="h", model_id="m", display_name="m", **kwargs).is_chat is chat
```

Also test `restrict` (keeps only the named hosts' rows and hosts, same `family_labs`) and `extended` (adds rows and hosts, returns a new catalogue, leaves the original unchanged).

- [ ] **Step 2: Run; confirm `ModuleNotFoundError: emmykit.llm.catalogue`.**
- [ ] **Step 3: Implement `catalogue.py`** to the Interfaces block. `resolve` looks up the exact key first, then rows whose `model_id == name`.
- [ ] **Step 4: Run the Verify command and the quality gates.**
- [ ] **Step 5: Commit** as `feat: add the LLM catalogue data model`.

---

### Task 4: Read models.dev data

**Goal:** `emmykit/llm/models_dev.py` turns a models.dev `api.json` into the catalogue file format, validates such a file, and parses it into a `Catalogue`.

**Files:**
- Create: `src/emmykit/llm/models_dev.py`
- Create: `tests/_llm_samples.py`
- Create: `tests/test_llm_models_dev.py`

**Acceptance Criteria:**
- [ ] Prices convert from USD per million tokens to USD per token; a row without `cost` has `None` prices.
- [ ] `family_labs` is built from every host in the input even when `hosts=` selects a subset, and holds only families seen with exactly one lab.
- [ ] A row with no `canonical_model_id` gets its lab from `family_labs`; with neither, `lab is None`. `lab_source` says which: `"canonical"`, `"family"` or `None`.
- [ ] A row with a field of the wrong type keeps that field as `None`; reducing never raises because of one bad row.
- [ ] Validation rejects: a wrong `format`, a missing or empty required host, a non-mapping `hosts` or `family_labs`, and a file with fewer than half the rows of `previous`.

**Verify:** `pixi run -q python -m pytest tests/test_llm_models_dev.py -q -p no:cacheprovider` → all pass.

**Interfaces:**

```python
FORMAT_VERSION: Final = 1
REQUIRED_HOSTS: Final = ("openai", "anthropic", "mistral")
class CatalogueDataError(ValueError): ...

def reduce_models_dev(api: Mapping[str, Any], *, fetched_at: datetime, etag: str | None = None,
                      hosts: Collection[str] | None = None) -> dict[str, Any]: ...
def validate_catalogue_file(data: Mapping[str, Any], *, previous: Mapping[str, Any] | None = None,
                            required_hosts: Collection[str] = REQUIRED_HOSTS) -> None: ...
def parse_catalogue_file(data: Mapping[str, Any], *, layer: str) -> Catalogue: ...
```

The catalogue file format, version 1 (used by the cache and the bundled snapshot):

```json
{"format": 1, "source": "models.dev", "fetched_at": "2026-12-24T12:00:00+00:00", "etag": null,
 "family_labs": {"gpt-mini": "openai"},
 "hosts": {"openai": {"name": "OpenAI", "env": ["OPENAI_API_KEY"], "api": null, "openai_compatible": false,
   "models": {"gpt-6-sol": {"name": "GPT-6 Sol", "family": "gpt-sol", "canonical": "openai/gpt-6-sol",
     "release_date": "2026-06-01", "context": 1000000, "max_output": 64000,
     "price_input": 5e-06, "price_output": 2e-05, "type": null, "status": null,
     "temperature": true, "open_weights": false, "output": ["text"]}}}}}
```

`openai_compatible` is true when the source's `npm` is `"@ai-sdk/openai-compatible"`. `tests/_llm_samples.py` exports `FETCHED`, `models_dev_sample()` and `sample_catalogue()`.

**Steps:**

- [ ] **Step 1: Create `tests/_llm_samples.py`** with exactly this data (later tasks assert against it):

```python
"""Miniature models.dev data shared by the LLM tests."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from emmykit.llm.catalogue import Catalogue
from emmykit.llm.models_dev import parse_catalogue_file, reduce_models_dev

FETCHED = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)


def _row(model_id: str, name: str, family: str, *, canonical: str | None = None,
         cost: tuple[float, float] | None = (2.0, 10.0), context: int = 200_000,
         output: int = 64_000, released: str = "2026-06-01", **extra: Any) -> dict[str, Any]:
    """Build one models.dev model row."""
    row: dict[str, Any] = {
        "id": model_id, "name": name, "family": family, "release_date": released,
        "modalities": {"input": ["text"], "output": ["text"]},
        "limit": {"context": context, "output": output},
        "open_weights": False, "temperature": True,
    }
    if canonical is not None:
        row["canonical_model_id"] = canonical
    if cost is not None:
        row["cost"] = {"input": cost[0], "output": cost[1]}
    row.update(extra)
    return row


def _host(host_id: str, name: str, env: str, npm: str, models: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    """Build one models.dev provider entry."""
    return {"id": host_id, "name": name, "env": [env], "npm": npm,
            "models": {m["id"]: m for m in models}, **extra}


def models_dev_sample() -> dict[str, Any]:
    """Three real hosts and a mirror that re-hosts a model and supplies family evidence."""
    return {
        "openai": _host("openai", "OpenAI", "OPENAI_API_KEY", "@ai-sdk/openai", [
            _row("gpt-6-sol", "GPT-6 Sol", "gpt-sol", canonical="openai/gpt-6-sol", cost=(5.0, 20.0), context=1_000_000),
            _row("gpt-6-luna", "GPT-6 Luna", "gpt-luna", canonical="openai/gpt-6-luna", cost=(0.5, 2.0)),
            _row("gpt-5-mini", "GPT-5 mini", "gpt-mini", cost=(0.25, 1.0)),
            _row("gpt-4o", "GPT-4o", "gpt", canonical="openai/gpt-4o", status="deprecated"),
            _row("gpt-free", "GPT Free", "gpt-luna", canonical="openai/gpt-free", cost=None),
            _row("text-embedding-3-small", "Embedding 3 small", "text-embedding", type="embedding"),
        ]),
        "anthropic": _host("anthropic", "Anthropic", "ANTHROPIC_API_KEY", "@ai-sdk/anthropic", [
            _row("claude-sonnet-5-6", "Claude Sonnet 5.6", "claude-sonnet", canonical="anthropic/claude-sonnet-5-6",
                 context=1_000_000, temperature=False),
            _row("claude-haiku-5-5", "Claude Haiku 5.5", "claude-haiku", canonical="anthropic/claude-haiku-5-5", cost=(1.0, 5.0)),
        ]),
        "mistral": _host("mistral", "Mistral", "MISTRAL_API_KEY", "@ai-sdk/mistral", [
            _row("mistral-large-4", "Mistral Large 4", "mistral-large", canonical="mistral/mistral-large-4", cost=(2.0, 6.0)),
            _row("mistral-small-2603", "Mistral Small 2603", "mistral-small", cost=(0.1, 0.3)),
            _row("deepseek-v4-1-flash-1017", "DeepSeek V4.1 Flash 1017", "deepseek",
                 canonical="deepseek/deepseek-v4.1-flash-1017", cost=(0.2, 0.4)),
            _row("zai-glm-5-4", "GLM-5.4", "glm", canonical="zhipuai/glm-5.4", cost=(0.3, 0.9)),
        ]),
        "mirror": _host("mirror", "Mirror", "MIRROR_API_KEY", "@ai-sdk/openai-compatible", [
            _row("claude-sonnet-5-6", "Claude Sonnet 5.6", "claude-sonnet", canonical="anthropic/claude-sonnet-5-6", cost=(2.2, 11.0)),
            _row("gpt-5-mini-turbo", "GPT-5 mini Turbo", "gpt-mini", canonical="openai/gpt-5-mini-turbo"),
            _row("mistral-small-2512", "Mistral Small 2512", "mistral-small", canonical="mistral/mistral-small-2512"),
            _row("mystery-1", "Mystery 1", "mystery"),
        ], api="https://mirror.example/v1"),
    }


def sample_catalogue() -> Catalogue:
    """The sample, reduced and parsed, as an in-memory catalogue."""
    return parse_catalogue_file(reduce_models_dev(models_dev_sample(), fetched_at=FETCHED), layer="memory")
```

- [ ] **Step 2: Write the failing tests** in `tests/test_llm_models_dev.py`.

```python
def test_prices_become_dollars_per_token_and_a_missing_cost_is_none():
    models = reduce_models_dev(models_dev_sample(), fetched_at=FETCHED)["hosts"]["openai"]["models"]
    assert models["gpt-6-sol"]["price_input"] == pytest.approx(5e-06)
    assert models["gpt-6-sol"]["price_output"] == pytest.approx(2e-05)
    assert models["gpt-free"]["price_input"] is None and models["gpt-free"]["price_output"] is None

def test_family_labs_use_every_host_even_when_reducing_a_subset():
    """gpt-mini's only canonical row is on the mirror. Fails if the map is built from the selected hosts."""
    data = reduce_models_dev(models_dev_sample(), fetched_at=FETCHED, hosts=["openai"])
    assert list(data["hosts"]) == ["openai"]
    assert data["family_labs"]["gpt-mini"] == "openai"
    assert data["family_labs"]["mistral-small"] == "mistral"
    assert "mystery" not in data["family_labs"] and "text-embedding" not in data["family_labs"]

def test_a_family_seen_with_two_labs_is_left_out():
    sample = models_dev_sample()
    sample["mirror"]["models"]["gpt-mini-clone"] = {**sample["mirror"]["models"]["gpt-5-mini-turbo"],
                                                    "id": "gpt-mini-clone", "canonical_model_id": "otherlab/gpt-mini-clone"}
    assert "gpt-mini" not in reduce_models_dev(sample, fetched_at=FETCHED)["family_labs"]

def test_lab_comes_from_the_canonical_id_then_the_family_else_unknown():
    cat = sample_catalogue()
    def lab(name): return (cat.resolve(name).lab, cat.resolve(name).lab_source)
    assert lab("mistral/deepseek-v4-1-flash-1017") == ("deepseek", "canonical")
    assert lab("openai/gpt-5-mini") == ("openai", "family")        # no canonical id; family gpt-mini
    assert lab("mirror/mystery-1") == (None, None)

def test_parse_carries_host_and_row_fields():
    cat = sample_catalogue()
    assert cat.hosts["mirror"] == HostInfo(id="mirror", name="Mirror", env=("MIRROR_API_KEY",),
                                           api="https://mirror.example/v1", openai_compatible=True)
    row = cat.resolve("anthropic/claude-sonnet-5-6")
    assert (row.context, row.max_output, row.accepts_temperature, row.release_date) == (1_000_000, 64_000, False, "2026-06-01")
    assert cat.resolve("openai/gpt-4o").is_deprecated and not cat.resolve("openai/text-embedding-3-small").is_chat
    assert cat.fetched_at == FETCHED and cat.layer == "memory"

def test_a_bad_field_becomes_none_instead_of_failing_the_whole_file():
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-6-luna"]["limit"] = "big"
    sample["openai"]["models"]["gpt-6-luna"]["cost"] = {"input": "cheap", "output": None}
    sample["openai"]["models"]["junk"] = "not a row"
    models = reduce_models_dev(sample, fetched_at=FETCHED)["hosts"]["openai"]["models"]
    assert "junk" not in models
    assert (models["gpt-6-luna"]["context"], models["gpt-6-luna"]["price_input"]) == (None, None)
    assert models["gpt-6-sol"]["context"] == 1_000_000

@pytest.mark.parametrize("damage", ["format", "no_mistral", "empty_openai", "hosts_list", "family_labs_list"])
def test_validation_rejects_a_damaged_file(damage): ...   # each raises CatalogueDataError

def test_validation_rejects_a_file_that_lost_most_of_its_rows():
    good = reduce_models_dev(models_dev_sample(), fetched_at=FETCHED)
    small = reduce_models_dev(models_dev_sample(), fetched_at=FETCHED)
    for host in small["hosts"].values():
        host["models"] = dict(list(host["models"].items())[:1])       # 4 rows of 16
    with pytest.raises(CatalogueDataError, match="rows"):
        validate_catalogue_file(small, previous=good)
    validate_catalogue_file(good, previous=good)                      # unchanged size is fine
```

- [ ] **Step 3: Run; confirm they fail** on the missing module.
- [ ] **Step 4: Implement `models_dev.py`.** Read each field through a helper that returns `None` unless the value has the expected type (`bool` is not an `int` here).
- [ ] **Step 5: Run the Verify command and the quality gates.**
- [ ] **Step 6: Commit** as `feat: read models.dev data into the LLM catalogue`.

---

### Task 5: Cache layers and refresh

**Goal:** `emmykit/llm/refresh.py` loads the catalogue from a fresh cache, the last good cache or the bundled snapshot, refreshes the cache safely, and writes snapshots.

**Files:**
- Create: `src/emmykit/llm/refresh.py`
- Create: `tests/test_llm_refresh.py`

**Acceptance Criteria:**
- [ ] A cache younger than `max_age` is used without calling `fetch`.
- [ ] An old or missing cache with `refresh="auto"` triggers one fetch; on success the new data is used and written.
- [ ] A failed fetch, a non-200/304 status, invalid JSON, a file that fails validation, and an unwritable cache folder each leave the previous cache file byte-identical, log exactly one warning, and never raise.
- [ ] After a failed refresh the last good cache is used with `layer == "stale-cache"`; with no cache at all, the snapshot with `layer == "snapshot"`.
- [ ] `refresh="never"` never calls `fetch`. Any other value than `"auto"` or `"never"` raises `ValueError`.
- [ ] A 304 response keeps the rows and updates `fetched_at`, so the cache counts as fresh.
- [ ] A truncated cache file is treated as missing, with one warning.
- [ ] A lock file younger than 120 s makes `refresh_cache` return `False` without fetching; an older one is ignored.
- [ ] Data older than 30 days logs a warning that names its age.

**Verify:** `pixi run -q python -m pytest tests/test_llm_refresh.py -q -p no:cacheprovider` → all pass.

**Interfaces:**

```python
MODELS_DEV_URL: Final = "https://models.dev/api.json"
CACHE_FILENAME: Final = "catalogue.json"
LOCK_FILENAME: Final = "catalogue.lock"
LOCK_STALE_SECONDS: Final = 120.0
FETCH_TIMEOUT_SECONDS: Final = 15.0
STALE_WARNING_AGE: Final = timedelta(days=30)
SNAPSHOT_PATH: Final = Path(__file__).parent / "data" / "catalogue_snapshot.json"
SNAPSHOT_HOSTS: Final = ("openai", "anthropic", "mistral", "google", "xai", "groq")

@dataclass(frozen=True)
class FetchResult:
    status: int
    body: bytes | None = None
    etag: str | None = None

Fetcher: TypeAlias = Callable[[str, str | None, float], FetchResult]   # (url, etag, timeout)

def default_cache_dir() -> Path: ...     # $EMMYKIT_LLM_CACHE_DIR, else <cache>/emmykit/llm, where <cache> is
                                         # $XDG_CACHE_HOME, else ~/Library/Caches on macOS, else ~/.cache
def http_fetch(url: str, etag: str | None, timeout: float) -> FetchResult: ...   # urllib; sends If-None-Match
def refresh_cache(cache_dir: Path, *, now: datetime, fetch: Fetcher = http_fetch) -> bool: ...
def load_catalogue(cache_dir: Path, *, max_age: timedelta, refresh: str, now: datetime,
                   fetch: Fetcher = http_fetch, snapshot_path: Path = SNAPSHOT_PATH) -> Catalogue: ...
def write_snapshot(dest: Path, *, now: datetime, hosts: Collection[str] = SNAPSHOT_HOSTS,
                   fetch: Fetcher = http_fetch) -> None: ...   # raises on any failure
```

The cache holds every host; `write_snapshot` keeps only `hosts`. Both use the format from Task 4. Files are replaced with `emmykit.file_io._replace_atomically(path, payload, append=False)`. The lock is `os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)`, removed in a `finally`.

**Steps:**

- [ ] **Step 1: Write the failing tests.** Shared helpers:

```python
NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)

def _body(sample=None) -> bytes:
    return json.dumps(sample or models_dev_sample()).encode()

def _fetcher(result):
    """A fetcher that records its calls and returns, or raises, `result`."""
    calls = []
    def fetch(url, etag, timeout):
        calls.append((url, etag, timeout))
        if isinstance(result, BaseException):
            raise result
        return result
    fetch.calls = calls
    return fetch

def _seed(cache_dir, *, fetched_at) -> bytes:
    """Write a valid cache file and return its bytes."""
    data = reduce_models_dev(models_dev_sample(), fetched_at=fetched_at, etag='"v1"')
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / CACHE_FILENAME).write_text(json.dumps(data))
    return (cache_dir / CACHE_FILENAME).read_bytes()

@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(reduce_models_dev(models_dev_sample(), fetched_at=FETCHED, hosts=["openai", "anthropic", "mistral"])))
    return path
```

Tests (each passes `snapshot_path=snapshot`):

```python
def test_a_fresh_cache_is_used_without_fetching(tmp_path, snapshot):
    _seed(tmp_path / "c", fetched_at=NOW - timedelta(hours=1))
    fetch = _fetcher(OSError("must not be called"))
    cat = load_catalogue(tmp_path / "c", max_age=timedelta(hours=24), refresh="auto", now=NOW, fetch=fetch, snapshot_path=snapshot)
    assert cat.layer == "cache" and fetch.calls == []

def test_an_old_cache_is_refreshed_with_its_etag(tmp_path, snapshot):
    _seed(tmp_path / "c", fetched_at=NOW - timedelta(days=2))
    fetch = _fetcher(FetchResult(200, _body(), '"v2"'))
    cat = load_catalogue(tmp_path / "c", max_age=timedelta(hours=24), refresh="auto", now=NOW, fetch=fetch, snapshot_path=snapshot)
    assert fetch.calls == [(MODELS_DEV_URL, '"v1"', FETCH_TIMEOUT_SECONDS)]
    assert cat.layer == "cache" and cat.fetched_at == NOW
    assert json.loads((tmp_path / "c" / CACHE_FILENAME).read_text())["etag"] == '"v2"'

@pytest.mark.parametrize("result", [OSError("down"), FetchResult(500), FetchResult(200, b"{not json"),
                                    FetchResult(200, json.dumps({"openai": {}}).encode())],
                         ids=["network", "status", "json", "invalid"])
def test_a_failed_refresh_keeps_the_last_good_copy(tmp_path, snapshot, caplog, result):
    before = _seed(tmp_path / "c", fetched_at=NOW - timedelta(days=2))
    cat = load_catalogue(tmp_path / "c", max_age=timedelta(hours=24), refresh="auto", now=NOW, fetch=_fetcher(result), snapshot_path=snapshot)
    assert cat.layer == "stale-cache"
    assert (tmp_path / "c" / CACHE_FILENAME).read_bytes() == before
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1

def test_with_no_cache_and_no_network_the_snapshot_is_used(tmp_path, snapshot):
    cat = load_catalogue(tmp_path / "c", max_age=timedelta(hours=24), refresh="auto", now=NOW, fetch=_fetcher(OSError("down")), snapshot_path=snapshot)
    assert cat.layer == "snapshot" and set(cat.hosts) == {"openai", "anthropic", "mistral"}

def test_never_means_no_fetch_at_any_age(tmp_path, snapshot): ...            # stale cache -> "stale-cache", fetch.calls == []
def test_an_unknown_refresh_mode_is_a_value_error(tmp_path, snapshot): ...   # refresh="sometimes"
def test_not_modified_keeps_the_rows_and_counts_as_fresh(tmp_path, snapshot): ...   # FetchResult(304) -> layer "cache", fetched_at == NOW
def test_a_truncated_cache_is_treated_as_missing(tmp_path, snapshot, caplog): ...   # write b'{"format": 1, "hos'; refresh="never" -> "snapshot", one warning
def test_an_unwritable_cache_folder_does_not_raise(tmp_path, snapshot, caplog): ... # cache_dir's parent is a file -> "snapshot", one warning
def test_a_recent_lock_skips_the_refresh_and_an_old_one_does_not(tmp_path): ...     # refresh_cache -> False with calls == []; lock mtime 121 s old -> True
def test_data_older_than_thirty_days_is_warned_about(tmp_path, snapshot, caplog): ... # cache 31 days old, refresh="never" -> warning mentions "31 days"
def test_write_snapshot_keeps_only_the_named_hosts_and_all_family_labs(tmp_path):
    write_snapshot(tmp_path / "s.json", now=NOW, hosts=["openai"], fetch=_fetcher(FetchResult(200, _body())))
    data = json.loads((tmp_path / "s.json").read_text())
    assert list(data["hosts"]) == ["openai"] and data["family_labs"]["mistral-small"] == "mistral"
def test_write_snapshot_raises_when_the_download_fails(tmp_path): ...       # OSError propagates; no file written
def test_default_cache_dir_honours_the_override(monkeypatch, tmp_path): ... # EMMYKIT_LLM_CACHE_DIR, then XDG_CACHE_HOME/emmykit/llm
```

`write_snapshot` validates with `required_hosts` set to the hosts requested, so the `hosts=["openai"]` test passes.

- [ ] **Step 2: Run; confirm they fail** on the missing module.
- [ ] **Step 3: Implement `refresh.py`.** `load_catalogue` decides the layer; `refresh_cache` does lock, fetch, reduce, validate against the previous file, replace. Catch `Exception`, not `BaseException`. `http_fetch` sets `User-Agent: emmykit` and returns `FetchResult(304)` for `HTTPError` 304.
- [ ] **Step 4: Run the Verify command and the quality gates.**
- [ ] **Step 5: Commit** as `feat: cache and refresh the LLM catalogue safely`.

---

### Task 6: Cleared policy

**Goal:** `emmykit/llm/policy.py` and the packaged `cleared_policy.toml` decide whether a row is cleared, fail closed, and enforce strict mode.

**Files:**
- Create: `src/emmykit/llm/policy.py`
- Create: `src/emmykit/llm/data/cleared_policy.toml`
- Create: `tests/test_llm_policy.py`

**Acceptance Criteria:**
- [ ] With the packaged policy and the sample catalogue's three real hosts, the cleared rows are exactly: the five `openai` rows whose lab is known (all but the embedding row), both `anthropic` rows, `mistral/mistral-large-4` and `mistral/mistral-small-2603`.
- [ ] A row is not cleared when its host is not allowlisted, its lab is unknown, its lab is denied, or its lab is not allowlisted, with a distinct `reason` for each.
- [ ] An allowlisted lab on a row whose id, display name, family or canonical id matches a denied pattern is a conflict; so is an override of `true` on a row the denied list matches.
- [ ] `apply_policy(strict=True)` drops every uncleared row, logs `"<n> uncleared model(s) left out by the cleared policy"` at INFO, and raises `PolicyConflictError` naming every conflicting row; `strict=False` keeps all rows and logs one warning per conflict.
- [ ] A local row is cleared only when its lab is set and allowlisted, and matches the host token `local`.
- [ ] A user policy file replaces the packaged one entirely. A malformed file, an unknown key, a wrong type, or a lab in both lists raises `PolicyError` naming the file.
- [ ] A denied pattern matches only at the start of a token: `glm` matches `zai-glm-5-4`, not `anglmo`.

**Verify:** `pixi run -q python -m pytest tests/test_llm_policy.py -q -p no:cacheprovider` → all pass.

**Interfaces:**

```python
POLICY_ENV: Final = "EMMYKIT_LLM_POLICY"
DEFAULT_POLICY_PATH: Final = Path(__file__).parent / "data" / "cleared_policy.toml"
class PolicyError(RuntimeError): ...
class PolicyConflictError(PolicyError): ...
class NotClearedError(PolicyError): ...

@dataclass(frozen=True)
class ClearedPolicy:
    cleared_hosts: frozenset[str]
    cleared_labs: frozenset[str]
    denied_labs: frozenset[str]
    denied_name_patterns: tuple[str, ...]
    overrides: Mapping[str, bool]          # canonical name -> cleared
    source: str                            # the file in force

@dataclass(frozen=True)
class Verdict:
    cleared: bool
    reason: str
    conflict: str | None = None

def load_policy(path: Path | None = None, *, environ: Mapping[str, str] = os.environ) -> ClearedPolicy: ...
def judge(entry: CatalogueEntry, policy: ClearedPolicy) -> Verdict: ...
def apply_policy(catalogue: Catalogue, policy: ClearedPolicy, *, strict: bool) -> tuple[Catalogue, dict[str, Verdict]]: ...
def unclassified_labs(catalogue: Catalogue, policy: ClearedPolicy) -> list[str]: ...   # sorted; in neither lab list
def unmatched_overrides(catalogue: Catalogue, policy: ClearedPolicy) -> list[str]: ...  # sorted keys; host has rows, no row has that name
```

Added during review (see the ledger rulings): override keys are validated at load (`host/model_id`, never a bare `local/` prefix); an unmatched override is a conflict in strict mode and a warning otherwise; list items must be non-empty and unpadded; the host token `local` clears only rows with `is_local`; fields and patterns are NFKC-normalized, case-folded and dash-folded before matching; a set-but-empty `EMMYKIT_LLM_POLICY` is an error.

`load_policy` uses `path`, else `$EMMYKIT_LLM_POLICY`, else the packaged file, and logs the source at INFO. `judge` applies these rules in order; `reason` is the quoted text:

1. `denied` = the lab is in `denied_labs`, or a pattern matches. A pattern matches a field when `re.search(rf"(?<![a-z0-9]){re.escape(pattern)}", field.lower())` succeeds on `model_id`, `display_name`, `family` or `canonical`.
2. Override `True` and `denied` → not cleared, `"override conflicts with the denied list"`, with `conflict` set.
3. Any other override → that value, `"override"`.
4. Host not in `cleared_hosts` (a local row's host token is `local`) → `"host not cleared"`.
5. `lab is None` → `"lab unknown"`.
6. Lab in `denied_labs` → `"lab denied"`.
7. Lab not in `cleared_labs` → `"lab not cleared"`.
8. A pattern matches → `"denied name pattern"`, with `conflict` set.
9. Otherwise cleared, `"cleared"`.

**Steps:**

- [ ] **Step 1: Write the packaged policy file** exactly:

```toml
# The cleared policy for emmykit.llm.
#
# A model is cleared when its host is in cleared_hosts, its originating lab is
# known and in cleared_labs, and nothing below in the denied lists matches it.
# Anything not listed is NOT cleared. This file is maintained by hand and is
# never written by code. To use your own, point EMMYKIT_LLM_POLICY at a file
# with these same keys; it replaces this one entirely.

# Who may be called. "local" covers every local endpoint.
cleared_hosts = ["openai", "anthropic", "mistral", "local"]

# Originating labs whose models may be used (models.dev lab ids).
cleared_labs = ["openai", "anthropic", "mistral", "google", "meta", "microsoft", "ibm", "bigcode"]

# A tripwire, not the gate: the allowlists above already exclude these.
# Carried over from the provider list in model_registry.py, with the lab ids
# models.dev uses for the same organisations added beside the original
# spellings (zhipuai, moonshotai; sensenova for SenseTime; kwaipilot for
# Kuaishou).
denied_labs = [
    "alibaba", "alibaba-cloud", "qwen", "deepseek", "baichuan",
    "zhipu", "zhipuai", "minimax", "moonshot", "moonshotai",
    "01-ai", "yi", "stepfun", "sensetime", "sensenova",
    "iflytek", "baidu", "tencent", "kuaishou", "kwaipilot",
]

# Matched at the start of a token in a model's id, name, family or canonical id.
denied_name_patterns = ["deepseek", "qwen", "baichuan", "glm", "minimax", "moonshot", "yi-", "stepfun", "abab"]

# Per-model exceptions, by canonical name: "host/model_id" = true or false.
[overrides]
```

- [ ] **Step 2: Write the failing tests.**

```python
POLICY = load_policy()

def test_packaged_policy_clears_exactly_the_expected_sample_rows():
    """Fails if a row of another lab on an allowed host is cleared (the Mistral-hosted DeepSeek row)."""
    cat = sample_catalogue().restrict(["openai", "anthropic", "mistral"])
    cleared = {name for name, entry in cat.entries.items() if judge(entry, POLICY).cleared}
    assert cleared == {
        "openai/gpt-6-sol", "openai/gpt-6-luna", "openai/gpt-5-mini", "openai/gpt-4o", "openai/gpt-free",
        "anthropic/claude-sonnet-5-6", "anthropic/claude-haiku-5-5",
        "mistral/mistral-large-4", "mistral/mistral-small-2603"}

@pytest.mark.parametrize(("name", "reason"), [
    ("mirror/claude-sonnet-5-6", "host not cleared"),
    ("mistral/deepseek-v4-1-flash-1017", "lab denied"),
    ("mistral/zai-glm-5-4", "lab denied"),
    ("openai/text-embedding-3-small", "lab unknown"),
])
def test_each_refusal_says_why(name, reason):
    verdict = judge(sample_catalogue().resolve(name), POLICY)
    assert (verdict.cleared, verdict.reason, verdict.conflict) == (False, reason, None)

def test_a_lab_on_neither_list_is_not_cleared():
    entry = CatalogueEntry(host="openai", model_id="x-1", display_name="X", lab="xai")
    assert judge(entry, POLICY).reason == "lab not cleared"

def test_an_allowlisted_lab_with_a_denied_name_is_a_conflict():
    """A re-hosted model mislabelled with the host's own lab must trip the wire."""
    entry = CatalogueEntry(host="mistral", model_id="deepseek-v9", display_name="DeepSeek V9", lab="mistral")
    verdict = judge(entry, POLICY)
    assert not verdict.cleared and verdict.reason == "denied name pattern" and "deepseek" in verdict.conflict

@pytest.mark.parametrize(("text", "hit"), [("zai-glm-5-4", True), ("GLM-5.4", True), ("anglmo-1", False), ("yi-large", True), ("ray-yi", False)])
def test_a_pattern_matches_only_at_the_start_of_a_token(text, hit): ...

def test_strict_mode_drops_uncleared_rows(caplog):
    with caplog.at_level(logging.INFO):
        cat, verdicts = apply_policy(sample_catalogue().restrict(["mistral"]), POLICY, strict=True)
    assert set(cat.entries) == {"mistral/mistral-large-4", "mistral/mistral-small-2603"}
    assert not verdicts["mistral/zai-glm-5-4"].cleared
    assert "2 uncleared model(s) left out by the cleared policy" in caplog.text

def test_strict_mode_raises_on_a_conflict_and_names_every_row(): ...   # two conflicting rows -> both names in the message
def test_lenient_mode_keeps_every_row_and_warns_once_per_conflict(caplog): ...
def test_an_override_can_clear_and_unclear(): ...                      # overrides {"mirror/mystery-1": True, "openai/gpt-6-sol": False}
def test_an_override_cannot_clear_a_denied_row(): ...                  # "mistral/zai-glm-5-4" = true -> conflict
def test_a_local_row_needs_a_declared_allowlisted_lab():
    host = "local:llamacpp"
    def cleared(lab): return judge(CatalogueEntry(host=host, model_id="m", display_name="m", is_local=True, lab=lab), POLICY).cleared
    assert (cleared("meta"), cleared(None), cleared("deepseek")) == (True, False, False)

def test_a_user_file_replaces_the_packaged_policy(tmp_path): ...       # cleared_labs = ["xai"] only -> openai rows not cleared; source == str(path)
def test_the_environment_variable_selects_the_file(tmp_path): ...      # load_policy(environ={POLICY_ENV: str(path)})
@pytest.mark.parametrize("text", ["cleared_hosts = [", 'cleared_hosts = ["a"]\nsurprise = 1',
                                  'cleared_hosts = "openai"', 'cleared_labs = ["x"]\ndenied_labs = ["x"]'],
                         ids=["malformed", "unknown-key", "wrong-type", "lab-in-both"])
def test_a_bad_policy_file_is_an_error_naming_the_file(tmp_path, text):
    path = tmp_path / "policy.toml"; path.write_text(text)
    with pytest.raises(PolicyError, match=re.escape(str(path))):
        load_policy(path)
def test_unclassified_labs_lists_labs_on_neither_list(): ...           # the sample -> []; after adding a row with lab "xai" -> ["xai"]
```

- [ ] **Step 3: Run; confirm they fail** on the missing module.
- [ ] **Step 4: Implement `policy.py`.** Missing keys in a user file are empty lists; `[overrides]` is optional.
- [ ] **Step 5: Run the Verify command and the quality gates.**
- [ ] **Step 6: Commit** as `feat: add the fail-closed cleared policy for LLM models`.

---

### Task 7: Owner reviews the cleared policy file

**Goal:** The owner's reply accepting or changing `src/emmykit/llm/data/cleared_policy.toml` is quoted in `PROGRESS.md` under "Cross-cutting decisions" on a line beginning `- **Cleared policy file (owner,`.

> **USER-ORDERED GATE — NON-SKIPPABLE.** This task was requested by the user in the current conversation. It MUST NOT be closed by walking around it, by declaring it "verified inline", or by substituting a cheaper check. Close only after every item in `acceptanceCriteria` has been re-validated independently, with output captured.

**Files:**
- Modify: `PROGRESS.md`
- Modify (only if the owner asks): `src/emmykit/llm/data/cleared_policy.toml`, `tests/test_llm_policy.py`

**Acceptance Criteria:**
- [ ] The owner has been shown the file's four lists in full, told that `sensenova` and `kwaipilot` were added as models.dev's ids for SenseTime and Kuaishou, and has replied in the conversation.
- [ ] `PROGRESS.md` contains a line starting `- **Cleared policy file (owner, <date>):**` quoting the reply verbatim.
- [ ] Any change the owner asked for is in the file, and `tests/test_llm_policy.py` still passes.

**Verify:** `rg -n '^- \*\*Cleared policy file \(owner, ' PROGRESS.md` → exactly one line; `pixi run -q python -m pytest tests/test_llm_policy.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Ask the owner**, pasting the four lists into the message. Do not proceed on silence.
- [ ] **Step 2: Apply any changes, record the reply**, run the Verify commands, and commit as `docs: record the owner's review of the cleared policy file`.

This task blocks only Task 14.

---

### Task 8: Local endpoints

**Goal:** `emmykit/llm/local.py` describes a local OpenAI-compatible server and turns what it serves into catalogue rows.

**Files:**
- Create: `src/emmykit/llm/local.py`
- Create: `tests/test_llm_local.py`

**Acceptance Criteria:**
- [ ] `discover_local` asks `<base_url>/v1/models` (one slash, whatever the base URL ends with) and returns one local row per served id.
- [ ] A row's lab is the endpoint's declaration for that exact id, else `None`.
- [ ] Context comes from `max_model_len` (vLLM), else from llama.cpp's `/props` (`default_generation_settings.n_ctx`) when exactly one model is served, else it is `None`; `meta.n_ctx_train` is a training context and is never used. Parameters come from `meta.n_params`. Anything missing or non-positive is `None`. Prices are `0.0`. (Amended during review; see the ledger rulings.)
- [ ] An unreachable server, a non-mapping answer, a missing `data` list, and items without a string `id` yield no rows for those items and no exception.
- [ ] An endpoint name that is empty or contains `/` or `:` raises `ValueError`.

**Verify:** `pixi run -q python -m pytest tests/test_llm_local.py -q -p no:cacheprovider` → all pass.

**Interfaces:**

```python
@dataclass(frozen=True)
class LocalEndpoint:
    name: str                                      # host id is f"local:{name}"
    base_url: str                                  # without "/v1"
    models: Mapping[str, str] = field(default_factory=dict)   # served id -> lab
    api_key: str | None = None
    # property host_id -> f"local:{name}"

def http_get_json(url: str, timeout: float, headers: Mapping[str, str] | None = None) -> Any | None: ...
    # None on any failure; never uses an environment proxy; the key never reaches a log
def discover_local(endpoint: LocalEndpoint, *,
                   get_json: Callable[[str, float, Mapping[str, str] | None], Any | None] = http_get_json,
                   timeout: float = 2.0) -> tuple[HostInfo, list[CatalogueEntry]]: ...
    # sends "Authorization: Bearer <api_key>" when the endpoint has a key; accepts a base URL with or without /v1
```

The `HostInfo` is `HostInfo(id=endpoint.host_id, name=endpoint.name, is_local=True, openai_compatible=True, api=<base_url>/v1)`.

**Steps:**

- [ ] **Step 1: Write the failing tests.**

```python
VLLM = {"object": "list", "data": [{"id": "meta-llama/Llama-3.1-8B", "max_model_len": 131072}]}
LLAMACPP = {"data": [{"id": "qwen-local", "meta": {"n_ctx_train": 32768, "n_params": 7615616512}},
                     {"id": "granite-local", "meta": {}}, {"no": "id"}, "junk"]}

def _get(answer):
    seen = []
    def get_json(url, timeout):
        seen.append(url)
        return answer
    get_json.seen = seen
    return get_json

def test_served_models_become_local_rows():
    endpoint = LocalEndpoint(name="llamacpp", base_url="http://localhost:8080/", models={"granite-local": "ibm"})
    get = _get(LLAMACPP)
    host, rows = discover_local(endpoint, get_json=get)
    assert get.seen == ["http://localhost:8080/v1/models"]
    assert host == HostInfo(id="local:llamacpp", name="llamacpp", api="http://localhost:8080/v1", openai_compatible=True, is_local=True)
    assert [r.name for r in rows] == ["local:llamacpp/qwen-local", "local:llamacpp/granite-local"]
    qwen, granite = rows
    assert (qwen.context, qwen.parameters, qwen.lab, qwen.price_input, qwen.is_local) == (32768, 7615616512.0, None, 0.0, True)
    assert (granite.context, granite.parameters, granite.lab, granite.lab_source) == (None, None, "ibm", "declared")
    assert qwen.lab_source is None

def test_an_id_containing_a_slash_survives():
    _, rows = discover_local(LocalEndpoint(name="vllm", base_url="http://gpu:8000"), get_json=_get(VLLM))
    assert rows[0].model_id == "meta-llama/Llama-3.1-8B" and rows[0].context == 131072

@pytest.mark.parametrize("answer", [None, [], {"data": "nope"}, {}, "junk"])
def test_a_dead_or_confused_server_yields_no_rows(answer):
    assert discover_local(LocalEndpoint(name="x", base_url="http://x"), get_json=_get(answer))[1] == []

@pytest.mark.parametrize("name", ["", "a/b", "a:b"])
def test_an_endpoint_name_must_be_a_plain_token(name):
    with pytest.raises(ValueError):
        LocalEndpoint(name=name, base_url="http://x")
```

- [ ] **Step 2: Run; confirm they fail** on the missing module.
- [ ] **Step 3: Implement `local.py`.** `http_get_json` is the body of today's `LLMs._http_get_json`.
- [ ] **Step 4: Run the Verify command and the quality gates.**
- [ ] **Step 5: Commit** as `feat: discover the models a local OpenAI-compatible server offers`.

---

### Task 9: Selection handles unknown skill and unknown price

**Goal:** `ModelInfo` can carry an unknown skill, every strategy ranks it sensibly, and a model with an unknown price is left out unless the caller opts in.

**Files:**
- Modify: `src/emmykit/llm/__init__.py` (`ModelInfo`, `LLMConfig`, `_register_builtin_strategies`, `_selection_pool`, `_build_model_info`)
- Create: `tests/test_llm_selection.py`
- Modify: `tests/_baseline_signatures.json`, `tools/_layout.json`, `CHANGELOG.md`, `README.md`

**Acceptance Criteria:**
- [ ] `ModelInfo.code_skill` and `general_skill` default to `None`; `ModelInfo` gains `host: str = ""`, `lab: str | None = None`, `max_output_tokens: int | None = None`, `release_date: str | None = None`. `_DEFAULT_MODEL_SKILL` is deleted.
- [ ] In `code_skill_then_price` and `general_skill_then_price`, every model with a known skill ranks above every model without one; among unknowns, the cheaper wins.
- [ ] In `multi_objective`, each skill is scaled to 0–1 across the pool's known values (all equal → 1.0), a model with an unknown skill takes the median of the pool's known penalties, and a pool with no known values contributes 0 for everyone.
- [ ] A candidate whose `meta["price_unknown"]` is true is filtered out with reason `"unknown_price"`; with `LLMConfig.allow_unknown_price=True` it stays and is costed at the highest known per-token prices in the pool.
- [ ] The existing table-driven behaviour is unchanged when every skill and price is known, apart from the scaling in `multi_objective`.

**Verify:** `pixi run -q python -m pytest tests/test_llm_selection.py tests/test_llm.py tests/test_public_api.py tests/test_readme_generator.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Write the failing tests.** Build candidates directly and call the registered strategies:

```python
def _mi(name, *, cost=1.0, code=None, general=None, **meta) -> ModelInfo:
    return ModelInfo(name=name, provider="P", context_window=100_000, input_cost_per_token=cost / 1e6,
                     output_cost_per_token=cost / 1e6, available=True, is_local=False, cleared=True,
                     code_skill=code, general_skill=general, meta=dict(meta))

def _pick(strategy, cands, **cfg):
    models = LLMs()
    ctx = SelectionContext(tokens_in=1000, tokens_out=1000, min_context_tokens=0, require_cleared=False,
                           extras={"config": LLMConfig(**cfg)})
    return models._strategies[strategy](cands, ctx).name

def test_a_known_skill_outranks_an_unknown_one_whatever_the_price():
    cands = [_mi("cheap-unknown", cost=0.1), _mi("dear-weak", cost=9.0, code=0.1)]
    assert _pick("code_skill_then_price", cands) == "dear-weak"

def test_among_unknown_skills_the_cheaper_wins():
    assert _pick("general_skill_then_price", [_mi("a", cost=2.0), _mi("b", cost=1.0)]) == "b"

def test_multi_objective_scales_skill_within_the_pool():
    """0.50 and 0.55 are the pool's extremes, so they score 0 and 1, not 0.50 and 0.55.

    Fails if the raw skill is used: the price gap would then outweigh a 0.05 skill gap.
    """
    cands = [_mi("weak", cost=1.0, code=0.50), _mi("strong", cost=2.0, code=0.55)]
    assert _pick("multi_objective", cands, weight_price=1.0, weight_code_skill=1.0) == "strong"

def test_multi_objective_gives_an_unknown_skill_the_median_penalty():
    """Known penalties are 0 (top) and 1 (low), so the unknown gets 0.5.

    First pool: totals are low 0.1 + 1.0, unknown 0.1 + 0.5, top 1.0 + 0.0, so the
    unknown wins; scored as the worst it would tie with 'low', listed first.
    Second pool: price is ignored, so 'top' wins; scored as the best the unknown,
    listed first, would.
    """
    both = {"weight_price": 1.0, "weight_code_skill": 1.0}
    first = [_mi("low", cost=1.0, code=0.3), _mi("unknown", cost=1.0), _mi("top", cost=10.0, code=0.9)]
    assert _pick("multi_objective", first, **both) == "unknown"
    second = [_mi("unknown"), _mi("top", code=0.9), _mi("low", code=0.3)]
    assert _pick("multi_objective", second, weight_price=0.0, weight_code_skill=1.0) == "top"

def test_multi_objective_ignores_a_skill_nobody_has():
    assert _pick("multi_objective", [_mi("a", cost=2.0), _mi("b", cost=1.0)], weight_code_skill=5.0) == "b"
```

For the pool filter, use an `LLMs` whose `_build_model_info` is patched to return prepared `ModelInfo` objects:

```python
def test_unknown_price_is_left_out_by_default_and_costed_at_the_pool_maximum_on_request(monkeypatch): ...
#   default: list_candidates() names exclude the price_unknown model; describe_selection()'s
#            filter reasons for it are ["unknown_price"]
#   allow_unknown_price=True: it is a candidate with input_cost_per_token == max of the others'
```

- [ ] **Step 2: Run; confirm they fail** (`TypeError` on `ModelInfo(code_skill=None...)` ordering, then assertions).
- [ ] **Step 3: Change `ModelInfo` and `LLMConfig`** (`allow_unknown_price: bool = False`), delete `_DEFAULT_MODEL_SKILL`, and make `_build_model_info` pass `None` through for a skill the table lacks.
- [ ] **Step 4: Rewrite the two skill strategies and `multi_objective`'s skill terms; add the price rule to `_selection_pool`** before the `max_estimated_cost` cap.
- [ ] **Step 5: Update the surface files** (baseline entries for `ModelInfo` and `LLMConfig`; remove `_DEFAULT_MODEL_SKILL` from `tools/_layout.json`; CHANGELOG under `### Changed`), regenerate the README, run the Verify command.
- [ ] **Step 6: Commit** as `feat!: let model selection handle an unknown skill or price`.

---

### Task 10: `LLMs` takes its candidates from the catalogue

**Goal:** `LLMs` builds its candidates from active hosts' catalogue rows and local endpoints under the cleared policy; the hand-written table, its references, the provider variable list and the Ollama code are deleted.

**Files:**
- Modify: `src/emmykit/llm/__init__.py`
- Modify: `tests/test_llm.py`
- Modify: `src/emmykit/__init__.py`, `tests/_baseline_signatures.json`, `tools/_layout.json`, `tools/generate_readme.py` (`LAYER_ORDER`), `CHANGELOG.md`, `README.md`

**Acceptance Criteria:**
- [ ] `LLMs(catalogue=...)` uses the given catalogue; `LLMs()` loads one with `load_catalogue` from `LLMConfig.cache_dir` (or `default_cache_dir()`), `catalogue_max_age` and `catalogue_refresh`, once per instance.
- [ ] Only hosts whose credentials are present are loaded, further limited by `LLMConfig.hosts`; each configured local endpoint's rows are added. `hosts` given as one string means that one host id, never a substring match (`hosts="openai"` must not admit a host called `ai`).
- [ ] Only chat rows are candidates; a deprecated row is a candidate only when named in `candidate_models` or `model_filter`, with a warning.
- [ ] With `only_cleared_models=True` an uncleared model is absent from `model_info`, `list_candidates()` and `describe_selection()`; with `False` it is present with `cleared` false. In strict mode the verdicts of dropped rows are not kept anywhere a caller can read.
- [ ] Local rows are merged into the catalogue before `apply_policy` runs, and the catalogue is restricted to the active hosts first, so a conflict on a host without credentials cannot stop the machine.
- [ ] The policy is loaded once per `LLMs` instance for a given `policy_path` (it logs the file in force on every load).
- [ ] An override whose host is unknown altogether (not a host id anywhere in the unrestricted catalogue, and not a configured local endpoint's host id) raises `PolicyConflictError` in strict mode and logs a warning otherwise: a mistyped host must not silently disable a refusal. Add `unknown_override_hosts(policy: ClearedPolicy, known_hosts: Collection[str]) -> list[str]` (sorted keys) to `policy.py` for this.
- [ ] `LLMs.model_info` is a read-only mapping in the old shape, keyed by canonical name; assigning into it raises `TypeError`.
- [ ] `ModelInfo` fields come from the row: canonical `name`, the host's display name as `provider`, `host`, `lab`, `context_window` (0 when unknown), prices, `max_output_tokens`, `release_date`; a row with an unknown price carries `meta["price_unknown"] = True`.
- [ ] `describe_selection()["catalogue"]` is `{"layer": ..., "fetched_at": <ISO string or None>}`.
- [ ] `LLMConfig` loses `ollama_base_url`; `vllm_base_url` defaults to `None`, and a value (or `$VLLM_BASE_URL`, read when the config is applied) adds an endpoint named `vllm`; it gains `local_endpoints`, `hosts`, `catalogue_refresh`, `catalogue_max_age`, `cache_dir`, `policy_path`. No new default reads the environment at import time, so the baseline signature is the same on every machine.
- [ ] `ModelInfo.meta["source"]` is `"models.dev"` or the local host id, and `meta["lab_source"]` is the row's `lab_source`.
- [ ] `_DEFAULT_MODEL_CONTEXT` is deleted; an unknown context is 0.
- [ ] `emmykit.LocalEndpoint`, `emmykit.PolicyConflictError` and `emmykit.NotClearedError` are exported.
- [ ] `rg -n "ollama|Ollama|_provider_env|_vllm_aliases" src/emmykit/llm/` prints nothing.
- [ ] The whole suite passes.

**Verify:** `pixi run -q python -m pytest -q -p no:cacheprovider` → no failures; `rg -c "ollama|Ollama|_provider_env" src/emmykit/llm/__init__.py` → no output.

**Interfaces:**

```python
class LLMs:
    def __init__(self, *, catalogue: Catalogue | None = None) -> None: ...
    @property
    def model_info(self) -> Mapping[str, Mapping[str, Any]]: ...
```

New `LLMConfig` fields, in this order after `vllm_base_url`:

```python
vllm_base_url:      str | None = None                   # None = $VLLM_BASE_URL if set, else no vLLM endpoint
local_endpoints:    list[LocalEndpoint] = field(default_factory=list)
hosts:              Sequence[str] | None = None        # host ids; None = every host with credentials
catalogue_refresh:  str | None = None                   # "auto" or "never"; None = $EMMYKIT_LLM_REFRESH, else "auto"
catalogue_max_age:  timedelta = timedelta(hours=24)
cache_dir:          Path | None = None                  # None = refresh.default_cache_dir()
policy_path:        Path | None = None                  # None = $EMMYKIT_LLM_POLICY, else packaged
```

A `model_info` value has the keys `provider`, `host`, `lab`, `context`, `code_skill`, `general_skill`, `TTFT`, `speed`, `local`, `runtime`, `cleared`, `parameters`, `rate_limit`. `runtime` is `"openai-compatible"` for a local row, else `None`. `rate_limit` is today's default constants with `scope: "provider"` for a remote row and all zeros with `scope: "model"` for a local row. Internal state other tasks use: `self._entries: dict[str, CatalogueEntry]`, `self._hosts: dict[str, HostInfo]`, `self._verdicts: dict[str, Verdict]`, `self._endpoints: dict[str, LocalEndpoint]` (by host id), `self._policy: ClearedPolicy`. `LLMs._http_get_json(url, timeout=2.0, headers=None)` stays as a thin call to `local.http_get_json(url, timeout, headers)` and is what `discover_local` is given as `get_json`; the old urllib body, which used environment proxies, is deleted. `llm/__init__.py` imports `catalogue`, `refresh`, `policy` and `local` at module level, so `tests/test_public_api.py::test_every_submodule_imports` covers them.

**Steps:**

- [ ] **Step 1: Rewrite the fixtures and table-dependent tests in `tests/test_llm.py`.** Replace `LLMs()` with a helper that injects the sample, and set no key but OpenAI's (the autouse fixture must also delete `MIRROR_API_KEY`, `VLLM_BASE_URL`, `EMMYKIT_LLM_REFRESH` and `EMMYKIT_LLM_POLICY`). `only_cleared_models` defaults to `IS_NASA_COMPUTER`, so any test that needs an uncleared model present passes `only_cleared_models=False` explicitly:

```python
def _llms() -> LLMs:
    return LLMs(catalogue=sample_catalogue())
```

  - `test_alternative_model_scores_with_its_own_overrides`: add
    `model_scores={"openai/gpt-6-sol": {"code": 0.9}, "openai/gpt-6-luna": {"code": 0.5}, "openai/gpt-5-mini": {"code": 0.2}}` to both configs; the default choice is `openai/gpt-5-mini`, the overridden one `openai/gpt-6-sol`.
  - `test_refresh_after_reconnecting_no_longer_forces_local_models`: configure
    `local_endpoints=[LocalEndpoint(name="llamacpp", base_url="http://localhost:8080", models={"llama-local": "meta"})]` and patch `models._http_get_json` with a function `(url, timeout=2.0, headers=None)` that returns `{"data": [{"id": "llama-local"}]}` for a URL ending `/v1/models` and `None` for anything else (discovery also asks `/props`). (Do not reuse `qwen-local` here: `qwen` is a denied pattern, so a declared lab on that id is a policy conflict.)
  - `test_missing_litellm_makes_a_model_unavailable_not_the_process_exit`: set `availability_probe_allow_costly=True` and probe `"openai/gpt-5-mini"`.
  - `test_paid_availability_probe_makes_one_attempt`: drop the `get_model_info` patch; expect `attempts == ["openai/gpt-5-mini"]`.

- [ ] **Step 2: Add the failing integration tests** to `tests/test_llm.py`.

```python
def test_only_hosts_with_credentials_are_loaded():
    models = _llms(); models.apply_config(LLMConfig(availability_probe=False))
    assert {entry["host"] for entry in models.model_info.values()} == {"openai"}

def test_an_empty_api_key_is_not_a_credential(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(RuntimeError, match="No candidates"):
        _llms().apply_config(LLMConfig(availability_probe=False))

def test_the_cheapest_known_price_wins_by_default():
    models = _llms(); models.apply_config(LLMConfig(**CONFIG))
    assert (models.model, models.provider) == ("openai/gpt-5-mini", "OpenAI")
    assert (models.selected.host, models.selected.lab, models.selected.context_window) == ("openai", "openai", 200_000)
    assert (models.selected.meta["source"], models.selected.meta["lab_source"]) == ("models.dev", "family")

def test_embeddings_deprecated_and_unpriced_models_are_not_candidates():
    models = _llms(); models.apply_config(LLMConfig(**CONFIG))
    names = {m.name for m in models.list_candidates()}
    assert names == {"openai/gpt-6-sol", "openai/gpt-6-luna", "openai/gpt-5-mini"}

def test_a_deprecated_model_is_used_only_when_named(caplog):
    models = _llms(); models.apply_config(LLMConfig(**CONFIG, model_filter="openai/gpt-4o"))
    assert models.model == "openai/gpt-4o" and "deprecated" in caplog.text

def test_strict_mode_never_loads_an_uncleared_model(monkeypatch):
    """Fails if the Mistral-hosted DeepSeek or GLM row is visible anywhere."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms(); models.apply_config(LLMConfig(only_cleared_models=True, hosts=["mistral"], availability_probe=False))
    seen = set(models.model_info) | {m.name for m in models.list_candidates()} | {c["name"] for c in models.describe_selection()["considered"]}
    assert seen == {"mistral/mistral-large-4", "mistral/mistral-small-2603"}

def test_lenient_mode_keeps_uncleared_models_flagged(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms(); models.apply_config(LLMConfig(only_cleared_models=False, hosts=["mistral"], availability_probe=False))
    assert models.model_info["mistral/zai-glm-5-4"]["cleared"] is False
    assert models.model_info["mistral/mistral-large-4"]["cleared"] is True

def test_hosts_setting_narrows_the_active_hosts(monkeypatch): ...      # both keys set, hosts=["anthropic"] -> only anthropic rows
def test_hosts_given_as_one_string_means_that_host(monkeypatch): ...   # MIRROR and MISTRAL keys set, hosts="mistral", only_cleared_models=False -> hosts in model_info == {"mistral"}; and Catalogue.restrict("mistral") keeps only that host
def test_model_info_is_read_only():
    models = _llms(); models.apply_config(LLMConfig(**CONFIG))
    with pytest.raises(TypeError):
        models.model_info["x"] = {}
def test_describe_selection_reports_where_the_catalogue_came_from():
    models = _llms(); models.apply_config(LLMConfig(**CONFIG))
    assert models.describe_selection()["catalogue"] == {"layer": "memory", "fetched_at": "2026-12-24T12:00:00+00:00"}
def test_without_an_injected_catalogue_the_cache_layers_are_used(tmp_path, monkeypatch): ...
#   patch emmykit.llm.load_catalogue to record its kwargs and return sample_catalogue();
#   LLMConfig(cache_dir=tmp_path, catalogue_refresh="never") -> called once with those values across two apply_config calls
def test_an_override_for_an_unknown_host_stops_strict_mode(tmp_path, monkeypatch): ... # policy file with [overrides] "Openai/gpt-6-sol" = false; only_cleared_models=True -> PolicyConflictError naming "Openai/gpt-6-sol"; with False -> a warning naming it
def test_a_local_model_is_cleared_only_when_declared(monkeypatch): ... # only_cleared_models=True, endpoint serving "llama-local" (declared "meta") and "other" (undeclared): model_info has only "local:llamacpp/llama-local"
def test_a_declared_lab_on_a_denied_name_stops_strict_mode(monkeypatch): ... # only_cleared_models=True, endpoint declaring {"qwen-local": "meta"} -> apply_config raises PolicyConflictError naming "local:llamacpp/qwen-local"
```

- [ ] **Step 3: Run; confirm they fail** (`TypeError: LLMs() takes no keyword arguments`).
- [ ] **Step 4: Implement.** In order:
  1. `LLMConfig` fields; `LLMs.__init__(catalogue=...)`.
  2. A private loader, called at the top of `_resolve_config`: get the catalogue (injected, else `load_catalogue`, cached on the instance); keep hosts with `credentials_present(host, os.environ)` and in `cfg.hosts` if given; add each endpoint's `discover_local` rows (including the `vllm_base_url` shorthand); keep chat rows, and deprecated ones only when named; `apply_policy(..., strict=cfg.only_cleared_models)`; build the `model_info` view as a `types.MappingProxyType`.
  3. `_build_model_info`, `_get_model_pricing_and_context` and `_is_provider_available` read the row. Availability is `credentials_present` for a remote row and "was discovered" for a local one; `_probe_provider_available` returns `True` unless `availability_probe_allow_costly`, in which case it sends the one-token probe as today, without the `get_model_info` step.
  4. `provider_filter` accepts a display name or a host id.
  5. Delete the `model_info` literal, the references block, `_provider_env`, `_vllm_aliases`, `_derive_ollama_tag`, `_DEFAULT_MODEL_CONTEXT`, the Ollama branch of `tokenize`, and the Ollama and vLLM branches of `_is_provider_available`. `_extra_litellm_args_for` returns `{}` until Task 11.
  6. Export `LocalEndpoint`, `PolicyConflictError`, `NotClearedError` from `emmykit.llm` and `emmykit`; add `"llm.local"` and `"llm.policy"` to `tools/_layout.json` and `(8, "llm.local")`, `(8, "llm.policy")` to `LAYER_ORDER`.
- [ ] **Step 5: Update the baseline** (`LLMs`, `LLMConfig`, and the three new names), the CHANGELOG (`### Changed`, `### Removed`, `### Added`), regenerate the README, and run the Verify commands.
- [ ] **Step 6: Commit** as `feat!: take LLM candidates from the model catalogue`.

---

### Task 11: Names and sending

**Goal:** Every place that takes a model name accepts a canonical name or an unambiguous bare id, a model is sent to LiteLLM with the right arguments for its host, and strict mode re-checks the policy before each send.

**Files:**
- Modify: `src/emmykit/llm/__init__.py` (`send_prompt`, `_resolve_config`, `_score_override`, `_extra_litellm_args_for` → `_litellm_call_args`, `_probe_provider_available`, `_count_chat_tokens`, `tokenize`)
- Modify: `tests/test_llm.py`
- Modify: `CHANGELOG.md`, `README.md`

**Acceptance Criteria:**
- [ ] `send_prompt(model="gpt-5-mini")` and `send_prompt(model="openai/gpt-5-mini")` send the same request.
- [ ] `candidate_models`, `model_filter` and `model_scores` keys accept either form.
- [ ] A bare id offered by two active hosts raises `ValueError` naming both canonical names, from `send_prompt` and from `apply_config`.
- [ ] A remote row is sent with `model=f"{prefix}/{model_id}"`, where `prefix` is the host id unless `LITELLM_PROVIDER` maps it (`{"google": "gemini"}`).
- [ ] A local row is sent with `model=<served id>`, `custom_llm_provider="openai"`, `api_base` equal to the local host's `HostInfo.api` (already normalized by `discover_local`) and `api_key=<endpoint key or "not-needed">`.
- [ ] `PROGRESS.md` records, under "Deferred items", that the LiteLLM send path honours proxy environment variables, so a local endpoint's key and prompts can pass through a proxy unless `NO_PROXY` covers the host; the fix belongs to the stage 3 transport.
- [ ] A name that matches no row is sent as given with a warning containing `not in the catalogue`; with `only_cleared_models=True` it raises `NotClearedError` and nothing is sent.
- [ ] With `only_cleared_models=True`, a model whose verdict is not cleared at send time raises `NotClearedError` before any request, on the first attempt and on every failover attempt.
- [ ] Token counting passes the LiteLLM model string, not the canonical name.

**Verify:** `pixi run -q python -m pytest -q -p no:cacheprovider` → no failures.

**Interfaces:**

```python
LITELLM_PROVIDER: Final[dict[str, str]] = {"google": "gemini"}   # host id -> LiteLLM provider prefix

class LLMs:
    def _canonical(self, name: str) -> str: ...            # canonical name; the input unchanged if no row matches
    def _litellm_call_args(self, name: str) -> dict[str, Any]: ...
    def _assert_sendable(self, name: str) -> None: ...     # raises NotClearedError in strict mode
```

**Steps:**

- [ ] **Step 1: Write the failing tests** in `tests/test_llm.py`, capturing what would be sent:

```python
@pytest.fixture
def sent(monkeypatch):
    """Patch the send step on an applied LLMs; return (models, list of sent kwargs)."""
    models = _llms(); models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    monkeypatch.setattr(models, "_litellm_ready", True)
    calls = []
    def send(litellm, **kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": "ok"}}]}
    monkeypatch.setattr(models, "_call_with_backoff", send)
    return models, calls

def test_a_bare_id_and_a_canonical_name_send_the_same_request(sent):
    models, calls = sent
    models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)
    assert calls[0] == calls[1] and calls[0]["model"] == "openai/gpt-5-mini"

def test_a_bare_id_on_two_active_hosts_is_refused(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "MIRROR_API_KEY"):
        monkeypatch.setenv(var, "k")
    models = _llms(); models.apply_config(LLMConfig(only_cleared_models=False, availability_probe=False, rate_throttle=False))
    with pytest.raises(ValueError, match="anthropic/claude-sonnet-5-6.*mirror/claude-sonnet-5-6|mirror/claude-sonnet-5-6.*anthropic/claude-sonnet-5-6"):
        models.send_prompt("hi", "sys", model="claude-sonnet-5-6", temperature=0.0)

def test_filters_and_score_overrides_accept_bare_ids():
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, model_filter=["gpt-6-sol", "openai/gpt-6-luna"],
                                  model_scores={"gpt-6-sol": {"code": 0.9}}))
    assert {m.name for m in models.list_candidates()} == {"openai/gpt-6-sol", "openai/gpt-6-luna"}
    assert next(m for m in models.list_candidates() if m.name == "openai/gpt-6-sol").code_skill == 0.9

def test_a_local_model_goes_through_the_openai_compatible_route(monkeypatch): ...
#   endpoint llamacpp at http://localhost:8080 serving "llama-local" (declared "meta"); send "local:llamacpp/llama-local"
#   -> kwargs include model="llama-local", custom_llm_provider="openai",
#      api_base="http://localhost:8080/v1", api_key="not-needed"

def test_a_mapped_host_uses_its_litellm_prefix(): ...   # a "google" host row -> model == "gemini/<id>"

def test_an_off_catalogue_model_is_sent_as_given_with_a_warning(sent, caplog):
    models, calls = sent
    models.send_prompt("hi", "sys", model="bedrock/some-model", temperature=0.0)
    assert calls[0]["model"] == "bedrock/some-model" and "not in the catalogue" in caplog.text

def test_strict_mode_refuses_an_off_catalogue_model(monkeypatch): ...   # only_cleared_models=True -> NotClearedError, nothing sent

def test_strict_mode_rechecks_the_policy_before_sending(monkeypatch):
    """Simulates an upstream bug: a model whose verdict says not cleared is still asked for."""
    models = _llms(); models.apply_config(LLMConfig(**CONFIG, only_cleared_models=True, rate_throttle=False))
    monkeypatch.setattr(models, "_litellm_ready", True)
    models._verdicts["openai/gpt-5-mini"] = Verdict(False, "test")
    monkeypatch.setattr(models, "_call_with_backoff", lambda *a, **k: pytest.fail("must not send"))
    with pytest.raises(NotClearedError, match="openai/gpt-5-mini"):
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)

def test_token_counting_uses_the_litellm_model_string(monkeypatch): ...  # fake litellm.token_counter records model == "openai/gpt-5-mini"
```

- [ ] **Step 2: Run; confirm they fail.**
- [ ] **Step 3: Implement** `_canonical`, `_litellm_call_args` (replacing `_extra_litellm_args_for` at its three call sites, including the model string) and `_assert_sendable` (called immediately before both `_call_with_backoff` calls in `send_prompt`). Canonicalize `candidate_models`, `model_filter` and `model_scores` keys in `_resolve_config`. `NotClearedError` must leave `send_prompt` unchanged; do not let the failover `except Exception` swallow it.
- [ ] **Step 4: Update the CHANGELOG, regenerate the README, run the Verify command.**
- [ ] **Step 5: Commit** as `feat!: use canonical host/model names for LLM models`.

---

### Task 12: Command line

**Goal:** `python -m emmykit.llm` refreshes the cache, shows the candidates, and checks the policy and data.

**Files:**
- Create: `src/emmykit/llm/__main__.py`
- Create: `tests/test_llm_cli.py`
- Modify: `CHANGELOG.md`, `README.md`

**Acceptance Criteria:**
- [ ] `refresh` runs `refresh_cache` and exits 0 on success, 1 on failure, saying which.
- [ ] `refresh --snapshot [PATH]` runs `write_snapshot` to `PATH` (default `SNAPSHOT_PATH`) and exits 1 with the error on failure.
- [ ] `show` prints one aligned row per chat model on the active hosts: canonical name, lab (or `?`), `yes`/`no` for cleared, input and output price per million tokens to two decimals (or `?`), context, maximum output, release date; then a line `catalogue: <layer>, fetched <date or unknown>` and `policy: <source>`. `--all-hosts` ignores credentials. `--strict` / `--no-strict` choose strict mode; the default is `IS_NASA_COMPUTER`, as for `LLMs`.
- [ ] Every command takes `--cache-dir PATH` (default `default_cache_dir()`); `show` and `check` take `--refresh {auto,never}` (default `$EMMYKIT_LLM_REFRESH`, else `auto`) and `--policy PATH` (default: `load_policy()`'s own choice). The first two are ignored when a catalogue is injected.
- [ ] `check` exits 1 and prints the cause when there is a policy conflict, an override that names no model on a host that has rows (`unmatched_overrides`), an override whose host is unknown to the whole catalogue (`unknown_override_hosts`), a lab on an active host that is on neither list, or data older than 30 days; otherwise prints `ok` and exits 0.
- [ ] An unknown command exits 2 (argparse).

**Verify:** `pixi run -q python -m pytest tests/test_llm_cli.py -q -p no:cacheprovider` → all pass; `pixi run -q python -m emmykit.llm --help` exits 0.

**Interfaces:**

```python
def main(argv: Sequence[str] | None = None, *, catalogue: Catalogue | None = None,
         environ: Mapping[str, str] | None = None, fetch: Fetcher = http_fetch,
         now: datetime | None = None) -> int: ...
```

**Steps:**

- [ ] **Step 1: Write the failing tests** using `capsys` and the injected arguments.

```python
ENV = {"OPENAI_API_KEY": "k", "MISTRAL_API_KEY": "k"}
NOW = FETCHED + timedelta(hours=1)

def test_show_lists_each_candidate_with_lab_cleared_flag_and_prices(capsys):
    assert main(["show", "--no-strict"], catalogue=sample_catalogue(), environ=ENV, now=NOW) == 0
    out = capsys.readouterr().out
    assert re.search(r"^openai/gpt-6-sol\s+openai\s+yes\s+5\.00\s+20\.00\s+1000000\s+64000\s+2026-06-01$", out, re.M)
    assert re.search(r"^mistral/zai-glm-5-4\s+zhipuai\s+no\s", out, re.M)
    assert "anthropic/" not in out and "catalogue: memory, fetched 2026-12-24" in out

def test_show_strict_hides_uncleared_models(capsys): ...            # ["show", "--strict"] -> "zai-glm-5-4" not in out
def test_show_all_hosts_ignores_credentials(capsys): ...            # ["show", "--no-strict", "--all-hosts"], environ={} -> "anthropic/claude-sonnet-5-6" in out
def test_check_is_ok_when_every_lab_is_classified(capsys): ...      # environ OPENAI only -> exit 0, out == "ok\n"
def test_check_fails_and_names_an_unclassified_lab(capsys): ...     # add an "xai" lab row on openai -> exit 1, "xai" in out
def test_check_fails_on_data_older_than_thirty_days(capsys): ...    # now = FETCHED + 31 days -> exit 1, "31 days" in out
def test_check_fails_on_an_override_that_names_no_model(tmp_path, capsys): ...   # --policy file with "openai/GPT-6-sol" = false -> exit 1, the key in out
def test_check_fails_on_an_override_for_an_unknown_host(tmp_path, capsys): ...   # "Openai/gpt-6-sol" = false -> exit 1, the key in out
def test_refresh_reports_failure_with_exit_1(tmp_path, capsys): ...   # ["refresh", "--cache-dir", str(tmp_path)], fetch raises OSError -> 1
def test_refresh_snapshot_writes_the_file(tmp_path): ...            # ["refresh", "--snapshot", str(path)], fetch returns the sample
```

- [ ] **Step 2: Run; confirm they fail** on the missing module.
- [ ] **Step 3: Implement `__main__.py`** with `argparse` subcommands; `if __name__ == "__main__": raise SystemExit(main())`. `show` and `check` reuse `credentials_present`, `load_policy`, `apply_policy` and `unclassified_labs`; they do not instantiate `LLMs`.
- [ ] **Step 4: Run the Verify commands and the quality gates; update the CHANGELOG and README.**
- [ ] **Step 5: Commit** as `feat: add a command line for the LLM model catalogue`.

---

### Task 13: Bundle the snapshot

**Goal:** The package ships a current catalogue snapshot with its licence notice, the release procedure refreshes it, and tests guard it.

**Files:**
- Create: `src/emmykit/llm/data/catalogue_snapshot.json` (generated)
- Create: `src/emmykit/llm/data/THIRD_PARTY_NOTICES.md`
- Create: `tests/test_llm_snapshot.py`
- Modify: `RELEASING.md`, `CHANGELOG.md`, `README.md`

**Acceptance Criteria:**
- [ ] The snapshot passes `validate_catalogue_file` and contains at least `openai`, `anthropic` and `mistral`.
- [ ] Under the packaged policy in strict mode, every surviving snapshot row has an allowlisted host and lab and matches no denied pattern. If `apply_policy` raises `PolicyConflictError` on the real data, stop and report the conflicting rows to the owner; do not weaken the policy or the test.
- [ ] `THIRD_PARTY_NOTICES.md` carries models.dev's copyright line and full MIT permission text, copied from its repository's `LICENSE`.
- [ ] A wheel built from the tree contains all three files under `emmykit/llm/data/`.
- [ ] `RELEASING.md` has a step, before the version bump, to regenerate the snapshot and run the suite.
- [ ] The snapshot is under 500 KB (the pre-commit limit).

**Verify:** `pixi run -q python -m pytest tests/test_llm_snapshot.py -q -p no:cacheprovider` → all pass; `uv build --wheel --out-dir "$W" . && pixi run -q python -m zipfile -l "$W"/*.whl | rg "llm/data/"` → three lines.

**Steps:**

- [ ] **Step 1: Write the failing tests.**

```python
def _snapshot() -> dict:
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

def test_the_bundled_snapshot_is_valid_and_has_the_three_hosts():
    data = _snapshot()
    validate_catalogue_file(data)
    assert {"openai", "anthropic", "mistral"} <= set(data["hosts"])

def test_strict_policy_leaves_only_cleared_rows_in_the_snapshot():
    """Every survivor is on an allowlisted host, from an allowlisted lab, with no denied name."""
    policy = load_policy(DEFAULT_POLICY_PATH)
    cat, _ = apply_policy(parse_catalogue_file(_snapshot(), layer="snapshot"), policy, strict=True)
    assert cat.entries, "strict mode left nothing to choose from"
    for entry in cat.entries.values():
        assert entry.host in policy.cleared_hosts and entry.lab in policy.cleared_labs
        assert judge(entry, policy).cleared

def test_the_snapshot_is_loadable_as_the_last_layer(tmp_path):
    cat = load_catalogue(tmp_path / "empty", max_age=timedelta(hours=24), refresh="never", now=datetime.now(timezone.utc))
    assert cat.layer == "snapshot"
```

- [ ] **Step 2: Run; confirm they fail** (`FileNotFoundError`).
- [ ] **Step 3: Generate the snapshot.** `pixi run -q python -m emmykit.llm refresh --snapshot` (a public, key-less download of `https://models.dev/api.json`).
- [ ] **Step 4: Write the notices file.** Fetch the `LICENSE` from `https://github.com/anomalyco/models.dev` and copy its copyright line and permission text verbatim under a heading naming the file it covers.
- [ ] **Step 5: Add the release step to `RELEASING.md`**: "Refresh the bundled model catalogue: `pixi run -q python -m emmykit.llm refresh --snapshot`, run the suite, and commit as `chore: refresh the bundled model catalogue`."
- [ ] **Step 6: Run both Verify commands** (`$W` is a fresh scratch folder outside the repo).
- [ ] **Step 7: Commit** as `feat: bundle a model catalogue snapshot for offline use`.

---

### Task 14: Wrap up the stage

**Goal:** The repository's records match what was built, and the whole stage is verified from a clean state.

**Files:**
- Modify: `CHANGELOG.md`, `PROGRESS.md`, `docs/superpowers/specs/2026-12-23-llm-modernization-design.md` (status line only)

**Acceptance Criteria:**
- [ ] `pixi run -q python -m pytest -q -p no:cacheprovider` passes with no failures and no skips.
- [ ] `pixi run -q python -m pytest --cov -q -p no:cacheprovider` reports each new module (`catalogue`, `models_dev`, `refresh`, `policy`, `local`, `__main__`) at 90% line coverage or better.
- [ ] `pixi run -q ruff check` and `mypy --follow-imports=silent` are clean on the six new source modules.
- [ ] `CHANGELOG.md`'s `[Unreleased]` section lists every breaking change of this plan: canonical model names; `LLMs.model_info` read-only; `ollama_base_url` removed; `vllm_base_url` default; skills may be `None`; unknown-price models left out; `multi_objective` scaling.
- [ ] `PROGRESS.md` names the next action (write the stage 2 plan once Task 2 has closed), lists what this plan deferred, and no longer lists `model_registry.py` as unable to refresh without saying it is superseded.
- [ ] The owner has been asked whether to delete the untracked `model_registry/` directory; nothing in it has been touched.
- [ ] `git status --short` shows only the pre-existing untracked and modified entries.

**Verify:** `pixi run -q python -m pytest --cov -q -p no:cacheprovider | tail -30` → no failures, the six modules at ≥ 90%.

**Steps:**

- [ ] **Step 1: Run the full verification** and fix what it shows, with a test first for any behaviour change.
- [ ] **Step 2: Bring the CHANGELOG, `PROGRESS.md` and the design's status line up to date.**
- [ ] **Step 3: Ask the owner about `model_registry/`** and record the answer in `PROGRESS.md`.
- [ ] **Step 4: Commit** as `docs: close out the catalogue and policy stage of the LLM work`.

---

## Rulings made while carrying out this plan

Decisions taken on the owner's behalf while the plan was carried out, in the order they were made, copied from the execution ledger before it was deleted. Each gives what was decided, why, and what it costs if it is wrong. The owner can overturn any of them. "T6", "I1", "M5" and the like are task numbers of this plan and finding numbers of its reviews.

1. work on a branch in place instead of a worktree — a worktree needs a second ~3 GB pixi env and lacks the untracked AGENTS.md — costs a shared working tree if wrong.
2. T6 expected cleared set lists the nine rows explicitly, without the embedding row — judge's rule 5 (lab unknown) is the spec — costs nothing if wrong.
3. T6 pins the INFO message "<n> uncleared model(s) left out by the cleared policy" and asserts it — a test must be able to fail — costs a message rename if wrong.
4. T10/T11 local tests use id "llama-local"; "qwen-local" with a declared lab becomes its own strict-mode conflict test — the tripwire is spec 5.4 — costs nothing if wrong.
5. tasks run one at a time even when their files are disjoint — implementers share one working tree and git index — costs wall-clock time if wrong.
6. a subagent's commit trailer names the model that wrote it (Sonnet 5.6), not this session's — truthful attribution — costs a trailer rewrite if the owner wants one name.
7. models.dev benchmark entries sourced from artificialanalysis.ai or openrouter.ai are excluded from scoring — those terms forbid redistribution (research doc) — costs coverage if wrong.
8. one writer plus read-only reviewers may overlap; a Task 1 fix round waits until the Task 3 implementer has committed — costs nothing if wrong.
9. a metric's identity is name + version + variant + dataset — different task sets are different measurements, same reasoning as design 5.3's version rule — costs coverage on SWE-Bench Pro if wrong.
10. controller bookkeeping commits wait until no implementer is running — a commit made mid-task would sweep up whatever the implementer has staged — costs a short delay if wrong.
11. Important 1 extends to `type` and `status` — a present-but-unreadable value must not read as absent where absence is a positive claim (chat, not deprecated) — same defect class, design 5.2/5.4 — costs a slightly larger fix if wrong.
12. Important 2 is fixed in Task 4, not deferred — design 5.2 requires type validation and the plan's AC omitted it; thresholds: family_labs non-empty, and per required host at least half the rows usable for context, price, and text output — costs a rejected refresh on an unusual but valid upstream file if wrong (last good copy is kept).
13. discovery sends `Authorization: Bearer <api_key>` when the endpoint has a key; fetch interface becomes get_json(url, timeout, headers) — a keyed local server would otherwise silently yield no models — costs a signature change T10 must follow (LLMs._http_get_json(url, timeout=2.0, headers=None)).
14. a base_url with a trailing /v1 is accepted and normalized — cheap and avoids /v1/v1 — costs nothing if wrong.
15. local endpoints are always contacted directly, never via an environment proxy — the key must only reach the configured host — costs discovery for a local endpoint reachable only through a proxy if wrong.
16. n_ctx_train is not a context; use vLLM max_model_len, else llama.cpp /props default_generation_settings.n_ctx when exactly one model is served, else None — "unknown is never a default" (plan constraint, design 5.2) — costs an unknown context (no clamp) on servers whose /props differs if wrong; /props shape is unverified against a live server (owner's smoke script, stage 3).
17. with no usable cache and a missing or unusable snapshot, load_catalogue raises CatalogueDataError naming the snapshot path — nothing is left to fall back to; the snapshot ships with the package after T13 — costs an exception on a broken install if wrong.
18. lock held only when abs(now - mtime) < 120 s; cache fresh only when -5 min <= age < max_age — a corrected clock must not freeze the catalogue — costs one extra refresh after a small skew if wrong.
19. reviewer's Minor 2 is raised to Important — http_fetch gets a 60 s total limit and a 64 MiB size cap, both raising OSError — an unbounded block of a caller is the design's anti-goal ("a network failure ... breaks a call") — costs a failed refresh on a very slow link if wrong (last good copy is kept).
20. an override key that matches no catalogue row is reported by `check` (T12, exit 1), not raised at apply time — hosts without credentials are legitimately absent at run time — costs a silent typo until `check` is run if wrong.
21. unmatched overrides (host has rows, no row has that name) raise PolicyConflictError in strict mode and warn otherwise; load_policy rejects malformed keys and a `local/` prefix — the owner's notes ask to refuse to continue when the list needs attention, in strict mode only — costs a stopped strict-mode machine after an overridden model is retired upstream if wrong.
22. Important 2 is not fixed in code — the policy file is hand-maintained and under the owner's review (Task 7); the candidate patterns go into that gate's question — costs a weaker tripwire until the owner decides.
23. reviewer's Minors 1-4 are raised into the round — padded/empty list items, a remote host literally named "local", Unicode look-alikes, and a set-but-empty EMMYKIT_LLM_POLICY are each a way a hand-typed file or odd row fails open — costs a larger fix round if wrong.
24. an override whose host is unknown to the whole catalogue and to the configured local endpoints is a strict-mode conflict (warning otherwise), checked in T10 where the unrestricted catalogue is available, and reported by `check` in T12 — a mistyped host must not silently disable a refusal — costs a stopped strict-mode machine if a host is dropped upstream while an override still names it.
25. the plan's wording that describe_selection shows the filter reason was wrong about the existing code; reasons are exposed by the reasons map, as today — costs nothing if wrong.
26. the imputed price is the highest known price among NON-LOCAL candidates; when no non-local candidate has a known price, unknown-price candidates stay excluded even with allow_unknown_price=True — "a model is chosen as cheapest because its price was unknown" is an anti-goal, and a zero cost also defeats max_estimated_cost — costs an empty pool in an all-unknown setup if wrong.
27. an override that names a real row which is merely deprecated or non-chat is matched, not a conflict — otherwise an upstream deprecation would stop strict machines — costs nothing if wrong (the row is not a candidate either way).
28. the policy cache is keyed by the resolved file path + mtime_ns + size (new policy.policy_file helper); a failed load leaves _policy None — the file in force and its content decide what is cleared, so both must invalidate — costs one stat per apply_config if wrong. Replaces context ruling 3.
29. unknown_override_hosts skips `local:` hosts — local endpoints are per-program, a shared policy file cannot be validated against them — costs an unnoticed typo in a local override's endpoint name if wrong (unmatched_overrides still catches a wrong model id once the endpoint has rows).
30. reviewer's Minors 3-4 join the round — an explicit `vllm` endpoint wins over the env shorthand; allow_local_models=False contacts no local server — same loader, cheap — costs nothing if wrong.
31. describe_selection()["prefs"]["model_filter"] may repeat a refused name the caller typed — it reveals nothing the caller did not supply — costs nothing if wrong.
32. every PolicyError subclass and AmbiguousModelError leaves send_prompt unchanged, including from the failover's re-applied config — a broken policy must surface as a policy error — costs nothing if wrong.
33. local rows are sent as model="openai/<served id>" with custom_llm_provider="openai", and a guard asks litellm.get_llm_provider what would be requested and refuses when it differs from the served id (strict: also when it cannot be determined) — the model requested must be the model checked, on any LiteLLM version — costs an unusable local model on a LiteLLM that renames ids if wrong. get_llm_provider joins the allowed LiteLLM functions for this guard.
34. reviewer's Minor 1 is raised to Important — under an applied strict config the paid probe may only go to rows loaded and cleared under the applied config, also during alternative_model — a probe is a request — costs a skipped probe if wrong.
35. check computes override problems against the whole catalogue, prints a `checked:` line, and exits 1 with `nothing checked:` when the view is empty; show hints at --all-hosts — a check that examined nothing must not say ok — costs a failing check on a keyless machine if wrong (use --all-hosts).
36. show --strict treats an unknown override host as LLMs does (error, exit 1) — show should preview what LLMs would do — costs nothing if wrong.
37. token counting for a local row uses only the module's rough heuristic, never LiteLLM's counters or tiktoken — both may download from the network, and a 23 s stall was measured on an offline send — the offline-to-local fallback is the module's purpose — costs a rougher count for local models if wrong (server-side tokenize is a stage 3 item).
38. the owner did not answer "are the four lists right" in words; the lists were shown in full and no change was asked, so they are taken as accepted — a second round-trip for a yes buys nothing — if wrong, the owner edits one TOML file; the interpretation is labelled as mine in PROGRESS.md and reported to the owner
39. "yi " cannot be a file pattern (the loader rejects padded items), so the Yi variants are covered by folding "_", whitespace and U+2212 to "-" in _normalize — one rule instead of per-spelling entries, and it closes the deferred U+2212 minor — if wrong, denied matching is slightly broader than the owner pictured (fail-closed)
40. I1 — in strict mode a remote host with a base-URL variable set (^<HOST>_.*(BASE_URL|API_BASE)$, also under its LiteLLM provider name) is left out with a warning and refused again at send; outside strict mode a warning only — the row judged must be the server asked, and dropping the host keeps strict machines working where raising would stop them — costs a strict machine its OpenAI models while OPENAI_BASE_URL is set for another tool if wrong (the owner may prefer an error)
41. I2 — only six hosts (openai, anthropic, mistral, google, xai, groq) can become active by default; any other host needs LLMConfig.hosts — one stray variable such as AWS_REGION must not add 174 candidates LiteLLM cannot route — costs a user of another host one config line if wrong
42. I3 — a failed refresh leaves a marker and is not retried for one hour; no refresh when offline or only_local_models — the offline fallback is the module's purpose — costs up to an hour of stale data after a blip if wrong
43. I4 — temperature is left out when the row says the model does not accept one, with one warning per model — a rejected request would silently ban the best models once skills choose them — costs an ignored temperature on a model models.dev mislabels if wrong
44. fix wave also takes I5, I6, the two ledger items, M1 (context guard), M2 (snapshot completeness for required hosts only), M5 (half-rule ends after 30 days), M7 (one-sided zero price is unknown), M9 (message), and a snapshot-through-LLMs test; M3, M4, M10, M11 go into the stage 2 plan; M6 and M8 are deferred (stage 3) — costs nothing if wrong
45. parked T5 item (trickled headers) — no watchdog thread, as the reviewer advises; the I3 back-off bounds the stall to one per hour — costs one long wait per hour against a broken server if wrong
46. the LiteLLM proxy switch gap is not fixed in a second wave; it is Task 0 of the stage 2 plan, on the same open, unreleased branch — the process allows one fix wave, and the branch ships only after stage 2 — costs: until Task 0 is done, a strict machine with USE_LITELLM_PROXY set on purpose sends cleared rows to that proxy without a warning
47. re-review Minors 1 (catalogue never refreshed after a first offline load) and 3 (repeated redirect warning) join Task 0; Minor 2 (strict + only_local_models + an override on a host outside the snapshot raises) is left as it is — it fails closed and its message gives the remedy — costs a confusing stop in a rare setup if wrong
48. the failover warning keeps the provider's error text — the same text was already in the final RuntimeError — costs a prompt in the log at WARNING if a provider quotes it in an error

Rulings recorded inside other ledger entries:

- Task 5: parked — a server trickling status/header/chunk-size lines (or a redirect body) can hold a caller past the 60 s total limit — Ruling: a limit of urllib without a watchdog thread, real but needs a hostile or broken server and cannot corrupt the cache; deferred to the final review to decide whether a watchdog is worth it
