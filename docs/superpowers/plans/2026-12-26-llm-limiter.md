# LLM Modernization, Stage 4 (Limiter) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers-extended-cc:subagent-driven-development (recommended) or superpowers-extended-cc:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `LLMs` keeps to the rate limits that a provider states instead of assumed ones, counts what each request really used, and knows how fast each model has answered on this computer.

**Architecture:** The throttle moves out of `llm/__init__.py` into two small modules: `rate_limits.py` (what a limit is, and how to read one from response headers; no I/O) and `rate_log.py` (the shared SQLite file: reservations, learned limits, recent calls). `LLMs.complete()` reserves before a request and settles after it. Selection reads speeds from the log when a config is applied.

**Tech Stack:** Python 3.12 standard library (`sqlite3`); pytest; pixi. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-23-llm-modernization-design.md`, section 5.6, with 5.5 (`show` prints speed), 5.10 (rate-limit overrides) and 5.13 (testing). What real providers answer: `PROGRESS.md`, "What the providers answered in the live check".

**Scope:** design stage 4. Stage 5 (optional extras) is separate. Released as 0.10.0, by the owner and not as part of this plan.

## Changes from the approved design

**Approved by the owner on 2026-12-26,** by choosing how to carry out the plan. Each has a reason that was not known when the design was written.

1. **A learned limit belongs to one model and counts only that model's requests.** The assumed limits cover a whole provider. OpenAI and Mistral state limits per model, so counting a provider's requests together would hold up a model that has plenty of room. The assumed limits then count only those requests that went to models with nothing learned yet. Anthropic shares a limit between the models of a class and does not say so in the headers; two of them used at once can therefore be refused, which stage 3 already handles.
2. **What a request reserves for its reply is the longest of the model's recent replies, not `max_tokens`.** Anthropic's documentation says that only generated tokens count and that a high `max_tokens` has no downside. Mistral's headers state actual use. OpenAI is less clear: its headers did not show `max_tokens` being charged, but its documentation warns that a high output limit can cause refusals; such a refusal is handled like any other. With `max_tokens` reserved, a reasoning model on a small account would get one request a minute however short its replies are. For a model without recent replies it stays `max_tokens`.
3. **The delay that a refusal names is not stored for other programs.** Since stage 3 each program lets the model rest for that long itself. Sharing it would save one refused request per program, and a delay of hours would hold up programs that start later.
4. **Speed is output tokens divided by the time from sending to the complete reply**, so it includes the time to the first token, which is not measured. Replies under 50 tokens are left out, because they measure the delay and not the speed.
5. **`rate_throttle=False` leaves the file alone altogether:** nothing is learned, and no speed is known.

## Global Constraints

- **Environment.** Run everything through pixi: `pixi run -q python -m pytest ...`. Never run bare `pixi install`, `pixi add` or `pixi update`, and never pixi through `env -i` (see `AGENTS.md`, `PROGRESS.md`).
- **No network and no real keys** in tests. No test may read or write the real `~/.univ_defs_llms_rate_tracking.db`.
- **An existing rate log keeps working**, and programs with emmykit 0.9.0 and with this version can use one file at the same time. Tables and columns are only added.
- **Fail open.** No problem with the rate log (missing folder, no permission, locked, not a database) may raise, or keep a request from being sent. Work after a reply waits at most 1 s for a lock.
- **The rate log holds** provider names, model names, times and counts, and nothing of a prompt, a reply or a key.
- **No account figures in the repository.** The limits in the owner's recordings (`llm_live_*.json`, untracked) are not written into any file, commit message or report. Tests use the made-up figures of this plan.
- **Selection stays predictable.** A config that does not ask for speed chooses the same model whatever the rate log holds.
- **`send_prompt()` and `complete()` keep their signatures** and the errors they raise.
- **Red/green TDD** (`CLAUDE.md`), following the `test-design` skill: each test's docstring says what would make it fail. Time is a fake clock (`time.time` and `time.sleep` patched, as in `tests/test_llm.py`); the database is a real file in `tmp_path`.
- **Quality gates** for every new or changed file under `src/emmykit/llm/` except `__init__.py`, and every new test file: `ruff check`, `ruff format`, and `python -m mypy --follow-imports=silent`. `llm/__init__.py` keeps its layout style and must never be formatted.
- **Type hints and Google-style docstrings** on every new function, method and class.
- **Public surface changes** update, in the same commit: `tests/_baseline_signatures.json`, `__all__` and the imports in `src/emmykit/__init__.py`, `tools/_layout.json` (and `LAYER_ORDER` in `tools/generate_readme.py` for a new public module), the generated `README.md`, and `CHANGELOG.md` under `## [Unreleased]`, marked **Breaking** where it is. The stage 1 plan's Global Constraints hold the snippet that regenerates a baseline entry.
- **Commits.** Conventional Commits, imperative mood. Author and committer address `57272627+killett@users.noreply.github.com`. Run `pixi run -q pre-commit run --all-files` first. End each message with a `Co-Authored-By:` line naming the model that wrote it.
- **Keep `PROGRESS.md` current**: refresh its "Next action" line in each task's commit.

**User decisions (already made):**

- Goal: "a robust and flexible system that minimizes technical debt and minimizes the need for manual updating".
- Endpoints: OpenAI, Anthropic and Mistral directly; "I want to use local llama.cpp or vLLM eventually"; "I was hoping to use more soon".
- Live calls: "I'll run a small script." The owner makes them, on their own machine.
- Commit identity: "we should always use the no-reply address!"
- This plan and its five changes from the design: approved on 2026-12-26, to be carried out with a subagent for each task, each independently reviewed.
- Approved with the design: limits come from the config, then from what was learned, then from today's defaults; local endpoints are unlimited; reservations are corrected with actual use; `speed` is a median of recent calls.

## Review Focus

Inputs the design implies but does not spell out, most likely first. Each has a test in the task named.

1. **A rate log written by 0.9.0, with a 0.9.0 program still using it.** Expected: both keep counting each other's requests; nothing is lost. Task 0.
2. **`max_tokens` above the account's output limit per minute, and short replies.** Expected: the second and third call go out at once. Task 3.
3. **A limit header that is `0`, `-1`, empty or not a number, or a request limit per day.** Expected: it is taken as not stated. It never becomes "unlimited" or a wait without end. Task 1.
4. **The rate log is locked by another program, read-only, or not a database.** Expected: the prompt is answered. Tasks 2 and 3.
5. **Speed is asked for, and only one model has ever been measured.** Expected: "fastest" chooses that one, a floor that it misses leaves every candidate in place, and the documentation says how to measure another. Task 4.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/emmykit/llm/rate_limits.py` | `RateLimits`, `AppliedLimits`, `read_limits`, `fill`. No I/O. |
| `src/emmykit/llm/rate_log.py` | `RateLog`: the SQLite file. Knows no provider, no config, no transport. |
| `src/emmykit/llm/__init__.py` | Which limits hold for a model; waiting; settling after each request; speed in selection. Loses about 170 lines. |
| `src/emmykit/llm/__main__.py` | `show` prints speed. |
| `src/emmykit/llm/transport.py`, `litellm_transport.py`, `local_transport.py` | An account phrase that comes from the prompt does not count. |
| `scripts/llm_live_check.py` | Says what was learned, and measures one speed per provider. |
| `tests/test_llm_rate_limits.py`, `tests/test_llm_rate_log.py` | One per new module. |

## Which limits hold

| Source | From | Whose requests count |
|---|---|---|
| `config` | `LLMConfig.rate_limits[<model>]`, else `[<host>]` | the model's own; for a host's entry, all of that host's |
| `learned` | the headers of the model's last responses | the model's own |
| `assumed` | 50 requests, 30,000 tokens in, 8,000 out | those of the host's models for which nothing is learned, and those that 0.9.0 logged |
| `none` | a local server, or a model that is not in the catalogue | nothing is limited or logged |

An entry in the config also holds for a local server. A field of `RateLimits` that is 0 is not limited; the entry replaces learned and assumed limits as a whole.

> **Changed while carrying out the plan** (see the rulings at the end): the assumed limits always count the asking model's own requests, also once something is learned for it, and a host's entry also holds for a model outside the catalogue whose name starts with that host's id.

## What becomes of a reservation

| What happened | Requests | Tokens in | Tokens out |
|---|---|---|---|
| A reply | stays | actual, if stated | actual, if stated |
| No connection, LiteLLM missing, or refused by emmykit itself | removed | removed | removed |
| Timed out after it was sent | stays | stays | stays: the reply may still be written and counted |
| Any other failure | stays | stays: providers count refused prompts | 0 |

---

### Task 0: The throttle in a module of its own

**Goal:** `rate_log.py` holds the throttle's database code, with the behaviour of today, and no test can reach the real file.

**Files:**
- Create: `src/emmykit/llm/rate_limits.py`, `src/emmykit/llm/rate_log.py`, `tests/test_llm_rate_log.py`
- Modify: `src/emmykit/llm/__init__.py` (the throttle block near line 2137, `_rate_limit`, `rate_db_path`), `tests/conftest.py`, `tests/test_llm.py`, `tests/_baseline_signatures.json`, `README.md` (generated)

**Interfaces:**

```python
# rate_limits.py
@dataclass(frozen=True)
class RateLimits:            # the most per minute; 0 = not limited
    rpm: int = 0
    tpm_in: int = 0
    tpm_out: int = 0
    tpm_sum: int = 0         # tokens in and out together

@dataclass(frozen=True)
class AppliedLimits:
    limits: RateLimits
    source: Literal["config", "learned", "assumed", "none"]
    scope: Literal["provider", "model"]

# rate_log.py
def default_rate_db_path() -> Path: ...   # ~/.univ_defs_llms_rate_tracking.db, resolved

@dataclass(frozen=True)
class Grant:
    wait: float = 0.0        # more than 0: no room yet, and nothing is reserved
    row: int | None = None   # the reservation; None if nothing was logged

class RateLog:
    def __init__(self, path: Path, *, headroom: float = 1.0) -> None: ...
    def reserve(self, provider: str, model: str, applied: AppliedLimits,
                tokens_in: int, tokens_out: int) -> Grant: ...
```

`LLMs._throttle_if_needed` keeps its arguments and its waiting loop, and returns `(waited, row)` instead of `waited`. `_reserve_or_wait`, `_init_rate_db`, `_effective_scope_bucket` and `_get_rate_limits_for` go; `_limits_for(name: str) -> AppliedLimits` replaces the last one.

**Acceptance Criteria:**
- [ ] `RateLimits` refuses a negative number, a bool and anything that is not an `int` with a `ValueError` that names the field.
- [ ] Every row is written with `model='*'` and the model's canonical name in a new, nullable column `name`. The column is added to an existing table under the write lock. Scope `model` counts by `name`, scope `provider` by `model='*'`, so rows without a name still count for the provider.
- [ ] After this version has used a file, the statements of 0.9.0 still work on it: its five-column `INSERT`, and its `SELECT COUNT(*) ... WHERE provider=? AND model='*' AND ts>=?`, which counts the new rows.
- [ ] Rows older than a day are deleted when a request is reserved. Today they are never deleted.
- [ ] All existing throttle behaviour holds: headroom (an unusable value counts as 1), the sliding window, a request too large for any window, the announced wait, `NotReadyError`, the one warning for a file that cannot be used, and failing open.
- [ ] `LLMConfig.rate_db_path` gets its default from `default_rate_db_path()` when a config is made, and an autouse fixture in `tests/conftest.py` points it at a temp folder.

**Verify:** `pixi run -q python -m pytest tests/test_llm_rate_log.py tests/test_llm.py tests/test_llm_complete.py tests/test_llm_outages.py tests/test_public_api.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: The fixture** `rate_log_path` in `conftest.py`, and a test that `LLMConfig().rate_db_path` is under the temp folder. Make the default a `field(default_factory=...)` whose function looks `default_rate_db_path` up in its module at call time, so that the fixture can replace it.
- [ ] **Step 2: Failing tests** in `test_llm_rate_log.py`. `LIMITS = AppliedLimits(RateLimits(tpm_in=1000), "assumed", "provider")`, headroom 0.9, clock at 1,000,000:
  - `test_a_second_request_waits_for_the_first_to_leave_the_window`: 500 in at 0 s gives `Grant(0.0, row)`; 500 more at 15 s gives `wait == 45.0` and no second row.
  - `test_requests_of_another_model_count_for_a_provider_and_not_for_a_model`: 500 for `openai/a`; then 500 for `openai/b` waits with scope `provider`, and does not with scope `model`.
  - `test_a_log_of_an_earlier_version_is_counted_and_stays_usable`: the test creates the table and one row of 500 with the SQL of 0.9.0, copied into the test; 500 more must wait 60 s; then the old `INSERT` and `SELECT` run as described above.
  - `test_programs_that_start_together_all_get_a_row`: 8 threads, each with its own `RateLog`, reserve on one file of the earlier format; 8 rows with 8 names. (Failing open would hide a lost migration race.)
  - `test_old_rows_are_deleted`: rows aged 25 h and 23 h; after a reservation only the second is left, beside the new one.
  - `test_a_limit_that_is_no_count_is_refused`, parametrized with `-1`, `True`, `1.5`, `"50"`.
- [ ] **Step 3: Move the code,** then make the four stand-ins for `_throttle_if_needed` in `tests/test_llm.py` return `(0.0, None)`. Its throttle tests otherwise change only in how they set limits (patch `_limits_for`).
- [ ] **Step 4: Run the Verify command and the gates. Commit** as `refactor: move the rate throttle into its own module`.

---

### Task 1: Limits from response headers

**Goal:** `read_limits` turns the headers of an OpenAI, Anthropic or Mistral response into `RateLimits`.

**Files:**
- Modify: `src/emmykit/llm/rate_limits.py`
- Create: `tests/test_llm_rate_limits.py`

**Interfaces:**

```python
def read_limits(host_id: str, headers: Mapping[str, str]) -> RateLimits | None: ...
def fill(learned: RateLimits, assumed: RateLimits) -> RateLimits: ...
```

Header names are lower case already (`Reply.headers`, `TransportError.headers`). `None` means that nothing was stated, or that the host has no parser; there is one parser per host id, in a dictionary, so that another host is one function and one line.

| Host | `rpm` | Tokens |
|---|---|---|
| `openai` | `x-ratelimit-limit-requests` | `tpm_sum`: the smaller of `x-ratelimit-limit-tokens` and `x-ratelimit-limit-project-tokens` |
| `anthropic` | `anthropic-ratelimit-requests-limit` | `tpm_in`: `anthropic-ratelimit-input-tokens-limit`; `tpm_out`: `anthropic-ratelimit-output-tokens-limit` |
| `mistral` | `x-ratelimit-limit-req-minute` | `tpm_sum`: `x-ratelimit-limit-tokens-minute` |

**OpenAI's request limit can be per day** on small accounts, and the header does not say which it is. The allowance refills steadily, so the window is `reset × limit ÷ (limit − remaining)` seconds, with `x-ratelimit-reset-requests` a duration such as `100ms`, `1.5s` or `7m12s`. A window over 120 s is not a minute, and `rpm` is then not stated. If the window cannot be worked out, the limit is taken as per minute.

**Acceptance Criteria:**
- [ ] The table above holds. A value that is not a whole number above 0 counts as not stated.
- [ ] `fill` returns the learned limits, with `rpm` from the assumed ones if none was learned, and `tpm_in` and `tpm_out` from the assumed ones only if no token limit at all was learned.

**Verify:** `pixi run -q python -m pytest tests/test_llm_rate_limits.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Failing tests.**

```python
OPENAI = {
    "x-ratelimit-limit-requests": "600",
    "x-ratelimit-remaining-requests": "599",
    "x-ratelimit-reset-requests": "100ms",
    "x-ratelimit-limit-tokens": "70000",
}
ANTHROPIC = {
    "anthropic-ratelimit-requests-limit": "70",
    "anthropic-ratelimit-tokens-limit": "44000",
    "anthropic-ratelimit-input-tokens-limit": "35000",
    "anthropic-ratelimit-output-tokens-limit": "9000",
}
MISTRAL = {"x-ratelimit-limit-req-minute": "90", "x-ratelimit-limit-tokens-minute": "65000"}

# test_each_provider_states_its_limits, parametrized
("openai", OPENAI, RateLimits(rpm=600, tpm_sum=70_000))
("anthropic", ANTHROPIC, RateLimits(rpm=70, tpm_in=35_000, tpm_out=9_000))
("mistral", MISTRAL, RateLimits(rpm=90, tpm_sum=65_000))
("groq", OPENAI, None)
("openai", {}, None)
```

  - `test_a_smaller_project_limit_holds`: with `x-ratelimit-limit-project-tokens: 20000` → `tpm_sum == 20_000`.
  - `test_a_request_limit_per_day_is_not_taken_for_one_per_minute`: limit 200, remaining 199, reset `7m12s` (432 s × 200 = 86,400 s) → `rpm == 0`, `tpm_sum == 70_000`.
  - `test_a_window_that_cannot_be_worked_out_is_a_minute`, parametrized: no reset; reset `soon`; remaining equal to the limit → `rpm == 600`.
  - `test_a_value_that_is_no_limit_is_not_stated`, parametrized with `0`, `-1`, `""`, `unlimited`, `1.5` for `x-ratelimit-limit-tokens` → `RateLimits(rpm=600)`.
  - `test_what_was_not_learned_is_assumed`: with assumed `RateLimits(50, 30_000, 8_000)`: learned `RateLimits(rpm=600)` → `RateLimits(600, 30_000, 8_000)`; learned `RateLimits(tpm_sum=70_000)` → `RateLimits(rpm=50, tpm_sum=70_000)`.
- [ ] **Step 2: Implement. Run the Verify command and the gates. Commit** as `feat: read rate limits from response headers`.

---

### Task 2: What the log remembers

**Goal:** `RateLog` corrects and releases reservations, keeps learned limits and recent calls, and answers with speeds.

**Files:**
- Modify: `src/emmykit/llm/rate_log.py`, `tests/test_llm_rate_log.py`

**Interfaces** (methods of `RateLog`):

```python
def finish(self, model: str, row: int | None, *, tokens_in: int | None = None, tokens_out: int | None = None,
           seconds: float | None = None, learned: RateLimits | None = None) -> None: ...
def release(self, row: int | None) -> None: ...
def learned(self) -> dict[str, RateLimits]: ...   # by canonical model name
def speeds(self) -> dict[str, float]: ...         # output tokens per second, by canonical model name
```

Two tables are added: `limits(model TEXT PRIMARY KEY, rpm, tpm_in, tpm_out, tpm_sum INTEGER NOT NULL, ts REAL NOT NULL)` and `calls(model TEXT, ts REAL, seconds REAL, tokens_in INTEGER, tokens_out INTEGER)` with an index on `(model, ts)`.

**Acceptance Criteria:**
- [ ] `finish` is one transaction. It writes the counts that are given into the reservation; it stores the call if `seconds` and `tokens_out` are both given; it updates only those learned fields that are above 0, so a response that states one limit does not remove another. With `row=None` it still does the last two.
- [ ] Constants in `rate_log.py`: `RECENT_CALLS = 20` per model, `RECENT_DAYS = 30`, `MIN_SPEED_TOKENS = 50`. Older calls are deleted when a new one is stored, and are never used.
- [ ] `speeds()` is the median of `tokens_out / seconds` over a model's recent calls with at least 50 output tokens and a time above 0. A model without any is not in it.
- [ ] `reserve` logs for the reply the smaller of `tokens_out` and the model's longest recent reply; `tokens_out` if there is none or it was empty.
- [ ] With source `assumed`, `reserve` leaves out the rows of models that have learned limits. With source `config` and scope `provider` it counts them.
- [ ] `learned()` and `speeds()` do not create a missing file, and return `{}` for one that cannot be read. `finish` and `release` wait at most 1 s for a lock, and log a failure at debug level.

**Verify:** `pixi run -q python -m pytest tests/test_llm_rate_log.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Failing tests** (headroom 1; `tpm_out=1000`, scope `model`):
  - `test_a_short_reply_gives_its_room_back`: reserve 800 out; 300 more would wait 60 s; after `finish(tokens_out=100)` it is granted.
  - `test_a_released_request_is_forgotten`: with `rpm=1`, reserve, release, reserve → granted.
  - `test_a_reply_is_expected_to_be_as_long_as_recent_ones`: calls of 40, 90 and 60 tokens; a reservation of 6,000 logs 90; one of 70 logs 70; for another model 6,000.
  - `test_the_speed_is_the_median_of_recent_calls`: 100 tokens in 2 s, 100 in 4 s, 300 in 3 s, and 49 in 0.1 s → 50.0.
  - `test_only_recent_calls_count`: a call 31 days old, or 20 newer ones, take the first call out of the answer.
  - `test_what_one_program_learns_another_uses`: two `RateLog` objects on one file; `finish(learned=RateLimits(rpm=600))`, then `finish(learned=RateLimits(tpm_sum=70_000))` → `RateLimits(rpm=600, tpm_sum=70_000)` from the other.
  - `test_a_busy_model_with_its_own_limits_does_not_hold_up_a_new_one`: 60 requests to `openai/a`, which has learned limits; the first to `openai/b` under the assumed 50 per minute is granted with source `assumed`, and waits with source `config`, scope `provider`.
  - `test_reading_does_not_create_a_file`; `test_a_file_that_is_no_database_changes_nothing` (every method, on a text file); `test_a_locked_log_does_not_hold_up_a_reply`: another connection holds `BEGIN IMMEDIATE`; `finish` returns in under 3 s of real time and raises nothing.
- [ ] **Step 2: Implement. Run the Verify command and the gates. Commit** as `feat: keep learned limits, actual use and speeds in the rate log`.

---

### Task 3: `complete()` learns and settles

**Goal:** Each request through `LLMs` keeps to the limits of the table "Which limits hold", and is settled as "What becomes of a reservation" says.

**Files:**
- Modify: `src/emmykit/llm/__init__.py`, `src/emmykit/__init__.py`, `tests/test_llm_complete.py`, `tests/test_llm.py`, `tests/_llm_fakes.py`, `tests/_baseline_signatures.json`, `tools/_layout.json`, `tools/generate_readme.py`, `README.md` (generated), `CHANGELOG.md`

**Interfaces:**
- `LLMConfig.rate_limits: Mapping[str, RateLimits]`, empty by default, by canonical model name or by host id: `{"openai": RateLimits(rpm=500, tpm_sum=200_000)}`. `RateLimits` becomes public (`emmykit.RateLimits`, module `llm.rate_limits`).
- `model_info[...]["rate_limit"]` and each entry of `describe_selection()["considered"]` hold `{"scope", "rpm", "tpm_in", "tpm_out", "tpm_sum", "source"}`. The first is as of the last `apply_config()`; the second is looked up when it is called.
- Consumes `read_limits`, `fill`, `RateLog.finish`, `RateLog.release`, `RateLog.learned`.

**Acceptance Criteria:**
- [ ] The limits come from the config, else from what was learned (through `fill`), else from the assumed ones. A local server has none unless the config names it.
- [ ] A key of `rate_limits` that is neither a known host, a declared local server nor a model of the catalogue gets one warning that names it. A value that is not a `RateLimits` is a `TypeError` from `apply_config()`, and the config before it stays in force.
- [ ] The time given to `finish` is measured around `transport.send()` alone.
- [ ] Limits are learned from replies and from failures that carry headers.
- [ ] The warning that announces a wait says whether the limits are `set in LLMConfig.rate_limits`, `learned` or `assumed`. So does the text of `NotReadyError`.
- [ ] With `rate_throttle=False` the file is neither read nor written.
- [ ] A rate log that cannot be used changes nothing about the answer.

**Verify:** `pixi run -q python -m pytest tests/test_llm_complete.py tests/test_llm.py tests/test_llm_outages.py tests/test_public_api.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Failing tests** in `test_llm_complete.py`, with the fake transport, the fake clock and the headers `OPENAI` of Task 1:
  - `test_short_replies_do_not_hold_up_the_next_request`: `max_tokens=7_500`, above the assumed 8,000 less a tenth; three calls whose replies report 20 tokens; no sleep.
  - `test_a_reply_teaches_the_limits_of_its_model`: after one call, `describe_selection()` shows `{"scope": "model", "rpm": 600, "tpm_in": 0, "tpm_out": 0, "tpm_sum": 70_000, "source": "learned"}` for that model, and `"source": "assumed"` with scope `provider` for its neighbour. A second `LLMs` on the same file shows the same after `apply_config()`.
  - `test_a_refusal_teaches_limits_too`: a `RateLimitedError` with those headers, answered by the next candidate.
  - `test_the_config_beats_what_was_learned`: a model's entry before its host's, and both before `learned`.
  - `test_what_becomes_of_a_reservation`, parametrized with the table: a reply with and without usage; `TransientError(connection=True)`; `TransientError(timed_out=True)`; `RateLimitedError`; `RequestRejectedError`; `ImportError`; and `NotClearedError` raised by the second check, after a wait. It asserts the rows of the file.
  - `test_a_retry_after_a_server_error_has_room`: `max_tokens=7_000`; a `TransientError` without flags, then a reply from the same model; the only sleep is the retry's own backoff.
  - `test_a_broken_rate_log_does_not_stop_a_call`, parametrized: a text file, and a folder in its place.
  - `test_the_log_is_left_alone_if_throttling_is_off`: no file afterwards.
  - `test_an_unknown_name_in_rate_limits_is_reported_once`.
- [ ] **Step 2: Implement.** A pure function in `llm/__init__.py` chooses the limits, for loading and for `_limits_for` alike:

```python
def _limits_in_force(name: str, row: CatalogueEntry | None, overrides: Mapping[str, RateLimits],
                     learned: RateLimits | None) -> AppliedLimits: ...
```

- [ ] **Step 3: Public surface, the module docstring's text on `rate_throttle` and `rate_limits`, and `CHANGELOG.md`.** Run the Verify command and the gates.
- [ ] **Step 4: Commit** as `feat: keep to the rate limits that providers state`.

---

### Task 4: Observed speed

**Goal:** `ModelInfo.speed` is the model's observed speed on this computer, and `speed_source` says so.

**Files:**
- Modify: `src/emmykit/llm/__init__.py`, `src/emmykit/llm/__main__.py`, `tests/test_llm.py`, `tests/test_llm_cli.py`, `tests/_baseline_signatures.json`, `README.md` (generated), `CHANGELOG.md`

**Acceptance Criteria:**
- [ ] `apply_config()` and `refresh_selection()` read `RateLog.speeds()` once. `model_info[...]["speed"]`, `ModelInfo.speed` and `describe_selection()` hold the value, and `speed_source` beside it is `observed`, or `none` with a speed of `None`, as for the skills. A local server's models are measured like any other.
- [ ] `ModelInfo.speed_source: str = "none"` is the last field, so that positional use keeps working. The comment on `speed` no longer says "after first token".
- [ ] A model that is loaded later, by `_find_late_servers()`, gets its speed and limits too.
- [ ] `python -m emmykit.llm show` has a column `tokens/s` with one decimal, or `?`, and a last line `speeds: observed on this computer (<path>)`, or `speeds: none observed`. It reads the default file and never creates it.
- [ ] The module docstring says that only models that were used have a speed, that "fastest" therefore prefers one of those, and that naming a model in a call or two measures it.

**Verify:** `pixi run -q python -m pytest tests/test_llm.py tests/test_llm_cli.py tests/test_public_api.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Failing tests:**
  - `test_the_fastest_model_is_the_one_observed_to_be`: speeds 50 and 80 stored through `RateLog.finish`; strategy `fastest` chooses the second, though the first is cheaper; with one measured model it chooses that one.
  - `test_speeds_do_not_matter_unless_asked_for`: for `cheapest` and for a config that weighs skill only, the choice and the order of candidates are the same with and without speeds in the file.
  - `test_a_floor_that_no_measured_model_reaches_leaves_every_candidate`, and `test_a_floor_keeps_only_models_known_to_reach_it`.
  - `test_a_call_is_measured`: the fake transport moves the clock by 4 s for a reply of 200 tokens; after `refresh_selection()` the speed is 50.0, although a wait of 10 s came before the request.
  - `test_show_prints_speeds` and `test_show_without_a_rate_log`, which also asserts that no file was created.
- [ ] **Step 2: Implement. Run the Verify command and the gates. Commit** as `feat: learn how fast each model answers`.

---

### Task 5: A prompt about credit is not an unpaid account

**Goal:** A refusal that repeats the prompt is not taken for a problem with the account because the prompt says "credit balance".

**Files:**
- Modify: `src/emmykit/llm/transport.py`, `src/emmykit/llm/litellm_transport.py` (`_is_account`), `src/emmykit/llm/local_transport.py` (near line 400), `tests/test_llm_litellm_transport.py`, `tests/test_llm_local_transport.py`, `CHANGELOG.md`

**Background.** `AccountError` lets the whole host rest for 10 minutes. Some refusals quote the prompt. `repeats_prompt()` in `transport.py` already finds out whether a text repeats a prompt, to keep it out of messages.

**Acceptance Criteria:**
- [ ] An entry of `ACCOUNT_WORDS` is ignored if the refusal repeats the prompt and the prompt holds that entry. Both transports use one function in `transport.py`, which asks `repeats_prompt()`.
- [ ] A refusal that does not repeat the prompt is classed as before, even if the prompt holds the same words: "Your credit balance is too low" stays an `AccountError`.

**Verify:** `pixi run -q python -m pytest tests/test_llm_transport.py tests/test_llm_litellm_transport.py tests/test_llm_local_transport.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Failing tests,** in both transports' files, with the prompt `Explain what a negative credit balance on a card statement means.`: a 400 saying `Invalid input: 'Explain what a negative credit balance on a card statement means.'` → `RequestRejectedError`; a 400 saying `Your credit balance is too low to access the API.` → `AccountError`.
- [ ] **Step 2: Implement. Run the Verify command and the gates. Commit** as `fix: do not take a quoted prompt for an unpaid account`.

---

### Task 6: Live check and records

**Goal:** The live check shows what was learned from each provider, and every record says what the code does.

**Files:**
- Modify: `scripts/llm_live_check.py`, `tests/test_llm_live_check.py`, `CHANGELOG.md`, `PROGRESS.md`, `README.md` (generated), the module docstring of `src/emmykit/llm/__init__.py`, the design (its status line, and a note at 5.6 that points to this plan's changes)

**Acceptance Criteria:**
- [ ] Each `library` case without a wrong key records and prints `limits_learned`, the names of the limits that were learned (such as `["rpm", "tpm_sum"]`) and not their values, and `counted_as_used`, whether the last row of the rate log holds the token counts of the reply.
- [ ] One new case per provider, kind `speed`, asks its cheapest model through `LLMs` for `Write the numbers from one to sixty as words.` with `max_tokens=600`, and records `tokens_out` and `speed` in tokens per second, or `null`. The cost that is shown before the run includes it.
- [ ] `CHANGELOG.md` lists the changes for a reader who does not know this plan. `PROGRESS.md` drops the items of "For stage 4" and lists what this plan leaves: Anthropic's shared classes, and that a speed includes the time to the first token.
- [ ] The full suite passes, also with LiteLLM 1.101.0 and the current release (`RELEASING.md` has the commands). `rate_limits.py` and `rate_log.py` have at least 95% line coverage. The gates are clean.
- [ ] No committed file holds a figure from the owner's recordings.

**Verify:** `pixi run -q python -m pytest --cov -q -p no:cacheprovider | tail -30` → no failures; coverage as stated.

**Steps:**

- [ ] **Step 1: Failing tests for the script. Step 2: Implement. Step 3: Bring the records up to date.**
- [ ] **Step 4: Commit** as `feat: show learned limits and speed in the live check` and `docs: close out the limiter stage of the LLM work`.

---

### Task 7: The owner's live run

**Goal:** The owner has run `scripts/llm_live_check.py` with the finished code and at least one provider key; for each provider with a key, its `library` case names at least one learned limit and says `counted_as_used: true`, its `speed` case has a number above 0, and the outcome is recorded in `PROGRESS.md` on a line starting `- **Live check of stage 4 (owner,`.

> **USER-ORDERED GATE — NON-SKIPPABLE.** This task was requested by the user in the current conversation. It MUST NOT be closed by walking around it, by declaring it "verified inline", or by substituting a cheaper check. Close only after every item in `acceptanceCriteria` has been re-validated independently, with output captured.

**Files:**
- Modify: `PROGRESS.md`

**Acceptance Criteria:**
- [ ] The owner was given the commands, in short lines, and ran them on their own machine.
- [ ] The results file was read: every `library` and `speed` case of a provider with a key is as the goal says, and no key, id, prompt or reply is in it.
- [ ] `PROGRESS.md` has the line, with the date, the providers and the LiteLLM version, and no account figures.

**Verify:** `rg -n '^- \*\*Live check of stage 4 \(owner, ' PROGRESS.md` → exactly one line.

**Steps:**

- [ ] **Step 1: Give the owner the commands,** several short lines, writing to `llm_live_stage4.json` (ignored by git; check with `git check-ignore`).
- [ ] **Step 2: Read the file, record the outcome, commit** as `docs: record the live check of the limiter stage`.

---

## Rulings made while carrying out this plan

The controller decided these on 2026-12-26 and 2026-12-27, without asking. Each says what it costs if it was wrong.

1. `speed_source` is `none` for an unknown speed, as the sources of the skills are. If wrong: a rename.
2. A limit above 0 stays at least 1 after the headroom, because 0 means "not limited". If wrong: nothing.
3. A failing switch to SQLite's WAL mode does not stop the log from being used in its default mode. Before, programs that started together on a new file lost requests. If wrong: nothing.
4. **Under assumed limits a request's own model always counts,** also once something is learned for it. The plan's sentence left the asking model out as well, so at the moment of learning, all waiting requests went out at once: up to 120 in one window instead of 45. If wrong: one longer wait.
5. The waiting loop works out the limits anew on every pass, so that a learned limit takes over while a request waits. If wrong: a small read for each pass.
6. A host's entry in `rate_limits` also holds for a model that is not in the catalogue, if its name starts with that host's id. A cap on a host must not have a silent exception. If wrong: a few lines.
7. Calls of models outside the catalogue may be stored. Nothing shows them. If wrong: nothing.
8. `speed_floor=0` means no floor everywhere, as one part of the code already read it. Otherwise a config that asks for nothing would depend on the log. If wrong: nothing.
9. Every transport error can say that nothing was sent, and the reservation is then removed, as the plan's table says. Without that, a refusal by emmykit itself kept the prompt's tokens for a minute. If wrong: a few lines.
10. The live check's `speed` case asks for at most 2,000 tokens instead of 600 and waits up to 120 s, because a cheap model can reason first. It worked if its own reply had at least 50 tokens and a speed was measured, with or without text. If wrong: a cent or two for each run.
11. The lowest LiteLLM to test with is 1.112.0, which the `llm` extra asks for since 0.9.0; Task 6 names an older one. If wrong: nothing.
12. Task 5 was done before Task 4, since it shares no code with the others. If wrong: nothing.
13. **`speed_floor` decides which model is chosen, not who may stand in.** The final review found that one fast reply made every other model drop out of the failover, too. Now the models that reach the floor are asked first, and the others after them. If wrong: a slow answer instead of an error.
14. A program under lower limits can wait without end beside one that sends faster on the same log, for example 0.9.0 beside this version on a large account. That stays, because both versions are to count each other's requests; the documentation says so and names the way out (upgrade both, or give one its own `rate_db_path`). If wrong: a change to how rows are written.
15. Left as they are, because each is safe or rare: the headroom turns a limit of 3 requests a minute into 2, deleting old rows reads the whole table, and a log that stays locked costs 6 to 7 s for each call instead of 5. If wrong: a few lines each.
