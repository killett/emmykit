# LLM Modernization, Stage 3 (Transport and Client) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers-extended-cc:subagent-driven-development (recommended) or superpowers-extended-cc:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `LLMs` answers each kind of failure in the way that fits it, waits as long as a provider asks, reaches a local model without a proxy or LiteLLM in between, and a new `complete()` says which model answered, what it cost and what was tried.

**Architecture:** Sending moves out of the 2,000-line `LLMs` class into four small modules: the types and errors every transport shares, a LiteLLM transport for remote hosts, a standard-library transport for local servers, and a failover engine that knows nothing about either. `LLMs` stays the facade: it ranks the candidates, applies the cleared policy, fits the request to the model and throttles it.

**Tech Stack:** Python 3.12 standard library; LiteLLM as a lazy import in one module only; pytest; pixi. No new dependency; `tenacity` is no longer needed.

**Spec:** `docs/superpowers/specs/2026-12-23-llm-modernization-design.md`, sections 5.7 to 5.10, with 5.4 (strict mode) and 5.13 (testing). What real providers answer: `PROGRESS.md`, "What the providers answered in the live check".

**Scope:** design stage 3. The limiter (learned rate limits, observed speed) is stage 4; the existing throttle stays as it is, and is now asked before every request instead of only the first. Released as 0.9.0, by the owner and not as part of this plan.

## Changes from the approved design

**Approved by the owner on 2026-12-26** ("approved, and start building it that way"). Each has a reason that was not known when the design was written.

1. **Local servers are called with the standard library, not through LiteLLM.** The design put this in stage 5. Measured on LiteLLM 1.73.6, 1.101.0 and 1.114.2: with `HTTP_PROXY` set, a request to a server on this machine goes to the proxy, with the prompt and the key. LiteLLM also renames some served ids. A direct request has neither problem, and the offline fallback then works without LiteLLM installed.
2. **In strict mode, requests to OpenAI, Anthropic and Mistral carry the provider's address.** Today a host is left out when a variable such as `OPENAI_BASE_URL` redirects it. All three LiteLLM versions let an explicit address win over that variable, over `litellm.api_base` and over the proxy switch, so the host can stay in use safely. It takes a list of three addresses in the code. Outside strict mode the variable still counts, because someone who sets it means it.
3. **A rejected request does not drop the model for the session**, as the design says, but for a minute. A refusal is often about the one prompt.
4. **A request that timed out is not retried on the same model.** The next model is tried. Otherwise a hanging provider costs three timeouts.
5. **Two items are dropped until a host needs them:** filling missing limits and prices from LiteLLM's cost map (on the owner's three hosts nothing is missing), and asking LiteLLM whether a host's keys are complete (only cloud platforms need several, and those are a non-goal).
6. **A better token count for local models waits** until the owner runs such a server, since it cannot be checked before.

## Global Constraints

- **Environment.** Run everything through pixi: `pixi run -q python -m pytest ...`. Never run bare `pixi install`, `pixi add` or `pixi update`, and never pixi through `env -i` (see `AGENTS.md`, `PROGRESS.md`).
- **No network and no real keys.** Tests may talk to a server they start on `127.0.0.1` and to nothing else. No test imports `litellm` at module level.
- **LiteLLM is imported in `litellm_transport.py` only**, inside functions. It may use `completion`, `token_counter`, the exceptions' public attributes (`status_code`, `response`, `litellm_response_headers`, `code`, `type`), and `_response_headers` / `_hidden_params["additional_headers"]` on a reply, read defensively in one place. Not `Router`, not `completion_with_retries`, not `get_llm_provider`.
- **The code must work with LiteLLM 1.73.6** (this environment), 1.101.0 (the lowest the `llm` extra allows) and the current release.
- **Strict-mode invariant.** With `only_cleared_models=True`, nothing is sent to a model that is not loaded and cleared, or to an address that is not its cleared host's. The check runs immediately before every request, retries included.
- **Secrets.** No key, and no prompt or reply text, appears in a log line, an exception message or an `Attempt`. A provider's error text may be included, cut to 300 characters.
- **`send_prompt()` keeps its signature** and still raises `ValueError`, `ImportError`, `NotClearedError`, `PolicyError` and `RuntimeError` where it does today.
- **Red/green TDD** (`CLAUDE.md`), following the `test-design` skill: each test's docstring says what would make it fail.
- **Quality gates** for every new or changed file under `src/emmykit/llm/` except `__init__.py`, and every new test file: `ruff check`, `ruff format`, and `python -m mypy --follow-imports=silent`. `llm/__init__.py` keeps its layout style and must never be formatted.
- **Type hints and Google-style docstrings** on every new function, method and class.
- **Public surface changes** update, in the same commit: `tests/_baseline_signatures.json`, `__all__` and the imports in `src/emmykit/__init__.py`, `tools/_layout.json` (and `LAYER_ORDER` in `tools/generate_readme.py` for a new public module), the generated `README.md`, and `CHANGELOG.md` under `## [Unreleased]`, marked **Breaking** where it is. The stage 1 plan's Global Constraints hold the snippet that regenerates a baseline entry.
- **Commits.** Conventional Commits, imperative mood; breaking ones use `!`. Author and committer address `57272627+killett@users.noreply.github.com`. Run `pixi run -q pre-commit run --all-files` first. End each message with a `Co-Authored-By:` line naming the model that wrote it.
- **Keep `PROGRESS.md` current**: refresh its "Next action" line in each task's commit.

**User decisions (already made):**

- Approach: "the revised C works for me" (LiteLLM stays the default transport, behind a seam).
- Endpoints: OpenAI, Anthropic and Mistral directly; "I want to use local llama.cpp or vLLM eventually"; "I was hoping to use more soon".
- Live calls: "I'll run a small script." The owner makes them, on their own machine.
- Commit identity: "we should always use the no-reply address!"
- This plan and its changes from the design: "approved, and start building it that way" (2026-12-26). "That way" is a subagent for each task, each independently reviewed, and a review of the whole at the end.
- Approved with the design: typed errors; LiteLLM's own retries off; `complete()` returns text, model, host, usage, cost and attempts; `send_prompt()` returns its text; cooldowns end by time.

## Review Focus

Inputs the design implies but does not spell out, most likely first. Each has a test in the task named.

1. **One provider's key is wrong or out of credit.** Expected: the call is answered by another provider, and the next call does not ask the broken one again. Tasks 4 and 5.
2. **Every candidate fails.** Expected: one error that lists each model and why, with no prompt and no key in it. Tasks 4 and 5.
3. **A rate limit with no `Retry-After`, or with one that is a date, negative, not a number, or an hour long.** Expected: a sane wait or none, never a crash or an hour of silence. Tasks 1 and 4.
4. **A local server that hangs, answers with HTML, or answers without any choices.** Expected: the next candidate is tried. Task 3.
5. **A model that uses its whole output limit for reasoning and returns empty text.** Expected: an empty reply with `finish_reason == "length"`, not a failure and not a second paid request. Tasks 2 and 5.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/emmykit/llm/transport.py` | `Request`, `Reply`, the error types, the `Transport` protocol, reading a reply's text and a retry delay. |
| `src/emmykit/llm/litellm_transport.py` | Remote hosts through LiteLLM: arguments, addresses, redirects, errors. The only module that imports LiteLLM. |
| `src/emmykit/llm/local_transport.py` | Local servers through `urllib`, never through a proxy. |
| `src/emmykit/llm/failover.py` | `Attempt`, `Cooldowns`, `FailoverError`, `run_failover`. Knows no transport and no policy. |
| `src/emmykit/llm/__init__.py` | `LLMs.complete()`; ranking, fitting, throttling, strict-mode check. Loses about 300 lines. |
| `src/emmykit/llm/catalogue.py`, `models_dev.py` | A row's input limit. |
| `scripts/llm_live_check.py` | Tries `complete()`. |
| `tests/_llm_server.py` | A stand-in provider on `127.0.0.1`, shared by the transport tests. |
| `tests/test_llm_transport.py`, `test_llm_litellm_transport.py`, `test_llm_local_transport.py`, `test_llm_failover.py`, `test_llm_complete.py` | One per new module, and one for `LLMs.complete()`. |

## What each failure means

The table Tasks 2, 3 and 4 implement. "Kind" is `Attempt.outcome` and the `kind` of the error class.

> **Changed after the whole-branch review on 2026-12-26.** The table below is what Tasks 2 to 4 were built to. The review showed that some rules were too harsh, and these hold now:
>
> - After any failure except "prompt too long", the other models of that host are asked only after those of other hosts.
> - 402 is `AccountError`. A model that never reached its host does not count towards the limit of candidates.
> - After a time-out the model rests for as long as the request took, 30 to 600 s, and later calls ask that host last. `request_timeout` defaults to 60 s plus 0.1 s for each token asked for, at most 600 s, for remote models.
> - All waiting on one model together is at most `rate_retry_max_wait`, except the first request to the model asked for. A retry or a stand-in that the throttle would hold up longer is not sent.
> - Before a call gives up, it looks once more for declared local servers, then waits for the model that is back soonest after a rate limit or a temporary failure, at most `rate_retry_max_wait` in all, and asks it once. A model that timed out in the same call is not asked again, and the call ends if there is no connection at all.
> - The last of three or more places is kept for a local model.
> - A call that has sent nothing, and has nothing left to wait for, asks the resting model that is back soonest once, if it rests for a temporary failure or a rejected request. A refused key, a missing model and a rate limit are left alone.

| Error class | Kind | When | Same model again? | Afterwards |
|---|---|---|---|---|
| `RateLimitedError` | `rate limited` | 429 | after the stated delay, if at most `rate_retry_max_wait`; with none stated, after a backoff | model cools for the stated delay, else 60 s |
| `AccountError` | `account refused` | 401; 429 or 400 that says the quota or credit is used up | no | host cools for 600 s |
| `ModelUnavailableError` | `model unavailable` | 403, 404; Mistral's `invalid_model` | no | model is out for the session |
| `ContextTooLongError` | `prompt too long` | the provider says so; 413 | no | nothing: a shorter prompt may fit |
| `TransientError` | `temporary failure` | 5xx, 408, no connection | after a backoff, unless it timed out | model cools for 30 s; the host too if there was no connection |
| `RequestRejectedError` | `request rejected` | any other 4xx, an unreadable answer, an unexpected exception | no | model cools for 60 s |

---

### Task 0: Input limits in the catalogue

**Goal:** A catalogue row knows the most input its model takes, where models.dev states one.

**Files:**
- Modify: `src/emmykit/llm/catalogue.py`, `src/emmykit/llm/models_dev.py`, `src/emmykit/llm/data/catalogue_snapshot.json` (generated)
- Modify: `tests/test_llm_catalogue.py`, `tests/test_llm_models_dev.py`, `tests/_llm_samples.py`, `CHANGELOG.md`

**Background.** OpenAI's context limit covers input and output together. `gpt-6-luna` is listed with 1,050,000 tokens of context and refuses more than 922,000 of input. models.dev has that number as `limit.input` on 32 rows of the owner's hosts, and the reduction drops it.

**Acceptance Criteria:**
- [ ] `CatalogueEntry.max_input: int | None` is filled from `limit.input`, and is `None` where models.dev states none or something that is not a positive whole number.
- [ ] `models_dev.FORMAT_VERSION` is 2. A cached file of format 1 is an unusable file, handled as any other: refreshed if allowed, else the snapshot is used.
- [ ] The bundled snapshot is regenerated with `python -m emmykit.llm refresh --snapshot` (the one download this plan makes), `gpt-6-luna` has `max_input == 922000` in it, and `python tools/llm_ranking.py --check` passes, or the ranking's diff is in the task report.

**Verify:** `pixi run -q python -m pytest tests/test_llm_catalogue.py tests/test_llm_models_dev.py tests/test_llm_refresh.py tests/test_llm_snapshot.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Failing tests:** `test_the_input_limit_is_kept` (`{"context": 1050000, "input": 922000, "output": 128000}` → 922000), `test_a_row_without_an_input_limit_has_none`, parametrized with a missing key, `0`, `-1` and `"many"`; `test_a_file_of_the_earlier_format_is_refused`.
- [ ] **Step 2: Implement, regenerate the snapshot, run the Verify command and the gates.**
- [ ] **Step 3: Commit** as `feat: keep each model's input limit in the catalogue`.

---

### Task 1: What every transport shares

**Goal:** `emmykit/llm/transport.py` defines a request, a reply, the errors of the table above and the protocol that both transports follow.

**Files:**
- Create: `src/emmykit/llm/transport.py`, `tests/test_llm_transport.py`

**Acceptance Criteria:**
- [ ] The six error classes derive from `TransportError`, each with the `kind` of the table.
- [ ] `retry_delay` gives the values in Step 1's table.
- [ ] `reply_text` passes the cases that `tests/test_llm.py` has for `LLMs._extract_text_from_openai_like`, moved here with the code.

**Verify:** `pixi run -q python -m pytest tests/test_llm_transport.py -q -p no:cacheprovider` → all pass.

**Interfaces:**

```python
@dataclass(frozen=True)
class Request:
    model: str                                   # canonical name, or a name as the caller gave it
    messages: tuple[Mapping[str, str], ...] = field(repr=False)
    max_tokens: int
    temperature: float | None                    # None: do not send one
    timeout: float                               # seconds
    row: CatalogueEntry | None = None            # None: not in the catalogue
    host: HostInfo | None = None
    api_key: str | None = field(default=None, repr=False)   # for a local server
    pin_address: bool = False                    # strict mode: only the host's own address will do

@dataclass(frozen=True)
class Reply:
    text: str = field(repr=False)
    finish_reason: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    headers: Mapping[str, str] = field(default_factory=dict)   # lower-case names

class TransportError(RuntimeError):
    kind: ClassVar[str]
    headers: Mapping[str, str]                   # of the refusal, lower-case names; may be empty

class RateLimitedError(TransportError):          # kind "rate limited"
    retry_after: float | None                    # seconds
class AccountError(TransportError): ...
class ModelUnavailableError(TransportError): ...
class ContextTooLongError(TransportError): ...
class TransientError(TransportError):            # kind "temporary failure"
    connection: bool                             # the host was not reached at all
    timed_out: bool
class RequestRejectedError(TransportError): ...

class Transport(Protocol):
    def handles(self, host: HostInfo | None) -> bool: ...
    def send(self, request: Request) -> Reply: ...           # raises TransportError, or ImportError if its library is missing
    def count_tokens(self, request: Request) -> int | None: ...   # None: cannot say

def retry_delay(headers: Mapping[str, str], *, now: datetime) -> float | None: ...
def reply_text(response: Any) -> str: ...        # moved from LLMs._extract_text_from_openai_like
```

**Steps:**

- [ ] **Step 1: Failing tests.** `test_retry_delay`, parametrized, with `now` = 2026-12-26 12:00:00 UTC:

  | headers | result |
  |---|---|
  | `{"retry-after": "7"}`, `{"retry-after": "1.5"}` | 7.0, 1.5 |
  | `{"retry-after-ms": "250", "retry-after": "1"}` | 0.25 |
  | `{"retry-after": "Sat, 26 Dec 2026 12:00:30 GMT"}` | 30.0 |
  | the same for 11:59:00 | 0.0 |
  | `{}`, `{"retry-after": ""}`, `"soon"`, `"-5"`, `"nan"`, `"inf"` | `None` |

  Also `test_every_error_has_its_kind`, `test_a_request_does_not_show_its_prompt_or_key` (`repr`), and the moved text cases.
- [ ] **Step 2: Implement, run the Verify command and the gates. Commit** as `feat: define what an LLM transport is and how it fails`. `LLMs._extract_text_from_openai_like` stays until Task 5.

---

### Task 2: The LiteLLM transport

**Goal:** `emmykit/llm/litellm_transport.py` sends one request through LiteLLM, once, and turns whatever goes wrong into one of the six errors.

**Files:**
- Create: `src/emmykit/llm/litellm_transport.py`, `tests/_llm_server.py`, `tests/test_llm_litellm_transport.py`

**Acceptance Criteria:**
- [ ] A request makes exactly one HTTP request, whatever the answer (`num_retries=0`, `max_retries=0`).
- [ ] With the installed LiteLLM and a server on `127.0.0.1`, every row of Step 1's table gives the class stated, for all three providers.
- [ ] With `pin_address=True`, a request to `openai`, `anthropic` or `mistral` goes to that host's address even when `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `MISTRAL_API_BASE`, `litellm.api_base` or LiteLLM's proxy switch names another. For any other host with a redirect in force it raises `RequestRejectedError` and nothing is sent.
- [ ] `pin_address=False` sends no address.
- [ ] A missing LiteLLM raises `ImportError` that says `pip install 'emmykit[llm]'`.

**Verify:** `pixi run -q python -m pytest tests/test_llm_litellm_transport.py -q -p no:cacheprovider` → all pass; the same file passes with LiteLLM 1.101.0 and the current release, by the method in `PROGRESS.md`'s Gotchas.

**Interfaces:**

```python
PROVIDER_PREFIX: Final[dict[str, str]] = {"google": "gemini"}      # from llm.LITELLM_PROVIDER
HOST_ADDRESS: Final[dict[str, str]] = {                            # used in strict mode only
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "mistral": "https://api.mistral.ai/v1",
}

class LiteLLMTransport:                                            # handles every host that is not local, and None
    def __init__(self, *, addresses: Mapping[str, str] = HOST_ADDRESS) -> None: ...

def request_arguments(request: Request) -> dict[str, Any]: ...                 # what completion() is called with
def redirects(host: HostInfo, environ: Mapping[str, str]) -> list[str]: ...   # from llm._redirects
def classify(error: Exception) -> TransportError: ...
```

`send` passes `model` (`<prefix>/<model_id>`, or `request.model` unchanged without a row), `messages`, `max_tokens`, `timeout`, `num_retries=0`, `max_retries=0`; `temperature` with `drop_params=True` when there is one; `api_base` when pinned. An empty text is a reply, not an error. `llm._redirects` and `llm.LITELLM_PROVIDER` stay until Task 5, which switches their users to these.

`classify` looks, in this order, at: the exception chain (`__cause__`, else `__context__`, at most 10 links) for a `ConnectionError`, a `socket.gaierror`, or a class named `ConnectError` or `ConnectTimeout` → `TransientError(connection=True)`; a class named `Timeout` or status 408 → `TransientError(timed_out=True)`; the status. For a 400, 413, 422 or 429 it then needs the provider's own words, because the class or status alone does not say enough. Match them, case-insensitively, against `code`, `type` and the message:

- account: `insufficient_quota`, `exceeded your current quota`, `credit balance`
- too long: `context_length_exceeded`, `ContextWindowExceeded`, `prompt is too long`, `prompt_too_long`, `maximum context length`, `exceed the configured limit`
- no such model: `invalid_model`, `Invalid model:`, `LLM Provider NOT provided`

**Steps:**

- [ ] **Step 1: The server and the failing tests.** `tests/_llm_server.py` answers in each provider's format, with these bodies as recorded from the real providers or their documentation, and `retry-after: 7` on 429, 503 and 529:

  | case | openai | anthropic | mistral | class |
  |---|---|---|---|---|
  | bad key | 401 `invalid_api_key` | 401 `authentication_error` | 401 `{"detail": "Invalid API Key"}` | `AccountError` |
  | no credit | 429 `insufficient_quota` | 400 "Your credit balance is too low" | — | `AccountError` |
  | no access | 403 | 403 `permission_error` | 403 | `ModelUnavailableError` (Anthropic on LiteLLM before 1.101: `TransientError`) |
  | unknown model | 404 `model_not_found` | 404 `not_found_error` | 400 `invalid_model`, 1500, "Invalid model: x" | `ModelUnavailableError` |
  | too long | 400 `context_length_exceeded`, "Input tokens exceed the configured limit of 922000 tokens." | 400 "prompt is too long: 2200057 tokens > 1000000 maximum" | 400 `invalid_request_prompt_too_long`, 3059, "Prompt 36047 > 32768 maximum context length" | `ContextTooLongError` |
  | bad value | 400 `invalid_value` | 400 `invalid_request_error` | 400 | `RequestRejectedError` |
  | rate limit | 429 | 429 `rate_limit_error` | 429 | `RateLimitedError`, `retry_after == 7` |
  | server error | 500, 503 | 500, 529 `overloaded_error` | 500, 503 | `TransientError`, neither flag set |
  | nothing listening | | | | `TransientError`, `connection` |
  | no answer in time | | | | `TransientError`, `timed_out` |

  Also: one request per call; reply text, usage and finish reason for the three formats; empty text with `"length"`; the pinned-address cases, with a second server that must see nothing; a missing library (`sys.modules["litellm"] = None`); no key and no prompt in any raised message.
- [ ] **Step 2: Implement, run the Verify commands and the gates. Commit** as `feat: send through LiteLLM once and say what went wrong`.

---

### Task 3: The local transport

**Goal:** `emmykit/llm/local_transport.py` sends a request to a llama.cpp, vLLM or similar server directly, with nothing but the standard library.

**Files:**
- Create: `src/emmykit/llm/local_transport.py`, `tests/test_llm_local_transport.py`

**Acceptance Criteria:**
- [ ] It posts to `<host.api>/chat/completions` (`HostInfo.api` ends in `/v1`) with the served id unchanged, including `responses/x`, `openai/x` and `a/b/c`.
- [ ] `HTTP_PROXY`, `HTTPS_PROXY` and `ALL_PROXY` are ignored: a second server acting as the proxy sees nothing.
- [ ] The key goes only to the configured server: no redirect is followed; a 3xx answer is a `RequestRejectedError`.
- [ ] Every row of Step 1's table gives the class stated, and at most 64 MiB of an answer is read.
- [ ] The module does not import LiteLLM, and works when it is not installed.

**Verify:** `pixi run -q python -m pytest tests/test_llm_local_transport.py -q -p no:cacheprovider` → all pass.

**Interfaces:** `class LocalTransport` with the `Transport` methods. `handles` is true for a local host only; `count_tokens` returns `None`.

**Steps:**

- [ ] **Step 1: Failing tests:**

  | answer | result |
  |---|---|
  | 200 with a normal completion | `Reply`, with usage and finish reason |
  | 200 without `usage` | `Reply`, tokens `None` |
  | 200 with HTML, a JSON list, `{}`, or `{"choices": []}` | `RequestRejectedError` |
  | 400 with `exceed_context_size_error` (llama.cpp) or "maximum context length" (vLLM) | `ContextTooLongError` |
  | 401, 403 | `AccountError` |
  | 404 | `ModelUnavailableError` |
  | 429 with `retry-after: 2` | `RateLimitedError`, 2.0 |
  | 500, 503 "Loading model" | `TransientError` |
  | 307 to the second server | `RequestRejectedError`, second server unused |
  | nothing listening | `TransientError`, `connection` |
  | headers sent, then silence past the timeout | `TransientError`, `timed_out` |

- [ ] **Step 2: Implement, run the Verify command and the gates. Commit** as `feat: call local servers directly, never through a proxy`.

---

### Task 4: The failover engine

**Goal:** `emmykit/llm/failover.py` tries candidates in order, treats each kind of failure as the table says, and reports what it did.

**Files:**
- Create: `src/emmykit/llm/failover.py`, `tests/test_llm_failover.py`

**Acceptance Criteria:**
- [ ] The behaviour is the table under "What each failure means", tested with a fake clock and a fake sleep, so the file's tests take under a second.
- [ ] There is one `Attempt` for each request, retries included. `max_candidates` counts models, not requests.
- [ ] A candidate that is cooling down is skipped, is not an attempt, and does not count towards `max_candidates`.
- [ ] A stated delay longer than `max_wait` is not waited for: the model cools down for that long and the next candidate is tried.
- [ ] An exception that is not a `TransportError` ends the run at once and unchanged.
- [ ] When nothing answered, `FailoverError` (a `RuntimeError`) carries the attempts, and its message names each model and its outcome. If every candidate was cooling down, it says so and gives the shortest time left.

**Verify:** `pixi run -q python -m pytest tests/test_llm_failover.py -q -p no:cacheprovider` → all pass.

**Interfaces:**

```python
@dataclass(frozen=True)
class Attempt:
    model: str
    outcome: str            # "ok" or the error's kind
    seconds: float
    detail: str = ""        # the provider's words, at most 300 characters

class FailoverError(RuntimeError):
    attempts: tuple[Attempt, ...]

class Cooldowns:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None: ...
    def cool_model(self, model: str, seconds: float) -> None: ...   # math.inf: for the session
    def cool_host(self, host: str, seconds: float) -> None: ...
    def model_left(self, model: str) -> float: ...                  # 0.0: usable
    def host_left(self, host: str) -> float: ...

def run_failover(candidates: Iterable[tuple[str, str]],             # (model, host), best first; read lazily
                 attempt: Callable[[str], Reply], *,
                 cooldowns: Cooldowns, max_candidates: int, retries: int, max_wait: float,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> tuple[str, Reply, tuple[Attempt, ...]]: ...
```

Backoff before retry `n` (from 0): a random time between half of and all of `min(max_wait, 2 ** n)` seconds. Every failed attempt logs one `WARNING` with the model, the kind and the detail. A cooldown never shortens one already running.

**Steps:**

- [ ] **Step 1: Failing tests,** one per row of the failure table, and: `test_a_dead_host_is_not_asked_through_its_other_models`; `test_an_outage_reaches_the_local_model_whatever_its_rank` (nine remote models on three hosts, all without a connection, then a local one, with `max_candidates=6` and `retries=0`: four attempts, the last `"ok"`); `test_a_bad_key_is_not_tried_again_on_the_next_run`; `test_a_cooldown_ends_by_itself`; `test_a_success_does_not_clear_other_cooldowns`; `test_an_hour_long_delay_is_not_waited_for`; `test_the_error_lists_every_model_and_why`; `test_a_candidate_offered_twice_is_tried_once`.
- [ ] **Step 2: Implement, run the Verify command and the gates. Commit** as `feat: add a failover engine that knows what went wrong`.

---

### Task 5: `complete()`, and `LLMs` on the new parts

**Goal:** `LLMs.complete()` sends through the transports and the engine, `send_prompt()` returns its text, and the old sending code is gone.

**Files:**
- Modify: `src/emmykit/llm/__init__.py`, `src/emmykit/llm/__main__.py`, `src/emmykit/__init__.py`, `scripts/llm_live_check.py`, `pyproject.toml`
- Create: `tests/test_llm_complete.py`
- Modify: `tests/test_llm.py`, `tests/_baseline_signatures.json`, `tools/_layout.json`, `tools/generate_readme.py`, `README.md` (generated), `CHANGELOG.md`

**Acceptance Criteria:**
- [ ] `complete()` returns a `Completion`; `send_prompt(...)` equals `complete(...).text` with the same arguments.
- [ ] Candidates are the requested model, then the ranking under the applied strategy, made by applying it again and again without the earlier winners, so custom strategies work. A strategy that returns something outside the pool ends the ranking.
- [ ] Before each request, in this order: the strict-mode check; the prompt is counted and `max_tokens` is cut to fit the model's context, input and output limits; the throttle.
- [ ] A prompt that does not fit the **requested** model raises `ValueError` before anything is sent, as today, now also when it exceeds `max_input`. A failover candidate that it does not fit is skipped.
- [ ] `cost` uses the row's prices and the reported tokens; it is `None` when a price or a count is unknown, and `0.0` for a local model.
- [ ] The policy file is read by `apply_config()` only, not again during a call. A refused candidate ends the call with `NotClearedError`: it is not skipped in silence.
- [ ] A call does not change `LLMs.model`. A cooling model or host shows in `filter_reasons` as `temporarily_unavailable(model)` or `temporarily_unavailable(provider)`, as today.
- [ ] `LLMConfig` gains `retries_per_model: int = 2`, `max_failover_candidates: int = 6` and `request_timeout: float = 600.0`, and loses `rate_retry_max_attempts`. `rate_retry_max_wait` is the longest stated delay that is waited for.
- [ ] `LLMs(transports=...)` replaces the default `[LocalTransport(), LiteLLMTransport()]`; the first that handles the host is used.
- [ ] The paid availability probe is sent through the transport, once, with `availability_probe_timeout`.
- [ ] Gone: `_call_with_backoff`, `_litellm_call_args`, `_assert_local_id_kept`, `_should_ban_provider_for`, `_ensure_litellm`, `_extract_text_from_openai_like`, `_temp_unavailable_models`, `_temp_unavailable_providers`, and `tenacity` from the `llm` and `all` extras. `rg -n 'import litellm|import_module\("litellm"\)' src/emmykit` finds `litellm_transport.py` only.
- [ ] `__main__.py` and `scripts/llm_live_check.py` use `litellm_transport.redirects` and `request_arguments`; their tests pass. Task 8 changes what the script does. `pixi.toml` keeps `tenacity`: removing it needs a relock.

**Verify:** `pixi run -q python -m pytest tests/test_llm_complete.py tests/test_llm.py tests/test_llm_selection.py -q -p no:cacheprovider` → all pass; then the full suite.

**Interfaces:**

```python
@dataclass(frozen=True)
class Completion:
    text: str = field(repr=False)
    model: str                       # canonical name of the model that answered
    host: str
    finish_reason: str | None
    tokens_in: int | None
    tokens_out: int | None
    cost: float | None               # USD
    seconds: float                   # the whole call, waits included
    attempts: tuple[Attempt, ...]    # the last one is "ok"

def complete(self, prompt: str, system_message: str = "", model: str | None = None,
             temperature: float | None = None, max_tokens: int | None = None) -> Completion: ...
```

`None` means: the selected model; `LLMConfig.default_temperature`; `LLMConfig.max_tokens`. An empty system message is not sent. Without an applied config and without `model`, `complete()` raises `RuntimeError` that says to call `apply_config()`. `Completion`, `Attempt` and `FailoverError` are exported from `emmykit`; the error classes stay in `emmykit.llm.transport`.

`tokenize()` and the chat count ask the transport first, then `tiktoken` for OpenAI models, then the rough heuristic; a local model goes straight to the heuristic, as today.

**Steps:**

- [ ] **Step 1: Failing tests** in `tests/test_llm_complete.py`, with `LLMs(catalogue=sample_catalogue(), scores=sample_scores(), transports=[fake])`, where the fake answers or raises by script and records every `Request`. At least:
  - `test_complete_reports_who_answered_and_what_it_cost`: `openai/gpt-5-mini` at $0.25 and $1.00 per million, 1,000 tokens in and 500 out → `cost == pytest.approx(0.00075)`, one attempt, `"ok"`.
  - `test_an_unknown_price_or_count_gives_no_cost`; `test_a_local_model_costs_nothing`.
  - `test_failover_follows_the_strategy`, with `code_skill_then_price` and with a registered custom strategy.
  - `test_a_bad_key_moves_to_another_provider_and_is_remembered`: two calls; the second makes one request.
  - `test_every_failure_is_listed`: `FailoverError` has every attempt; neither its text nor the log holds the prompt or the key.
  - `test_strict_mode_is_checked_before_every_request`: a policy that clears the sample's `mirror` host; while the first request, to `openai`, is failing, `MIRROR_BASE_URL` gets set; the next candidate is on `mirror` → `NotClearedError`, nothing sent to it.
  - `test_a_prompt_over_the_input_limit_is_a_value_error`: `max_input=100`, context 1,000, 101 tokens.
  - `test_a_failover_model_that_is_too_small_is_skipped`; `test_max_tokens_is_cut_for_each_model_on_its_own`.
  - `test_an_empty_reply_is_returned_with_its_reason`: one request.
  - `test_every_request_is_throttled`: a retry and a failover each write a row to the rate log.
  - `test_the_offline_fallback_needs_no_litellm`: `sys.modules["litellm"] = None`, no internet, a declared local server → answered.
  - `test_a_remote_model_without_litellm_is_an_import_error`.
  - `test_send_prompt_returns_the_text_of_complete`.
- [ ] **Step 2: Port `tests/test_llm.py`.** Tests that patch `_call_with_backoff`, or set a fake `litellm` module to see what is sent, use the fake transport instead and keep what they assert. Say in the report which tests were removed because a transport test now covers them, and which one.
- [ ] **Step 3: Implement and remove the old code. Update the public surface.**
- [ ] **Step 4: Run the Verify commands and the full suite. Commit** as `feat!: add LLMs.complete() and answer each failure in kind`.

---

### Task 6: Pinned addresses in strict mode

**Goal:** In strict mode a redirect variable no longer costs the use of OpenAI, Anthropic or Mistral, and still never changes where a request goes.

**Files:**
- Modify: `src/emmykit/llm/__init__.py`, `src/emmykit/llm/loading.py`, `src/emmykit/llm/__main__.py`
- Modify: `tests/test_llm.py`, `tests/test_llm_loading.py`, `tests/test_llm_cli.py`, `CHANGELOG.md`

**Acceptance Criteria:**
- [ ] With `only_cleared_models=True`, every `Request` has `pin_address=True`; otherwise `False`.
- [ ] In strict mode a redirected host with an address in `HOST_ADDRESS` is loaded and used, without a warning. One without an address is left out and refused as today.
- [ ] Outside strict mode nothing changes: the variable is honoured, with one warning per host.
- [ ] `show --strict` lists the rows that `LLMs` loads. `check` still reports every redirect, as `redirected host: openai (OPENAI_BASE_URL is set; strict mode ignores it)` where the address is pinned, and that line alone does not make it exit 1.
- [ ] **End to end:** strict mode, `OPENAI_BASE_URL` naming a second server, `addresses={"openai": <first server>}`: the first server answers and the second sees nothing.

**Verify:** `pixi run -q python -m pytest tests/test_llm.py tests/test_llm_loading.py tests/test_llm_cli.py tests/test_llm_litellm_transport.py -q -p no:cacheprovider` → all pass.

**Steps:**

- [ ] **Step 1: Failing tests** for each criterion. The existing tests for the redirect rule keep their cases with a host outside `HOST_ADDRESS` (`google`); say which changed.
- [ ] **Step 2: Implement, run the Verify command and the gates. Commit** as `feat: keep a cleared host in use when a variable would redirect it`.

---

### Task 7: Two repairs in `LLMs`

**Goal:** `alternative_model()` honours overrides that widen the choice, and a deprecated model named in a call is sent with what the catalogue knows about it.

**Files:**
- Modify: `src/emmykit/llm/__init__.py`, `tests/test_llm.py`, `CHANGELOG.md`

**Acceptance Criteria:**
- [ ] `alternative_model(hosts=[...])` and `alternative_model(only_cleared_models=False)` work after an `apply_config()` that was narrower, without `candidate_models=[]`: it starts from the config the caller applied, not the resolved one.
- [ ] It leaves nothing behind: `model_info`, `describe_selection()` (the catalogue and scores layers included), `selected` and the strict-mode state are the same before and after, also when it raises.
- [ ] Outside strict mode, `send_prompt()` and `complete()` with a deprecated model of an active host use its row (temperature flag, limits, prices, LiteLLM prefix), with one warning. In strict mode it is refused with the same advice as today.

**Verify:** `pixi run -q python -m pytest tests/test_llm.py -q -p no:cacheprovider -k 'alternative or deprecated'` → all pass; then the full suite.

**Steps:**

- [ ] **Step 1: Failing tests** for each criterion. **Step 2: Implement. Step 3: Commit** as `fix: let alternative_model widen the choice, and use what is known of a deprecated model`.

---

### Task 8: Live check and records

**Goal:** The live check tries `complete()`, and every record says what the code does.

**Files:**
- Modify: `scripts/llm_live_check.py`, `tests/test_llm_live_check.py`, `RELEASING.md`, `CHANGELOG.md`, `PROGRESS.md`, `README.md` (generated), the module docstring of `src/emmykit/llm/__init__.py`, the design's status line

**Acceptance Criteria:**
- [ ] Each `library` case calls `complete()` and prints the model, the cost and the time. The file gains `model`, `finish_reason`, `tokens_in`, `tokens_out` and `cost`, and still holds no reply text.
- [ ] One new case per provider sends through `LLMs` with a wrong key first and a second provider behind it, when two keys are set, and records the attempts.
- [ ] `RELEASING.md` has a step that runs `tests/test_llm*.py` with LiteLLM 1.101.0 and with the current release, as commands that can be pasted.
- [ ] The module docstring explains `complete()`, what happens on each kind of failure, and the new settings, in plain sentences.
- [ ] `CHANGELOG.md` lists every breaking change: the removed hooks and the removed setting, that `LLMs.model` no longer changes after a failover, that the policy file is not read again during a call, and that `tenacity` is no longer installed.
- [ ] `PROGRESS.md` drops the deferred items this plan settled and lists what it leaves.
- [ ] The full suite passes with no skips, here and with both other LiteLLM versions; the four new modules have at least 95% line coverage; the gates are clean.

**Verify:** `pixi run -q python -m pytest --cov -q -p no:cacheprovider | tail -30` → no failures; coverage as stated.

**Steps:**

- [ ] **Step 1: Failing tests for the script. Step 2: Implement. Step 3: Bring the records up to date.**
- [ ] **Step 4: Commit** as `feat: try complete() in the live check` and `docs: close out the transport stage of the LLM work`.

---

### Task 9: The owner's live run

**Goal:** The owner has run `scripts/llm_live_check.py` with the finished code and at least one provider key, its `library` cases all say `worked`, and the outcome is recorded in `PROGRESS.md` on a line starting `- **Live check of stage 3 (owner,`.

> **USER-ORDERED GATE — NON-SKIPPABLE.** This task was requested by the user in the current conversation. It MUST NOT be closed by walking around it, by declaring it "verified inline", or by substituting a cheaper check. Close only after every item in `acceptanceCriteria` has been re-validated independently, with output captured.

**Files:**
- Modify: `PROGRESS.md`

**Acceptance Criteria:**
- [ ] The owner was given the commands, in short lines, and ran them on their own machine.
- [ ] The results file was read: every `library` case has the outcome `ok`, and no key, id, prompt or reply is in it.
- [ ] `PROGRESS.md` has the line, with the date, the providers and the LiteLLM version, and no account figures.

**Verify:** `rg -n '^- \*\*Live check of stage 3 \(owner, ' PROGRESS.md` → exactly one line.

**Steps:**

- [ ] **Step 1: Ask the owner to run it.** One provider is enough. Do not proceed on silence.
- [ ] **Step 2: Read the file, fix what it shows with a test first, record the outcome, and commit** as `docs: record the live check of the transport stage`.

---

## Rulings made while carrying out this plan

Decisions taken on the owner's behalf while the plan was carried out, in the order they were made, copied from the execution ledger. Each gives what was decided, why, and what it costs if it is wrong. The owner can overturn any of them. "I1", "C1", "N1", "M7" and the like are finding numbers of this plan's reviews. A later entry replaces an earlier one where they differ.

1. constructors are TransportError(message, *, headers=None), RateLimitedError(..., retry_after=None), TransientError(..., connection=False, timed_out=False), all extra arguments keyword-only — the obvious shape — costs nothing if wrong
2. litellm_transport also gets library_redirects() -> list[str], which names litellm.api_base and litellm.use_litellm_proxy when set on an already imported module, without importing it — LLMs must not import litellm — costs nothing if wrong
3. LLMs leaves out a failover candidate that the prompt does not fit while it generates the candidates, so it is neither an Attempt nor counted — the plan's "one Attempt for each request" — costs nothing if wrong
4. reply_text is fixed, not kept as inherited — a text field that is None or a list goes through the same normalisation as message content, and a response with no text field at all raises RequestRejectedError("unreadable answer") instead of returning str(response) — the plan's failure table counts an unreadable answer as rejected, and a dumped object must not pass for a reply — costs a changed answer for exotic response shapes if wrong
5. the two other minors join the round (repr=False on Request.host; retry_delay treats a non-string value as absent) — one line each — costs nothing if wrong
6. with the proxy switch on (USE_LITELLM_PROXY or litellm.use_litellm_proxy) a pinned request is refused before anything is sent, for every host, and strict mode keeps leaving remote hosts out as today — it cannot work, and it would hand the provider another service's key; this narrows change 2 of the plan, which counted the switch among what an explicit address beats — costs a strict machine its remote models while the switch is on if wrong, as in 0.8.0
7. a redirect answered by the pinned provider's own server is accepted — that server is the cleared host, reached over TLS, and stopping it needs an HTTP client of our own — costs a prompt to wherever a provider redirects if wrong; goes into PROGRESS.md as a known limit
8. nothing logs exc_info or a traceback of a provider error; only str(error) — carried to Tasks 4 and 5
9. a message that is there but has no content field (a reasoning-only reply) is an empty reply, not an unreadable answer; only a missing choice or message is unreadable — Review Focus 5 — costs an empty text where a server changed its format if wrong; folded into Task 2's follow-up commit
10. C1 — both settings count as redirects that an explicit address does not beat: refused when pinned, for every host — same reason as the proxy switch — costs a strict machine its remote models while a program sets them; note for the owner: 0.8.0 does not notice them either (they need a program that sets LiteLLM's globals)
11. I1 — a pinned request passes api_key, the first of the host's own variables that is set — the key must belong to the address — costs nothing if wrong
12. I2 — as the finding suggests; 504 counts as timed out only without a server's own wording, else as a server error — costs one extra retry if wrong
13. I3 — "exceeded your current quota" on a 429 means a used-up account only if the text names no delay ("retry in 31.5s") and no per-minute or per-second quota; a delay named in the text is used as retry_after when no header has one — Google's wording is known from its API's public answers — costs a few pointless retries on a used-up Google account if wrong
14. minors 3 (a test that needs another test), 4 (billing and bad-key words) and 6 (masking) join the round; 1, 2, 5, 7, 8 are deferred to the final triage
15. a model whose request never reached its host does not count towards max_candidates — the offline fallback is the owner's headline case and the cap is there to limit paid requests — costs a longer walk through dead hosts if wrong (each host is asked once)
16. run_failover takes prepare: Callable[[str], None] | None, called before each request and not timed — LLMs counts, fits and throttles there, and does the strict check and the send in attempt — costs nothing if wrong
17. these two follow-ups run side by side with Task 2's fix round; each commits with explicit paths (git commit -- <files>) — the files are disjoint — costs a retry on an index lock if wrong
18. I1 — when a model fails with "rate limited" or "temporary failure", the host's other candidates are put off until every candidate of another host has been tried, then tried in their order if places are left — a limit or an outage is usually the provider's, and the owner wants another provider asked — costs a lower-ranked model of another provider being used where a sibling would have worked if wrong
19. the time asleep for one model is at most max_wait in all, not per retry — the owner was told "waits up to a minute, then tries the next model" — costs one retry less if wrong
20. a connection that times out sets both flags (not asked again, host cools), and both transports connect with a timeout of at most 10 s, whatever the request timeout — a network that drops packets must not hold a call for minutes — costs a failed first try on a very slow link if wrong; goes to Task 2's agent as round 2, for both transports
21. six hosts in trouble at once still end a call before a local model is asked — accepted: the owner has three — costs a failed call in that case if wrong; goes into PROGRESS.md
22. a pinned request without a key of its own host is refused with AccountError — LiteLLM would otherwise pick another provider's — costs nothing if wrong (such a request could not succeed)
23. LiteLLM's header list fetch from GitHub is accepted and written down for the owner — it carries neither key nor prompt, and stopping it changes the caller's environment — costs one unannounced GET per process if wrong
24. the three settings count as obstacles to pinning, whatever they hold — a header set for another service must not travel to a provider in strict mode — costs a strict machine its remote models while a program sets one if wrong
25. loggers in litellm.callbacks that receive the prompt are accepted — the calling program put them there itself, in its own process, and strict mode decides about models — goes into PROGRESS.md for the owner
26. round 3 goes to a fresh sonnet agent instead of the original — the change is four lines and the original's context is very large — costs nothing if wrong
27. I2 — ImportError reaches the caller only when the requested model is remote; for a failover candidate it counts as "host not reached" (nothing sent, host left alone, does not count), so local ones are still asked, and a failed call lists its attempts — costs nothing if wrong
28. I3 — a WARNING per call names the model passed over, for how long, and what is asked instead; cooldowns themselves stay as designed — costs a log line if wrong
29. minors 1 (one clamp warning per call and model) and 2 (say why no other model could be tried) join the round; minor 4 is in Task 6; minor 3 (1.73.6 prints a few characters of a reply in a pydantic warning) goes into PROGRESS.md: it is below the version that pip installs
30. I1 — a probe is pinned when the config being evaluated or the applied one is strict, and the probe cache is keyed on host and pinned — costs nothing if wrong
31. minor 1 (one label, an ignorable redirect is no problem line), minor 2 (NotClearedError names what stands in the way, not only the loading warning) and minor 4 (the Transport protocol's docstring says what pin_address demands) join the round; 3, 5, 6, 7 deferred; 8 is the controller's; the edits to docs/design.md and PROGRESS.md were instructed
32. Task 6's fix round and Task 7 go to one fresh opus agent, two commits, after Task 5's fix is committed — the hole is in alternative_model, which Task 7 repairs — costs a mixed review if wrong
33. a missing LiteLLM is raised with timed_out=True as well (no retry) and is not written to the rate log; the 30 s cooldown is accepted, since the attempt's text says LiteLLM is not installed — costs a confusing FailoverError in a rare setup if wrong
34. the "no other model" warning is logged only when the config left out models that would otherwise be candidates, not when there simply is one — costs nothing if wrong
35. the llm and all extras ask for litellm>=1.112.0 (Task 8), and the version tests run with 1.112.0 instead of 1.101.0 — otherwise an unreachable Anthropic or Mistral holds a call for minutes; it also makes the !=1.107.0 exclusion unnecessary — costs a user who must keep an older LiteLLM a dependency conflict if wrong
36. Task 8's findings join the single fix wave of the final review — text corrections, one context — costs a slightly larger wave if wrong
37. I1 — before giving up, wait for the model that is back soonest, at most rate_retry_max_wait in all, and ask it once; only for rate limits and temporary failures; selecting never fails because models are resting — the owner's sentence — costs up to a minute before a failed call fails if wrong
38. I2 — after a time-out a model rests as long as the request took (30 to 600 s); request_timeout defaults to 60 s + 0.1 s per token asked for, at most 600 s, for remote models, and 600 s for local ones — ten minutes for 1,000 tokens is never a healthy answer — costs a cut-off slow answer if wrong (a caller can set a number)
39. I3 — retries and stand-ins wait for the throttle only within rate_retry_max_wait, otherwise the next model is asked; long waits are announced — costs a stand-in's answer where waiting would have kept the model if wrong
40. I4 — a host's other candidates are put off after any failure except a too long prompt; this replaces the narrower rule of Task 4 — costs nothing if wrong (they still get their turn)
41. I5 — a warning when a declared local server does not answer, and one more look before a call gives up — costs a short delay before a failed call fails if wrong
42. I6 and minors M1–M9 as the wave's brief says, with M7 and the thread rule as documentation; the triage's other deferrals stand
43. a model that timed out in this call is not asked again in its second phase — it would hang again, and the time-out may have been paid for — costs a missed recovery within one call if wrong; brings three hanging providers from 32 to 16 min
44. when every failure of the call was "could not connect" and the first model asked again cannot connect either, the call ends — there is no internet, and waiting for the others only delays the error — costs an answer from a host that comes back a few seconds later if wrong
45. accepted as built — a declined retry keeps its place; a host that timed out is asked last by later calls; the last of three or more places is kept for a local model; the outcome "library missing"
46. N1 and O1 are fixed now instead of being put to the owner as an open choice — the remedy is about 20 lines, it was tried by the reviewer, and the branch would otherwise do worse than 0.8.0 for a program that names one model — costs one more small round if wrong
47. the rule — a call that has sent nothing, and has nothing left to wait for, asks the model that is back soonest once, if it rests for a temporary failure (a time-out included) or a rejected request; not for a refused key (the owner was told that provider is left alone), a missing model, or a rate limit whose stated delay has not passed — costs one possibly pointless request per call if wrong
48. N4 joins; N2 and N3 go into PROGRESS.md
49. confirmed — the outcome of the early request replaces the old rest, and a model that answers is used normally again — a fresh answer is better evidence than an old failure — costs one more try of a flaky model if wrong
50. L1 is fixed now — early requests take turns: among the models that may be asked early, the one asked early longest ago (or never) goes first, then the one back soonest — five lines, tried by the reviewer — costs nothing if wrong
51. L4 is fixed — an answered early request does not count as a turn; one line, tried by the reviewer, and checked by the controller with the reviewer's drivers instead of another review round — costs nothing if wrong
