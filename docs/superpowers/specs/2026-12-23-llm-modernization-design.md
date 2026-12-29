# LLM module modernization — design

Date: 2026-12-23. Status: **approved by the owner on 2026-12-24**; stages 0
to 2 are released as 0.8.0, stage 3 as 0.9.0 and stage 4 as 0.10.0; the owner
accepted the scoring rule for stage 2 on 2026-12-24. A
reviewer read it once as a builder would before approval; what they found is
folded in.
Background facts and measurements are in
`2026-12-23-llm-modernization-research.md`; this document does not repeat
them.

Throughout, **Owner** marks something the owner decided in conversation and
**Call** marks a choice made while writing this document, which the owner can
overturn.

## 1. Intent

The owner's programs call LLMs through `emmykit.llm`. They want a call that
does not fail because one provider has a problem: retry the model, then try
other models, then, if the internet is down, use a local model. They want the
model chosen by price, skill, speed and locality, they must respect a
`cleared` restriction on NASA machines, and they do not want to maintain a
database of models by hand.

Today the candidates are a hand-written table of 32 models backed by 62
hand-collected references. It is stale. The attempted replacement
(`model_registry/`) merges two sources into one JSON file, matched them
poorly, and can no longer refresh because its main source retired the
endpoint.

## 2. Goals, non-goals, anti-goals

### Goals

1. **No hand-maintained list of models.** Candidates are discovered;
   metadata comes from maintained open sources.
2. **No loss of behaviour.** The eight strategies, custom strategies, the
   weighted scorer, the filters (provider, model, context, cost cap, speed
   floor), failover, offline fallback to local, the cross-process throttle,
   `cleared`, the context-window clamp and `send_prompt` all remain.
3. **Reach does not shrink.** Anything LiteLLM can call today stays callable.
   Adding a provider means adding its key, plus at most one mapping line.
4. **`cleared` fails closed** where it is required: an uncleared or
   unclassifiable model can be neither selected nor loaded.
5. **Works offline** and where the data sources are unreachable.
6. **What stays hand-maintained is small, explicit and separate** from
   generated data: the cleared policy, a short list of which benchmarks count
   as coding or general, and optional overrides.
7. **Testable without network or keys.**
8. **Self-updating where no database can help**: rate limits and speed are
   learned from real responses.

### Non-goals

- Streaming, tool calls, structured output, images, an async API. The module
  stays text in, text out. The seams must not rule these out later.
- Choosing a model by analysing the prompt.
- Treating reasoning-effort variants as separate candidates.
- Designing for or testing cloud platforms, aggregators or gateways. They
  stay reachable through LiteLLM and nothing more is promised.
- Ollama-specific support. **Owner:** Ollama is out.
- Shipping Artificial Analysis data in the package.
- Measuring time to first token ourselves (it needs streaming).
- Free tiers of remote providers.

### Anti-goals (a failure even if it runs)

- An uncleared model is used on a machine that requires cleared models.
- A default passes for a measurement. Unknown must be visibly unknown; the
  0.5 skill, 8,192 context and 0.0 price problems must not recur.
- A per-model table creeps back in as something normal operation needs.
- A network failure or a bad upstream file breaks a call or an import.
- The code depends on LiteLLM internals (`Router`, private attributes) more
  than it does today.
- A model is chosen as cheapest because its price was unknown.

## 3. Constraints

- Python 3.12 or newer. The base package stays stdlib-only; third-party
  packages are imported lazily inside functions under an extra.
- The public surface is pinned by `tests/test_public_api.py` and
  `tests/_baseline_signatures.json`. Every surface change updates the
  baseline deliberately, in the same commit, with a CHANGELOG entry. Breaking
  changes are acceptable before 1.0 and are marked `!`.
- Licences: models.dev is MIT and may be bundled with its notice. Epoch AI
  data is CC BY 4.0 and may be bundled with attribution. Artificial Analysis
  data may only be fetched by each user with their own key, cached locally
  and attributed; it is never bundled or committed.
- LiteLLM installations in use range from 1.73 to 1.115 and later. The
  adapter may use only: `completion`; the exception classes and their public
  attributes (`status_code`, `response`); `token_counter`;
  `validate_environment`; `model_cost`. **Call:** one exception is allowed.
  LiteLLM exposes a successful response's provider headers only on
  underscore-prefixed attributes; the adapter reads them defensively in one
  place, under a contract test. If they are absent, learning from successful
  responses is off and learning from 429 errors, which uses the public
  `response` on the exception, still works. `Router` and `get_valid_models`
  are not used: the latter cannot tell "the host says no" from "the request
  failed".
- `model_registry/` and `old_conversation/` are the owner's untracked
  material. They are read, never edited, deleted or committed without asking.
- Repo rules apply: red/green TDD, type hints, Google docstrings, pixi,
  Conventional Commits.

## 4. Approaches considered

**A. Replace the table, keep the engine.** Keep `llm.py` and LiteLLM as they
are; generate the table from open sources. Smallest change. It keeps error
handling by message text, a 2,000-line class with failover tangled into
selection state, and invented rate limits.

**B. Hand reliability to LiteLLM's `Router`.** Proposed in the old
conversation. It removes about 150 lines of retry and failover code but ties
the module to LiteLLM's most volatile part, and `Router` cannot share rate
limits across processes, so the SQLite throttle would stay anyway. Rejected.

**C. A small core with clear seams.** Rebuild `emmykit.llm` as a package of
single-purpose pieces. As first proposed, C replaced LiteLLM with
standard-library adapters; that would have cut reach.

**Owner: revised C.** LiteLLM stays the default transport behind a seam, so
no reach is lost and LiteLLM keeps tracking provider API changes. A
standard-library adapter is a second path added later. `model_registry.py` is
reworked into the catalogue builder, not discarded.

## 5. Design

### 5.1 Shape

`emmykit.llm` becomes a package; `from emmykit.llm import ...` and
`from emmykit import LLMs` keep working. The pieces:

| Piece | Responsibility |
|---|---|
| Catalogue | Discover reachable hosts, load their model rows, cache them |
| Scores | Derive `general_skill` and `code_skill` with provenance |
| Policy | Decide `cleared`; enforce strict mode |
| Selection | The strategies and the weighted scorer |
| Limiter | Cross-process throttle, learned limits, observations |
| Transport | Send one request through one library; raise typed errors |
| Client | `LLMs`: selection, retry, failover, offline fallback |
| Tokens | Count or estimate tokens |
| CLI | `python -m emmykit.llm refresh / show / check` |

Selecting: discover hosts, load rows, attach scores, apply policy, build
`ModelInfo` candidates, filter, run the strategy.

Sending: for each candidate in ranked order, throttle, call the transport
with bounded retries, and on success record what was learned and return. On
an error, classify it, cool the model or host down, and move on.

### 5.2 Catalogue

**Identity.** A row is a *(host, model id)* pair. The host is who is called
and billed, using models.dev's provider id (`openai`, `anthropic`,
`mistral`, or `local:<name>` for a local server). The model id is that
host's own API id. Each row also carries the originating **lab** and the
model **family**. The same model on two hosts is two rows.

**Call: canonical names.** `ModelInfo.name` becomes `host/model_id`
(`anthropic/claude-sonnet-5-6`). Anywhere a model name is accepted
(`send_prompt`, `candidate_models`, `model_filter`, score overrides), a bare
id is also accepted when exactly one active host offers it; an ambiguous bare
id is a `ValueError` naming the choices. This is a breaking change for code
that compares `llms.model` with a bare id.

**Which hosts are active.** A host is active when the transport that would
call it reports its credentials present (for LiteLLM,
`validate_environment`). A local server is active when its `/v1/models`
answers. Only active hosts are loaded. `LLMConfig.hosts` can restrict this
further. No list of provider environment variables is kept in the code.

**Where a row's fields come from.**

- *models.dev* is primary: id, display name, family, release date, context
  and output limits, input and output price, modalities, `type`, `status`,
  whether temperature is accepted, open-weights flag, `canonical_model_id`.
- *LiteLLM's cost map*, when LiteLLM is importable, supplies the exact string
  LiteLLM needs to call the row, fills any limit or price models.dev lacks,
  and supplies `deprecation_date`. The join is by provider and model id,
  which is exact for the owner's three providers.
- *A local server's `/v1/models`*, fetched with the standard library,
  supplies its rows: ids, and context length and parameter count where the
  server reports them. Price is zero.

**Call: a remote host's model list is not used to confirm rows.** A row is
available when its host's credentials are present. Whether this key is
actually offered a given model is found out on first use: the host answers
"model unavailable" and failover drops that model for the session. Rows are
never dropped for being absent from a host's list, because hosts list dated
ids while the catalogue also carries aliases such as `-latest`. Today's free
probe, which checks no credentials, becomes the credentials check. The paid
one-token probe (`availability_probe_allow_costly`) stays as it is, sent
through the transport.

Each field's source is recorded in `ModelInfo.meta` and shown by
`describe_selection()`.

**Chat rows only.** A row is a candidate when its `type` is absent or
`chat`, it outputs text, and it is not deprecated. A deprecated model is
used only if named explicitly, with a warning.

**Unknown is not zero.** A missing limit or price is `None`. A remote row
with a missing or zero price has an *unknown* price: it is left out of
selection unless `allow_unknown_price=True`, in which case it is costed at
the highest price in the pool. The 9e9 sentinel goes away. Local rows cost
zero.

**Off-catalogue models.** A model string that matches no row can still be
passed to `send_prompt`. It is sent through LiteLLM as given, with unknown
metadata, a warning, and `cleared=False`, so strict mode blocks it. This
preserves today's reach for anything the catalogue does not cover.

**Cache and refresh.**

- Three layers, used in this order: a fresh copy in the user cache
  directory, the last good copy there, and a snapshot bundled in the package.
- With `catalogue_refresh="auto"` (the default), the first catalogue load in
  a process refreshes the cache if it is older than `catalogue_max_age`
  (24 hours). `"never"` uses only the cache and snapshot; an environment
  variable can set it. `python -m emmykit.llm refresh` refreshes on demand.
- A refresh uses a short timeout and a conditional request, validates the
  download before replacing anything (it parses, the expected hosts are
  present, the row count has not collapsed, required fields have the right
  types), writes atomically, and takes a file lock so concurrent processes
  do not all fetch. Any failure keeps the last good copy and logs one
  warning. A refresh never raises into a caller.
- The bundled snapshot holds the owner's three hosts and a few other common
  ones. `python -m emmykit.llm refresh --snapshot` regenerates it; doing so
  becomes a step in `RELEASING.md`. A host outside the snapshot works after
  one successful refresh.
- `describe_selection()` reports which layer was used and its age. Data
  older than 30 days logs a warning.

### 5.3 Scores

Skill is the one area where no free source is complete, so the design makes
gaps visible and cheap to fill.

- Each row gets `general_skill` and `code_skill`, each `float | None`, each
  with a provenance: `measured`, `inherited:<model>`, `override`, or none.
- **Scale.** A measured skill is the model's percentile rank among all models
  the same metric covers, from 0 to 1. Raw index values are never divided by
  100.
- **Precedence.** (1) The owner's overrides (`LLMConfig.model_scores` and
  `LLM_MODEL_SCORES_JSON`, as today). (2) Measured values from open data.
  (3) Inherited from the most recent earlier model of the same lab and
  family that has a score. (4) Unknown.
- **Open data, bundled and refreshed like the catalogue.**
  - *General:* Epoch AI's capability index, one scale across about 290
    models.
  - *Coding:* the coding benchmarks in models.dev's per-lab benchmark
    entries, joined exactly by `canonical_model_id`. Which benchmark names
    count as coding or general is a short data file.
  - Sources that key on display names are joined on normalized names, with a
    small alias file for misses. Unmatched models are reported, never
    guessed.
- **Optional overlay, a later stage:** Artificial Analysis with the user's
  own key, for the intelligence index, speed and time to first token.
- `python -m emmykit.llm show` prints every candidate with host, lab,
  cleared, price, limits, both skills and their provenance, speed and its
  provenance. `check` exits non-zero when something needs attention (for
  example a current flagship with no score).

**What counts as one metric.** A benchmark name together with its version
and variant. Scores are never pooled across versions: the same name on two
versions is two metrics. A metric is used only when it covers enough models
to rank against (the spike proposes the minimum).

**The scores work starts with a spike**, run on downloaded data with no
product code. It delivers, for the owner's three hosts: how many chat models
each candidate source covers and joins; a proposed rule for each skill that
obeys the metric definition above; and the ranking that rule produces.
**The owner reviews that ranking before it is wired in.** That review, not
an automated ordering test, is what accepts the rule: no data says which
tier of a lab's models ought to rank higher, and a hand-written ordering
would be a table to maintain.

Automated tests cover what needs no judgement: values lie in 0 to 1,
provenance is always set, unknown stays unknown, inheritance picks the most
recent earlier scored model of the same lab and family, and versions are not
pooled. The reviewed ranking for the bundled snapshot is stored as a
generated fixture, so a later code change that reorders it fails a test.

### 5.4 Policy: `cleared`

**Call: both the lab and the host are checked, from an explicit allowlist.**
models.dev shows other labs' models served from an allowed host, so a host
list alone is not enough.

One TOML policy file is in force: the packaged default, or the user's file
(`LLMConfig.policy_path` or an environment variable), which replaces it
entirely. Which file is in force is logged once. It holds:

- `cleared_hosts` and `cleared_labs`: the allowlists.
- `denied_labs` and `denied_name_patterns`: a tripwire, seeded from the lab
  list and name prefixes in `model_registry.py`.
- `overrides`: per-row `true` or `false`.

**Rule.** A row is cleared when its host is in `cleared_hosts`, its lab is
known and in `cleared_labs`, and nothing in the tripwire matches its lab,
id, name or family. An override wins, except that an override of `true` on
a row the tripwire matches is a conflict.

**Finding the lab.** From `canonical_model_id` when present. Otherwise from
the row's family, using a family-to-lab map, when that map gives exactly one
lab. Otherwise the lab is unknown and the row is not cleared.

The family-to-lab map is built from **every** host in the full models.dev
file, at refresh and at snapshot time, and stored beside the rows in both
the cache and the bundled snapshot. The cleared set therefore does not
depend on which keys happen to be set or which cache layer is in use. Built
that way, all 60 current chat rows of the owner's three hosts resolve; built
from those three hosts alone, 8 would not.

**Call: a local model's lab comes only from an explicit declaration.** Each
local endpoint's configuration maps served model ids to labs. A served id
with no declaration has an unknown lab and is not cleared. The served id is
not parsed for an organisation, because for local files that prefix is
usually a repackager or absent. The tripwire still applies to a declared
row: a declared, allowlisted lab on an id that matches a denied pattern is a
conflict. So on a strict machine the offline fallback works for exactly the
local models the owner has declared, and for nothing else the server
happens to serve.

**Strict mode** is `only_cleared_models=True`, which already defaults to
`IS_NASA_COMPUTER` and can be forced on anywhere.

- Uncleared rows are dropped when the catalogue loads. They never become
  candidates and never appear in `describe_selection()`. The number dropped
  is logged.
- A tripwire conflict (an allowlisted lab whose row matches a denied
  pattern, or a conflicting override) raises `PolicyConflictError` naming
  the row, and nothing is sent until the policy is fixed.
- The check is repeated immediately before every send, so a bug upstream
  cannot leak a model.

Outside strict mode, uncleared rows stay available, flagged, and a conflict
is a warning.

`check` lists every lab seen in the catalogue that is in neither the
allowlist nor the denied list, so the owner can classify it. Until then it
is simply not cleared.

**The owner reviews the initial policy file** before stage 1 ships. The
proposed starting content is today's behaviour: hosts `openai`, `anthropic`,
`mistral` and local; labs `openai`, `anthropic`, `mistral`, `google`,
`meta`, `microsoft`, `ibm`, `bigcode`; the denied list from
`model_registry.py`.

### 5.5 Selection

The strategy interface does not change: `StrategyFn`, the seven enum
strategies, `multi_objective`, and `register_strategy`.

- `ModelInfo.code_skill` and `general_skill` become `float | None`.
  `ModelInfo` gains `host`, `lab`, `max_output_tokens` and `release_date`.
- In the "skill, then price" strategies an unknown skill sorts after every
  known one.
- In `multi_objective` an unknown skill takes the pool's median, and skills
  are scaled within the pool so the weights keep their meaning. Unknown
  speed and time to first token keep today's penalty.
- The ranked list that failover needs comes from applying the strategy
  repeatedly with earlier winners removed, so custom strategies work
  unchanged.

### 5.6 Limiter

> **Changed on 2026-12-26, approved by the owner.** The stage 4 plan
> (`docs/superpowers/plans/2026-12-26-llm-limiter.md`, "Changes from the
> approved design") departs from this section in five points: a learned limit
> belongs to one model; a reply is reserved for with the model's longest recent
> one, if that is shorter than `max_tokens`; the delay that a refusal names is
> not shared between programs; speed includes the time to the first token; and
> with `rate_throttle=False` nothing is learned. Where the two differ, the plan
> holds. Since 2026-12-28 a Claude model's learned limit also counts other models
> of its family; see `PROGRESS.md`, "Cross-cutting decisions".

The SQLite sliding-window throttle carries over: same default file,
headroom, oversized-request handling, and fail-open on store errors. The
schema gains tables; an existing database keeps working.

- **Limits** come, in order, from `LLMConfig` overrides, from values learned
  from response headers, and from today's default constants until something
  is learned. Local endpoints are unlimited.
- **Learning.** The transport returns the rate-limit headers of each
  response and each 429. A small per-host parser turns them into limits and
  a retry delay, stored per host and model. A host with no parser simply
  does not learn.
- **Reconciliation.** After a success the reserved token counts are replaced
  with the actual usage. A request that never reached the provider releases
  its reservation.
- **Observations.** Each call's latency and token counts are stored. A
  model's `speed` is the median observed output rate over recent calls, with
  provenance `observed`. Time to first token is not measured.

### 5.7 Transport

> **Changed on 2026-12-26, approved by the owner.** The stage 3 plan
> (`docs/superpowers/plans/2026-12-26-llm-transport-and-client.md`, "Changes
> from the approved design") departs from this section, 5.2, 5.4 and 5.8 in six
> points, among them: local servers are called with the standard library, not
> through LiteLLM, and strict mode sends to a provider's own address. Where the
> two differ, the plan holds.

A transport sends one request to one host through one library. It reports
whether it can handle a row and whether credentials are present, counts
tokens if it can, and completes a request.

- **Result:** text, the host and model that answered, token usage,
  rate-limit headers, latency.
- **Errors** are typed: rate limited (with retry delay), authentication
  failed, model unavailable, context too long, transient (timeouts,
  connection, 5xx, overloaded), request rejected, transport not installed.
  They are classified from exception classes and status codes. Message text
  is consulted only where a provider gives nothing else, and each such case
  is documented and tested.
- **LiteLLM adapter (default).** It wraps `litellm.completion`, asks LiteLLM
  to drop parameters a model does not accept, and turns LiteLLM's own
  retries off so the client is the only place that retries. It never uses
  `Router`.
- **Naming.** The call string comes from the cost-map join. Where the host's
  name differs between models.dev and LiteLLM, a small mapping table says
  so. A host LiteLLM does not know but models.dev marks OpenAI-compatible is
  called through LiteLLM's generic OpenAI-compatible route with the base URL
  from models.dev.
- **Local servers** (llama.cpp server, vLLM) are OpenAI-compatible endpoints
  listed in `LLMConfig.local_endpoints`, each a name, a base URL and a
  mapping from served model ids to labs (5.4).
- **Later:** a standard-library OpenAI-style adapter and an Anthropic
  adapter. `LLMConfig.transports` orders them; the default prefers LiteLLM
  and falls back to a native adapter when LiteLLM is missing or cannot
  handle the row.

### 5.8 Client and failover

`LLMs` stays the facade with its current methods and properties.

**New:** `complete(...)` returns a `Completion`: text, the model and host
that answered, usage, estimated cost, and the list of attempts with the kind
of each failure. `send_prompt(...)` keeps its signature and returns
`complete(...).text`.

**Failover.** Candidates are the requested model followed by the ranking
under the current strategy, up to `max_failover_candidates` (default 6,
matching today's one plus five). For each, skipping any that is cooling
down:

- throttle, then call, retrying up to `retries_per_model` times on rate
  limits (waiting the provider's stated delay, capped) and transient errors
  (backoff);
- on rate limit after retries, cool the host and model down for the stated
  delay;
- on transient failure after retries, cool the model down briefly, and the
  host too if the failure was at connection level;
- on authentication failure, cool the host down for longer;
- on model unavailable or request rejected, drop the model for the session;
- on context too long, move to the next candidate without retrying.

If every candidate fails, raise an error that is a `RuntimeError`, as today,
carrying the attempts.

Cooldowns expire by time and are per process. Success no longer clears them
all at once.

**Offline.** As today, no internet means local candidates only. The check
also reruns when every remote candidate in a failover fails at connection
level, so an outage in mid-session reaches the local model.

Before each send, the context clamp runs as today (also respecting the
model's output limit) and strict mode re-checks the policy.

### 5.9 Tokens

Counting uses the transport's counter when it has one, then `tiktoken` for
OpenAI-family models if installed, then the existing heuristic. The Ollama
tokenizer call goes away.

### 5.10 Public API and compatibility

- Kept: `LLMs`, `LLMConfig`, `ModelInfo`, `SelectionContext`,
  `SelectionStrategy`, `StrategyFn`, and every current `LLMs` method.
- `LLMs.model_info` becomes a read-only view in the old shape, built from
  the catalogue. Code that mutates it breaks.
- `LLMConfig` loses `ollama_base_url`. `vllm_base_url` stays as a shorthand
  for one local endpoint. It gains `local_endpoints`, `hosts`,
  `catalogue_refresh`, `catalogue_max_age`, `cache_dir`, `policy_path`,
  `allow_unknown_price`, rate-limit overrides, `transports`, and the retry
  and cooldown settings.
- `ModelInfo.name` uses canonical names (5.2). `ModelInfo.provider` remains
  the host's display name, so `provider_filter=["Anthropic"]` keeps working.
- The work is released as 0.8.0 with the breaking changes listed.

### 5.11 What happens to `model_registry/`

- **Carried into the package:** the command-line skeleton; the cache,
  staleness and daily-budget logic; the LiteLLM extraction; the denied-lab
  list as the tripwire's seed.
- **Rewritten:** the Artificial Analysis fetch, for the new endpoint, as the
  optional overlay.
- **Not carried:** the fuzzy name matcher, the single merged file, the
  default-filled fields, the `univ_defs` fallback helpers, the March JSON as
  data.
- The untracked directory itself is not touched. When stage 1 lands, the
  owner is asked whether to remove it.

How the owner's notes in `model_registry/notes.txt` are answered:

| Note | Answer in this design |
|---|---|
| Leave uncleared models out entirely on work machines; option to force | Strict mode, 5.4 |
| Rigorous check; refuse to continue if the list needs updating | Tripwire and `PolicyConflictError`; `check` lists unclassified labs |
| Let the user name the providers to store | `cleared_hosts` and `LLMConfig.hosts` |
| Only providers with keys in the environment | Active hosts, 5.2 |
| Would a manual edit be overwritten? | Generated files are never hand-edited; override files are never machine-written |
| Remove the fallbacks | The `univ_defs` fallback helpers are not carried over |
| Release date; how a new model shows up | `release_date` on every row; a new model appears when models.dev lists it and inherits its family's score |
| 217 zero prices | Unknown is not zero, 5.2 |
| Highest skill is the 0.5 default; double counting of regional copies | No defaults; percentile scale; rows are per host and only active hosts load |
| JSON alignment | `show` prints an aligned table; cache files are not meant for reading |
| No local entries; Hugging Face leaderboard | Local models come from the server; that leaderboard was retired in 2025 |
| Filter drops image models and others | Rows keep their `type`; the chat filter is one function |

### 5.12 Stages

Each stage ends with a working module and a green suite on `main`.

0. **Move** `llm.py` into a package with no change in behaviour. The scores
   spike (5.3) runs alongside, since it needs only downloaded data, so the
   owner's review of the ranking happens early.
1. **Catalogue and policy.** Candidates come from the catalogue; the hand
   table, its references and the Ollama code are deleted; local endpoints,
   canonical names, the cache, the bundled snapshot and the CLI arrive.
   *Owner reviews the policy file.*
2. **Scores.** Implementation of the rule the owner accepted.
3. **Transport seam and client.** Typed errors, the LiteLLM adapter, the
   failover rewrite, `complete()`.
4. **Limiter.** Learned limits, reconciliation, observed speed.
5. **Optional, independent of each other:** the standard-library
   OpenAI-style adapter; the Anthropic adapter; the Artificial Analysis
   overlay.

**Call: stages 1 and 2 are released together**, as 0.8.0. Between them every
skill is unknown, so the skill-based strategies would fall back to price
alone and pick the cheapest small model. The hand table's values cannot
bridge the gap: of its 23 remote models, 19 are absent from models.dev and
the other 4 are deprecated. Stages 3 and 4 can each be released on their
own.

### 5.13 Testing

- The default suite uses no network and no keys: a trimmed models.dev sample
  (including a host that serves another lab's model), a scripted fake
  transport, a fake clock and a temporary SQLite file.
- The 16 existing behaviour tests are ported to the seams and stop patching
  private methods.
- Policy: in strict mode no uncleared row survives, across the bundled
  snapshot and a set of adversarial rows; conflicts raise.
- Refresh: a malformed or collapsed download is rejected and the last good
  copy is kept.
- The LiteLLM adapter has contract tests that run against whichever LiteLLM
  is installed and skip without it.
- A live smoke script, outside the suite, makes one tiny call per active
  host and records what the suite cannot know offline: the rate-limit header
  names and values, the shape of each error class, and whether LiteLLM's
  retry switch and parameter dropping behave as assumed.

**Owner: the owner makes the live calls.** The build environment has no
provider keys and none will enter it. The owner runs the smoke script on
their own machine at the start of stages 3 and 4. It writes a fixtures file
with no keys and no prompt text beyond a fixed "ping", which they hand back.
Tests are then written against those recorded fixtures.

## 6. Left to the builder

Module and file names; internal dataclass fields; cache file formats; exact
timeouts, backoff and cooldown constants; CLI output layout; the header
parsers (to be verified against live responses); the benchmark-category list
(through the stage 2 spike); the host-to-LiteLLM mapping; which hosts beyond
the owner's three go in the snapshot; whether LiteLLM's per-call parameter
dropping and retry switch behave as assumed across versions.

## 7. Risks

- **Skill coverage is partial** (29 of 86 rows have benchmark entries in
  models.dev today). Mitigated by inheritance, overrides, the coverage
  report and the owner's review; not eliminated.
- **models.dev is one upstream.** Mitigated by validation, the last good
  copy, the snapshot, and LiteLLM's map as a second source for price and
  limits.
- **Canonical names break callers** that compare bare ids.
- **LiteLLM versions vary widely.** The adapter keeps to stable functions
  and has contract tests.
- **Artificial Analysis terms** restrict using its data for model selection
  in third-party products. The overlay is optional, off by default, and uses
  only the user's own key; whether to enable it is the owner's judgement.
