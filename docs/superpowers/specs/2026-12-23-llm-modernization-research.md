# LLM module modernization — research notes

Date: 2026-12-23. Status: **research only**. No approach has been chosen and
nothing here is a design decision.

Provenance marks: **[V]** checked directly in this repo or by a live request
on 2026-12-23; **[R]** reported by a web-research pass with the source given,
not independently re-checked.

## 1. The goal, in the owner's words

From the original question (old conversation, early 2026): make LLM API calls
reliable — retry one model a few times, then try other models, then, if the
internet is down, fall back to a local model — without a large hand-maintained
model database, and without giving up any existing functionality. Today's
framing: a robust, flexible system that minimizes technical debt and manual
updating.

## 2. What exists today

### `src/emmykit/llm.py` [V]

- 2,156 lines: `LLMs`, `LLMConfig`, `ModelInfo`, `SelectionContext`,
  `SelectionStrategy`, `StrategyFn`, all exported from `emmykit`. 16 tests.
- `LLMs.model_info` is a hand-maintained table of 32 models: 10 OpenAI,
  9 Anthropic, 5 Mistral, 9 local Ollama (2 uncleared). Every entry has
  `code_skill`; 13 have `general_skill`; 4 have `TTFT`/`speed`; 13 have
  non-default rate limits. 62 hand-collected source references back it.
- Prices are not in the table. They are read at run time from LiteLLM
  (`get_model_info`, then `model_cost`); an unknown price becomes 9e9.
- Availability: `_provider_env` knows three providers. Any other remote
  provider counts as available with no key check. The "probe"
  (`litellm.get_model_info`) is a local lookup, not a credential check.
- Selection: eight strategies including a weighted `multi_objective` scorer,
  plus `register_strategy` for custom ones.
- Failover: on an error, ban the model (and the provider if the error text
  looks provider-wide), re-run selection, up to 5 attempts; bans clear on the
  first success. Errors are classified by substrings of `str(exc)`.
- Throttle: a cross-process SQLite sliding 60 s window for RPM and TPM
  (in / out / sum) with headroom. It reserves estimated tokens and never
  reconciles with actual usage. The limits are table values, mostly one
  default (50 RPM, 30k in, 8k out).
- Offline: `is_internet_available()` false forces `only_local_models=True`.
- `send_prompt(prompt, system_message, model, temperature, max_tokens) -> str`
  is synchronous and text-only. After a failover the caller is not told which
  model answered.

### `model_registry/` (untracked work in progress) [V]

- `model_registry.py` merges the Artificial Analysis (AA) API with
  `litellm.model_cost` into `model_registry.json`. It imports `univ_defs`
  (emmykit's old name) for JSON helpers and has no tests.
- The JSON was generated 2026-03-11: 1,593 models; 424 with AA data; 1,301
  with a LiteLLM key; only 132 with both.
- Of the 50 best AA models by general skill, 14 matched a LiteLLM entry; 37
  carry the default 8,192-token context and no callable name.
- Skill is the AA index divided by 100. Measured values top out at 0.57
  (median about 0.16), while unknown models get the default 0.5, so about
  1,200 unmeasured entries outrank nearly every measured one.
- 217 entries have `price_input` 0.0 (141 from AA, 76 LiteLLM-only).
- `cleared` is a denylist of Chinese providers and name prefixes; anything
  unrecognized is cleared (fail-open). 382 entries are uncleared.
- Keys are bare model names with the provider prefix stripped, so the host is
  lost, and among prefixed duplicates the first one wins.
- Generated values and hand edits share one file (existing `cleared`, `local`,
  `parameters`, `rate_limit` are preserved; orphans are kept forever).
- No local entries. All rate limits are the default.
- **It can no longer refresh AA data**: the endpoint it calls was retired
  (section 3).

## 3. Data sources, state on 2026-12-23

| Source | Gives | Terms | Notes |
|---|---|---|---|
| models.dev | host → models: API ids, env var names, context/output limits, prices, release date, `canonical_model_id` (originating lab), open-weights flag | MIT | 330 hosts, 10,775 rows, 7.4 MB `api.json` [V]. Lab-level `models.json` adds benchmark entries for about 300 models [R]. No speed, TTFT or parameter counts. |
| LiteLLM cost map | price, context, max output, `supports_*`, `deprecation_date` | MIT | 7,759 entries on `main` [R]; the installed 1.73.6 bundles 1,140 [V]. `rpm`/`tpm` on only about 100 entries. |
| Artificial Analysis free API | intelligence index, price, mean speed and TTFT, release date | Attribution required; redistribution and merged datasets for third parties forbidden (Data Platform Terms §2.4, §2.5) [R] | Legacy `/api/v2/data/llms/models` returns 410 since 2026-11-04 [V]. Replacement: `/api/v2/language/models/free`, `x-api-key`, paginated, 100 requests / 24 h. **Coding index is always null.** Speed moved to `performance_v3.mean_*`. Context window, parameters and open-weights are Pro-only. Usable only with each user's own key and a local cache. |
| OpenRouter models API | price, context, AA intelligence index for about 230 models; per-host uptime, and latency/throughput with a key | No open data licence; bundling not authorised [R] | Readable without a key. |
| Epoch AI Benchmarking Hub | general capability index (292 models), per-benchmark CSVs incl. coding, parameter counts | CC BY 4.0 [R] | One ZIP download. Model names need mapping. |
| Arena (ex-LMArena) dataset | text / coding / webdev ratings | CC BY 4.0 [R] | Display names need fuzzy mapping to API ids. |
| LiveBench | coding, reasoning and other columns | CC BY 4.0 [R] | No stable "latest" URL. |
| Ollama local API | installed models; `/api/show` gives exact parameter count, context length, quantization, capabilities | MIT [R] | Removes the need for hand-written local entries. |
| Provider list-models endpoints | Anthropic, Mistral, Gemini return context limits; OpenAI returns none | — [R] | Needs each provider's key. |

Retired or unsuitable [R]: Hugging Face Open LLM Leaderboard (retired
2025-03), Aider polyglot (stale since 2025-10), SWE-bench site data
(CC BY-NC).

Research sources: https://artificialanalysis.ai/data-api/migrate-v2-data,
https://artificialanalysis.ai/api/v2/openapi,
https://artificialanalysiscdn.com/legal/ProDataPlatformTerms.pdf,
https://github.com/anomalyco/models.dev, https://models.dev/api.json,
https://epoch.ai/benchmarks/use-this-data,
https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset,
https://github.com/ollama/ollama/blob/main/docs/api.md.

### Creator versus host [V]

models.dev lists DeepSeek and Zhipu models under Mistral's own API
(`deepseek-v4-1-flash-1017`, `zai-glm-5-4`; `canonical_model_id` names the
originating lab). An allowlist of providers therefore does not by itself keep
uncleared models out; the originating lab has to be checked as well.

## 4. Libraries, state on 2026-12-23

### LiteLLM

- Installed here: 1.73.6 (mid-2025) [V]. conda-forge has no linux-aarch64
  build after 1.91.3 [R]; newer releases are platform-specific.
- Since 1.92.0 (2026-07) the PyPI package ships a compiled Rust core in wheels
  of about 50 MB; since 1.110.0 `Router` is a facade over it [R].
- The PyPI package was compromised twice in 2026 with credential stealers:
  1.82.7 / 1.82.8 on 2026-03-24 and 1.107.0 on 2026-10-21 [R]
  (https://docs.litellm.ai/blog/security-update-march-2026,
  https://docs.litellm.ai/blog/security-incident-oct-21-2026).
- `Router` offers fallbacks, retries, cooldowns and context-window fallbacks
  [V in 1.73.6]. Its rate-limit state is in-memory or Redis only — nothing
  shared across processes without a server [R]. Its routing strategies
  optimise one criterion within a model group [R]. Its auto-routers classify
  prompt complexity into hand-declared tiers; none reads benchmark data [R].
- Present in 1.73.6 [V]: `validate_environment(model)` (reports missing env
  keys for any provider), `get_valid_models`, `get_model_info`,
  `register_model`, `token_counter`.
- `import litellm` fetches the cost map from GitHub; in 1.73.6 that happens at
  import [V]. `LITELLM_LOCAL_MODEL_COST_MAP=True` uses the bundled copy.

### Alternatives [R]

- Pydantic AI `FallbackModel`: MIT, very active; cross-provider fallback and
  retries; in-process concurrency limit only.
- any-llm (Mozilla): Apache-2.0, very active; thin SDK wrapper; no failover in
  the SDK.
- LangChain `.with_fallbacks()`: fallback and retry; model profiles come from
  models.dev.
- OpenRouter: hosted fallback array and provider routing.
- Dormant or gone: RouteLLM (2024), TensorZero (archived 2026-06), Helicone
  gateway (maintenance), Portkey (acquired).
- **No library found** does weighted multi-criteria model selection from a
  maintained metadata database, and none does serverless cross-process TPM
  limiting (pyrate-limiter's SQLite bucket covers request counts only).

## 5. What this implies (analysis, not decisions)

1. The hand table and the merged JSON both make the database the *source* of
   candidates. The reachable set at run time is small: models on hosts the
   user has keys for, plus installed local models. Discovering that set and
   then enriching it removes most of the database problem.
2. models.dev covers identity, host, env keys, limits, price, dates and the
   originating lab under MIT. It is the open database the original question
   asked for — for everything except skill and speed.
3. Skill needs a new source: AA no longer publishes a coding index and its
   data may not be bundled. Openly licensed candidates are Epoch AI, Arena
   and the benchmark entries in models.dev.
4. Rate limits are per account and exist in no database. They can be learned
   from provider response headers and 429s and stored beside the throttle log.
5. `cleared` is policy, not data. It is the one part that must stay
   hand-maintained; it should be small, separate from generated data, and
   fail-closed (unknown means not cleared), checking both lab and host.
6. The weighted selector and the cross-process SQLite throttle have no
   off-the-shelf replacement. Failover does, but it is tightly coupled to
   selection ("next best under the same strategy").
7. Leaning harder on LiteLLM's `Router`, as the old conversation suggested,
   looks worse now than it did then (compiled core, two compromises, no
   cross-process limits, lagging conda-forge builds on aarch64).

## 6. Follow-up checks after the owner's first answers [V]

The owner calls OpenAI, Anthropic and Mistral directly, wants a local
llama.cpp server or vLLM later, no longer wants Ollama, and hopes to add
more endpoints soon.

- **Joining models.dev to LiteLLM is exact for the three providers.** Matching
  models.dev text-model ids against the current LiteLLM cost map by provider
  and id: OpenAI 37 of 37, Anthropic 18 of 18, Mistral 24 of 25 (the miss is
  an audio model). Models released two days earlier were already in both.
  No fuzzy matching is needed, unlike the AA-slug matching in
  `model_registry.py`.
- **Most hosts are OpenAI-compatible.** models.dev declares 289 of its 330
  hosts as OpenAI-compatible with a base URL (`npm` =
  `@ai-sdk/openai-compatible`, `api` set).
- **Host names differ between the two sources.** Only 41 of 330 models.dev
  host ids equal a LiteLLM provider name, so calling through LiteLLM needs a
  small host-to-prefix mapping beyond the direct providers.
- **Benchmark coverage in models.dev is partial**: 29 of the 86 rows for the
  three providers carry scores, about 40% of rows have no
  `canonical_model_id`, and week-old models have none.
- **Selection is narrower than transport today.** Any LiteLLM model string
  can be *sent*, but only the 32 hand-written models can be *selected*, and
  adding a provider means writing table entries and an env-var line.

Consequence for the approaches: keeping LiteLLM as a transport behind a seam
loses no reach, while a catalogue-driven candidate list widens what can be
selected. A native OpenAI-style adapter is then a second path, not a
replacement.

## 7. Open questions for the owner

1. Answered 2026-12-23: see section 6.
2. Is `cleared` about the originating lab, the host, or both?
3. How much may the public API (`LLMs`, `LLMConfig`, `send_prompt`) change?
4. Which approach: replace the table only, or a small core with seams that
   keeps LiteLLM as the default transport?
