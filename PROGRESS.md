# PROGRESS

Read this first in every session (see `AGENTS.md`).

## Current work

**Modernizing the LLM module** — started 2026-12-23. Stages 0, 1 and 2 of the
design (the package move; the catalogue and the cleared policy; skills from
open benchmark data) were merged into `main` on 2026-12-26 (pull request #1).
They were released as 0.8.0 the same day. Stage 3 (transport and client) was
merged on 2026-12-26 (pull request #3) and released as 0.9.0. Stage 4 (limiter)
was merged on 2026-12-27 (pull request #4) and released as 0.10.0.

- Research notes: `docs/superpowers/specs/2026-12-23-llm-modernization-research.md`
- Design doc: `docs/superpowers/specs/2026-12-23-llm-modernization-design.md`
  — **approved by the owner on 2026-12-24**.
- Plan for stages 0 and 1 and the scores spike, all 15 tasks done:
  `docs/superpowers/plans/2026-12-24-llm-catalogue-and-policy.md`.
- Plan for stage 2 (scores), all 8 tasks done:
  `docs/superpowers/plans/2026-12-24-llm-scores.md`.
- Each plan's last section lists every ruling made while it was carried out.
- Scores spike report, with the rule the owner accepted:
  `docs/superpowers/specs/2026-12-24-llm-scores-spike.md`.
- Stage 5 (optional extras) is shelved; see Cross-cutting decisions.
- Live check: `scripts/llm_live_check.py`. The owner ran it on their own
  machine on 2026-12-26 (LiteLLM 1.114.2, Python 3.14) with a key for each
  of the three providers. Claude Haiku 4.5 and 5.5, `gpt-6-luna`,
  `gpt-6.1-sol` and `ministral-3b-2512` all answered through `LLMs`. The
  results are in the untracked `llm_live_fixtures.json` (Anthropic),
  `llm_live_openai.json` and `llm_live_mistral.json`. They hold no key, id,
  prompt or reply, but they do show the accounts' rate limits, so do not
  commit them as they are; take the shapes from them.
- **Live check of stage 3 (owner, 2026-12-26):** the finished code of the branch,
  on the owner's own machine, with a key for each of OpenAI, Anthropic and
  Mistral and LiteLLM 1.114.2. The five models named above answered through
  `complete()`, each as asked. With a wrong key for one provider the next one
  answered, for each of the three, in 0.7 to 1.6 s; the refusal was seen as
  "account refused" each time. The other requests were answered or refused as in
  the first run. Not seen: a real rate limit, an outage, a local server. The
  results are in the untracked `llm_live_stage3.json`; the same care applies.
- **Live check of stage 4 (owner, 2026-12-27):** the finished code of the branch,
  on the owner's own machine, with a key for each of OpenAI, Anthropic and
  Mistral and LiteLLM 1.114.2. For each of the five models the limits were learned
  from the first reply: requests a minute for all, tokens in and out apart for
  Anthropic, and their sum for OpenAI and Mistral. Each time the rate log then
  held the tokens that the reply used. A speed was measured for the cheapest model
  of each provider. All other requests, those with a wrong key included, ended as
  in the run of stage 3. Not seen: a real rate limit, an outage, a local server.
  The results are in the untracked `llm_live_stage4.json`; the same care applies.
- **Live check of Google (owner, 2027-01-01):** the code of 0.13.0, on the owner's
  own machine, with LiteLLM 1.114.2, keys for Google and Mistral, and a temporary
  policy file that adds `google` to `cleared_hosts` (the bundled policy then left
  every model of Google's API out). `gemini-3.5-flash-lite` answered through `complete()`,
  its tokens were counted in the rate log and a speed was measured. With a wrong key
  for Google, Mistral answered, and the other way round, in 0.8 to 1.0 s; both
  refusals were seen as "account refused". A first run asked `gemini-2.5-flash-lite`,
  which Google has closed to new users: each request was refused with a 404, seen as
  "model unavailable". Not seen: a real rate limit, the Gemini 4 models, a long
  prompt. The results are in the git-ignored `llm_live_google.json` and
  `llm_live_google2.json`; the same care applies.
- **Live check of Google's pinned address (owner, 2027-01-01):** the code of the branch
  `feat/pin-google-address`, in the same surroundings. `gemini-3.5-flash-lite` answered
  through `LLMs` at `/v1beta`: its tokens were counted, a speed was measured, and
  failover with a wrong key worked from Google to Mistral and back. The requests that
  the script sends without `LLMs` still went to `/v1alpha`. Not seen: as above. The
  results are in the git-ignored `llm_live_google3.json`; the same care applies.
- Inputs: `src/emmykit/llm/`; `old_conversation/` (untracked, the owner's
  material — read, do not commit or edit without being asked).
- Plan for stage 3 (transport and client), approved by the owner on
  2026-12-26, all 10 tasks done:
  `docs/superpowers/plans/2026-12-26-llm-transport-and-client.md`. The execution ledger
  is the git-ignored
  `.superpowers/sdd/2026-12-26-llm-transport-and-client/progress.md`.
- Plan for stage 4 (limiter), approved by the owner on 2026-12-26, all 8 tasks
  done: `docs/superpowers/plans/2026-12-26-llm-limiter.md`. Its working notes are
  in the git-ignored `.superpowers/sdd/2026-12-26-llm-limiter/progress.md`.
- **Next action:** none. Stages 0 to 4 are released, and stage 5 is shelved.

**Logging fixes** — approved by the owner on 2026-12-27, merged the same day (pull
request #5) and released as 0.11.0. The changelog lists them. Nothing is open.

**Three deferred items** (the owner's "Do 6,11,12", 2026-12-28): `python -m emmykit`,
a suggestion for a mistyped model name, and shared limits of Claude models. Merged
the same day (pull request #6) and released as 0.12.0. Nothing is open.

**Hygiene audit** — whole repo, 2026-12-29, audit only: no code was changed.
What it kept and what it left open is in `docs/hygiene-notes.md`, under "Pass
of 2026-12-29". Its safe fixes were made on 2026-12-29 and 30 on the branch
`refactor/hygiene-2026-12-29` (behavior-preserving) and merged on 2026-12-30
(pull request #7). The possible bugs are all fixed since: in pull requests #8 to
#16, merged. What the owner decided on 2027-01-01 is done in #17 and #18, merged,
which also settle the last entries of the notes. Nothing is open there. All of it is
in 0.13.0; CHANGELOG.md lists what changed.

**Google's API** — tried live and cleared on 2027-01-01, merged the same day (pull
request #19) and released as 0.14.0. Then Google's address was pinned in strict mode,
and two messages about the policy made clearer: tried live on 2027-01-01, see above, and
merged (pull request #20).

**Before the next release** — on the branch `fix/long-prompt-prices`: the prices of long
prompts count (catalogue format 3), Google's research agents are not chat models, and
the live check asks Google by default. Next action: merge it, and release it all as
0.15.0 when the owner wants to.

## Deferred items

- **Logging, left as it is (Claude's recommendation, 2026-12-27; the owner
  approved the fixes without these two):** `configure_logging` removes the root
  handlers that the caller had set up, without closing them; and if `my_diff` or the tree view is the first emmykit call in a program
  without logging set up, later messages have no time or level, because
  `fallback_logging_config(rawlog=True)` sets the format for the whole program.

- `pixi.lock` covers `linux-aarch64` only. The other three platforms need a
  `pixi install` on the macOS host.
- The git pre-commit hook is not installed. Installing it from the container
  would write a container-only Python path into the bind-mounted repo.
- `pyproject.toml` has no ruff or mypy configuration. `pixi run lint` reports
  about 600 findings and `pixi run format` would rewrite 68 files. Neither
  has been applied.
- Tokens for a local model are only estimated, by counting words and
  punctuation. A better count (the server's own tokenize endpoint) was left
  out of stage 3.
- From design section 5.2, left out of stage 3: filling a missing limit or
  price from LiteLLM's cost map and reading its `deprecation_date`; asking the
  transport whether a host's credentials are present. So a host counts as
  usable when any one of its credential variables is set, which is wrong for a
  host that needs several.

Deferred by the catalogue and policy plan (stages 0 and 1) and its reviews:

- llama.cpp's `/props` answer (`default_generation_settings.n_ctx`) is taken
  from its documentation and has not been checked against a live server.
  If the shape differs, a llama.cpp model's context is unknown and prompts
  are not shortened to fit. Stage 3 did not check it; do so with the
  owner's local server.
- For the same smoke script: what each provider does when a temperature is
  sent to a model that models.dev marks as not accepting one. emmykit now
  leaves the temperature out for those models (25 of the 60 current ones).
- A catalogue download whose server sends its headers very slowly can hold
  a caller past the 60 s limit. Decided: no watchdog thread. A failed
  refresh is not retried for an hour, which bounds the wait.
- An unknown parameter count is still the sentinel 9E99, so `SMALLEST`
  among models of unknown size picks arbitrarily. Older than this work, and
  the one place where "unknown is never a default" was not applied.
- Strict mode with `only_local_models=True`, no cache and a policy override
  on a host outside the snapshot raises `PolicyConflictError`. It fails
  closed and the message gives the remedy (`python -m emmykit.llm refresh`).
- The denied name patterns are a tripwire and can be spelled around:
  `yi:34b`, `yi34b`, `deep-seek-r1` and a zero-width space inside a name
  all pass. The allowlists of hosts and labs are the gate.
- Small items to fold into the next edit of each file: the `required_hosts`
  docstring of `validate_catalogue_file`; a test and a docstring phrase for
  the separator folding in `load_policy`'s lab-in-both-lists check; skipping
  a host id that contains `/` in `parse_catalogue_file`; `LocalEndpoint` is
  not hashable.

What the providers answered in the live check (2026-12-26), for stages 3
and 4:

- Errors, as LiteLLM 1.114.2 raises them for Anthropic and OpenAI: a bad
  key is `AuthenticationError` 401; an unknown model `NotFoundError` 404; too
  many output tokens `BadRequestError` 400; a prompt that is too long
  `ContextWindowExceededError` 400, whose message gives both counts; a
  timeout `Timeout` 408, without headers. Anthropic's own error type is only
  in the message, as JSON; for OpenAI, `code`, `type` and `param` are
  sometimes set.
- **Mistral differs.** An unknown model and a prompt that is too long are both
  a plain `BadRequestError` 400, so the class does not tell them apart; the
  error's `type` and `code` do (`invalid_model`, 1500;
  `invalid_request_prompt_too_long`, 3059). `max_tokens` far beyond the
  model's limit is accepted. A bad key and a timeout are as above.
- Rate limits, Anthropic: `anthropic-ratelimit-` + `requests`, `tokens`,
  `input-tokens` or `output-tokens` + `-limit`, `-remaining` or `-reset`,
  where `reset` is an ISO time; on successes only. Every refusal carries
  `x-should-retry: false`.
- Rate limits, OpenAI: `x-ratelimit-` + `limit`, `remaining` or `reset` +
  `-requests` or `-tokens`, where `reset` is a duration such as `12ms` or
  `43.312s`; on successes and on some refusals. LiteLLM gives Anthropic's
  limits under these names too, but without `reset`.
- Rate limits, Mistral: `x-ratelimit-` + `limit` or `remaining` +
  `-req-minute` or `-tokens-minute`, and `x-ratelimit-tokens-query-cost`, on
  successes only. No reset time: the names say that the window is a minute.
- Google (2027-01-01), as LiteLLM 1.114.2 raises it: a bad key is
  `AuthenticationError` 401, though Google itself answers 400; an unknown model, and
  one closed to new users, are `NotFoundError` 404; a timeout is `Timeout` 408,
  without headers. `max_tokens` far beyond the model's limit is accepted.
- Rate limits, Google: none to learn. Its refusals carry no rate-limit header, and
  LiteLLM passes on no header at all of a success. So Google's models always keep the
  assumed limits, shared by all of them, unless `LLMConfig.rate_limits` names
  `google`.
- A prompt that OpenAI refuses for its length still counts against the token
  limit.
- OpenAI's context limit covers input and output together. `gpt-6-luna` is
  listed with 1,050,000 tokens but takes at most 922,000 of input, so a
  prompt between the two passes emmykit's own check and is then refused.
- `drop_params=True` made an Anthropic and an OpenAI model that refuse a
  temperature answer.
- Not seen: a real rate-limit error (429), and what OpenAI does with
  `max_tokens` on a current model (its documentation says that reasoning
  models reject it).

Found in the live check of Google (2027-01-01):

- The catalogue cannot tell that a provider has closed a model to new users, as
  Google has `gemini-2.5-flash-lite`, its cheapest. Such a model can be chosen first
  and costs a refused request before the next one is asked. An override of `false` in
  the policy file leaves it out, in cleared-only mode. Left as it is (owner,
  2027-01-01): "We can ignore it". An `LLMs` object asks such a model only once.

Found while writing the live check (2026-12-26), for stage 3:

- An Anthropic key scoped to a whole organization needs an
  `anthropic-workspace-id` header, which `LLMs` has no way to send. A key
  scoped to one workspace works without it.
- LiteLLM drops a temperature silently when told to, so a caller is warned
  only when the catalogue knows that the model refuses one.

Deferred by the scores plan (stage 2) and its reviews:

- Two Epoch names that normalize alike, where no known model has that name,
  cannot be settled in the rule file: the alias that would settle it is
  reported as matching no model, `check` exits 1 and the release suite
  fails. Not in today's data. Fix: report a collision only when a benchmark
  entry or a row has that name.
- Once the bundled Epoch snapshot is over 30 days old, a first run with no
  cache accepts a much smaller Epoch download. A minimum count that age
  never lifts would close it.
- A source URL with a tab or newline inside an excluded site's host is kept.
  None in the data; also test the parsed host.
- There is no way to dismiss `newer version available` if the owner
  declines a newer benchmark version: the release suite then fails until
  the rule or the code changes.
- models.dev's benchmark items carry a `metric` field that says what the
  number is; it is ignored. The two rule metrics hold only rate synonyms
  today.
- `check` has no notice that a rule metric has stopped being filled in. A
  line comparing the newest model the first rule metric scores with the
  newest current model of the same lab would give it without a flagship
  table.
- `refresh.py` is 900 lines; split it if stage 5's overlay adds a fourth
  document.
- Small test gaps: only one of the two scores documents absent at the
  `LLMs` level; asking for fewer rule metrics at the refresh level; a parent
  without a date; the dataset in the newer-version check.

Deferred by the transport plan (stage 3) and its reviews:

Limits that were accepted:

- Before a process's first Anthropic request, LiteLLM downloads a list of
  header names from GitHub. The download carries no key and no prompt; only an
  environment variable of LiteLLM stops it.
- A logger that a program puts into `litellm.callbacks` receives the prompts.
  Strict mode decides about models, not about what the program does itself.
- A redirect that a cleared provider's own server answers with is followed,
  with the prompt, to wherever it points.
- Failover asks at most `max_failover_candidates` models (6). If as many hosts
  are in trouble at once, a healthy remote host further down is not asked. A
  local model is, as the last place is kept for it if there are at least three,
  and a host that cannot be reached at all does not count.
- With default settings and `max_tokens=1000`, a call takes 160 s longer if one
  provider hangs, and 16 minutes if all three do, as six models hang. Without
  the internet and a local model it fails after 33 s, or 50 s if connecting
  times out. The worst case is about 72 minutes
  and 24 requests: every request takes almost its whole time and then fails in a
  way that may pass. What is not bounded: a remote answer that trickles, as
  `request_timeout` then limits each silence; and the throttle before the first
  request, if other programs keep filling its window.
- If other programs on the computer keep taking the room that the throttle leaves,
  a stand-in can wait for it for up to a minute (`rate_retry_max_wait`) and then
  not be asked. That takes no place, and the next model of the same provider starts
  with a fresh minute. So a call can spend a minute on each model of a busy provider
  before it asks a free one: 540 s at worst in a simulation, and 120 s in the median
  if the others win the room half the time.
- In strict mode, declared local servers that come up after `apply_config()` are
  loaded in one go. If one of them serves a model that contradicts its declared lab,
  such as `qwen-x` on a server declared as `meta`, none of them is used, and a call
  can fail although another server is up and could answer. It fails closed, and a
  warning names the cause. `apply_config()` refuses such a config outright.
- A declared local server that does not answer counts as a model that was asked,
  although nothing is sent to it. So if a program names a model of such a server
  first, and second a remote model that hung once, some calls fail although the
  remote model could be asked before its rest is over: 4 of 100 with
  `max_tokens=1000`, 14 with 4000. Each takes about 30 s, so a loop does not burn
  through its prompts.
- If the first of two named models fails with a 500 on every call, and the second
  hung once, calls fail until the second is back soon enough to be waited for. Each
  has sent a request, so it asks nobody before a rest is over. Of 100 prompts, 5 are
  lost with `max_tokens=1000`, and 14 with 4000.
- A call can fail without a request if its model has rested long enough and only the
  throttle is in the way. With the default `rate_retry_max_wait` this needs other
  programs on the computer that keep taking the room: it happened in none of 20,000
  simulated calls without them, and in 1.7 % if they took each free place half the
  time. The next call waits for the throttle for as long as the requested model needs,
  unless that model is itself left alone. If it is, or with a `rate_retry_max_wait` of
  0 or 10 s, several calls in a row can fail like this.
- A program whose only model hangs for good waits for a whole time-out on every call
  before the call fails, since a call that has nobody else to ask asks a model once
  although it rests for a time-out: 4.5 hours for 100 prompts with `max_tokens=1000`.
  A shorter `request_timeout` shortens that.
- The formula of `request_timeout` (60 s and 0.1 s for each token) is a
  judgement. It has not been measured against real providers.
- A program that starts offline keeps using local models when the internet is
  back, until `refresh_selection()`. Documented; as in 0.8.0.
- LiteLLM 1.73.6, which this environment has and the `llm` extra no longer
  allows, prints the first few characters of a reply in a pydantic warning.
- 0.8.0 and later versions that share a cache folder overwrite each other's
  catalogue file, because the format changed from 1 to 2. Programs that
  alternate download it each time. A file name with the format number would
  end that.
- Without LiteLLM, a remote model that stands in for a local one cools its
  host for 30 seconds, so asking for it by name in that time gives a
  `FailoverError` or another model, not `ImportError`.
- 0.8.0, as released, does not notice `litellm.model_fallbacks` or
  `litellm.model_alias_map`: a program that sets them can send a strict-mode
  prompt to another provider. This branch refuses both.

Gaps, none of them urgent:

- `litellm.num_retries`, if a program sets it, makes the first failing OpenAI
  request `1 + num_retries` requests (6 for `num_retries = 5`).
- Outside strict mode, the paid availability probe goes through a redirect made
  by a setting of `litellm`, such as `litellm.api_base`, without a warning
  first; a later real request warns.
- A refusal that repeats part of the prompt can still be classed by the
  prompt's words, for example as too long or as a model that does not exist, and
  a quoted "per minute" can make a used-up quota look temporary. Only the
  account phrases are told apart from a quote.
- `LITELLM_ANTHROPIC_DISABLE_URL_SUFFIX` breaks the pinned Anthropic address:
  every request gets a 404, which drops each Claude model for the session.
- On LiteLLM 1.73.6, a client that LiteLLM cached while
  `OPENAI_CUSTOM_HEADERS` was set keeps sending the header after the variable
  is gone.
- A reply whose content is a mapping is returned as its Python `repr`.
- `LocalEndpoint` accepts an odd `base_url` (`data:`, `ftp:`, a port over
  65535), and a password in the address reaches the DNS lookup. It should
  insist on `http` or `https` and a valid port.
- Local requests: the name lookup and the TLS handshake are not held to the
  request's deadline; a refusal sent before a large prompt has been received
  loses its status and reads as a temporary failure; the 64 MiB cap on an
  answer does not bound the time to parse it; no test makes a successful
  HTTPS exchange.
- A new variable or setting of LiteLLM that redirects requests is not noticed
  until it is added to `redirect_variables()` or `library_redirects()`; it is an
  obstacle for strict mode from then on. So repeat
  `tests/test_llm_strict_decoy.py` with each new LiteLLM at release time, and
  look for new ones in its release notes (`RELEASING.md` step 1).
- By hand, too: the four addresses in `HOST_ADDRESS`, `PROVIDER_PREFIX`, the
  words by which refusals are told apart, and the lowest LiteLLM. Changed words
  degrade gently, to "request rejected" with the provider's text. A changed
  address breaks strict mode only, and reads as a lost connection.
- A deprecated model that is refused is told to "apply the config again", where only
  the next refusal says what to do. For the next edit of `_assert_sendable()`.
- A `LiteLLMTransport` made with other `addresses` can disagree with `LLMs`: a
  redirected host is then loaded and shown, but every send to it fails.
- A cooldown learnt while a gateway was in use, such as ten minutes for a
  refused key, still holds after a strict config is applied.
- A look with `alternative_model()` can load the catalogue again each time,
  when the applied config was offline or local only, or there was none.
- The test run shows about 20 warnings from LiteLLM, pydantic and httpx that
  no test filters.
- Small test gap: the check of `max_input` when a catalogue file is read is
  untested.

Deferred by the limiter plan (stage 4) and its reviews:

- A speed includes the time to the first token, which is not measured.
- Learned limits never expire; the time stored with them is not read.
- Short replies take up places among a model's 20 recent calls, so a model used
  mostly for short ones may have a speed from few calls, or none.
- A quoted prompt is told from the provider's own words by 20 characters that
  they share. So a refusal for the account is classed otherwise if the prompt
  holds the provider's wording, and a prompt with literal double backslashes
  next to "credit balance", quoted as it is, still rests the host.
- The headroom rounds down, so 3 requests a minute become 2.
- No index of the requests table starts with `ts`, so deleting old rows reads
  the whole table under the write lock; it matters near 1,000 requests a minute.
- A rate log that another program keeps locked costs a call 6 to 7 s, not 5.

## Cross-cutting decisions

- **Claude models that may share a limit are counted together (Claude's design,
  2026-12-28, for the owner's "Do 6,11,12"):** this departs, for Anthropic only,
  from the stage 4 ruling that a learned limit belongs to one model. Anthropic's
  page shows which models share limits (Opus 5.6 with 5.5, Fable 5.1 with 5, all
  Opus 4.x), but no rule in the names gives that, the headers do not say it, and
  its Rate Limits API needs an admin credential. A list kept by hand would go
  stale and is an anti-goal. So a model's limit also counts its family's models,
  except those that have learned other limits: models that share limits have
  equal ones, so none is missed. The price: models with equal limits that do not
  share them, such as Opus 5 and 4.8, are counted together too, so emmykit can
  wait when it need not.

- **Google's API is cleared (owner, 2027-01-01):** "yes it's cleared" — the reply to
  whether it is cleared for NASA work and `google` should join `cleared_hosts` of the
  bundled policy. It covers the host `google` only, not Vertex AI or a reseller.
  In 0.14.0 a redirect made strict mode refuse Google. Since then its address is pinned
  like the others (owner, 2027-01-01: "yes, lock Google's address and fix the two
  messages"), and the decoy test covers it. The address ends in `/v1beta`, as in
  Google's documentation. Left to itself, LiteLLM 1.112.0 and 1.116.0 ask for 19 of the
  24 text models at `/v1alpha`. Given an address, LiteLLM 1.73.6 loses the model's name
  and sends the key as a token, so before 1.112.0 a redirect still refuses Google.

- **Stage 5 of the LLM work is shelved (owner, 2026-12-28):** "Shelve stage 5" —
  the reply to Claude's recommendation. Its parts (design section 5.12) are calling
  OpenAI and Mistral without LiteLLM, calling Anthropic without LiteLLM, and the
  Artificial Analysis overlay. Reasons given to take up the direct calls again:
  emmykit is needed on a machine where LiteLLM can't be installed, or a LiteLLM
  update breaks something. The overlay adds little: Epoch AI already gives the
  general skill and emmykit measures speed itself, the free data had no coding
  scores, and its terms restrict use for model selection in third-party products.

- **`log_level` is one control for everything (Claude's reading, 2026-12-27):**
  it is the root logger's level, so with the default INFO no DEBUG message
  reaches the `.out` file, though that file's handler accepts them. The text that
  `my_critical_error` prints at a breakpoint relies on this.

- **Approach (owner, 2026-12-23):** a small core with clear seams in which
  LiteLLM stays the default transport; a standard-library adapter is a
  second path added later; `model_registry.py` is reworked into the
  catalogue builder, not discarded.

- **Endpoints in scope (owner, 2026-12-23):** OpenAI, Anthropic and Mistral
  called directly; a local llama.cpp server or vLLM later. Ollama is out
  (the owner no longer wants it). No cloud platforms, aggregators or
  institutional gateways are planned, but the owner hopes to add more
  endpoints soon, so reach must not shrink.

- **Live provider calls (owner, 2026-12-24):** the owner runs a small smoke
  script on their own machine and hands back a fixtures file. Provider keys
  never enter the build environment.
- **Design approved (owner, 2026-12-24)**, including these calls: canonical
  `host/model_id` names; `cleared` as a fail-closed allowlist of labs and
  hosts; local models cleared only by explicit declaration; unknown price is
  not zero; stages 1 and 2 released together as 0.8.0.

- **`model_registry/` and the branch (owner, 2026-12-24):** "continue. 1. delete that untracked model_registry directory. 2. stay open" — the directory is deleted, and branch `llm-catalogue-and-policy` stays open, unmerged, until stage 2 (scores) is on it.
- **Fallback coding metric and the branch (owner, 2026-12-26):** "1. Leave the rule as it is. 2. b" — coding skill stays Terminal-Bench 4.1, else DeepSWE 1.1, with no cap or mark on a DeepSWE score, knowing that on the bundled data four current Gemini 4 models inherit 1.000 from the deprecated Gemini 4 Argon and that `code_skill_then_price` then picks `google/gemini-4-hydrogen` when a Google key is set. "b" is the second integration option: push the branch and open a pull request.
- **Stage 3 plan (owner, 2026-12-26):** "approved, and start building it that way" — the plan with its changes from the approved design (local servers called without LiteLLM; the provider's own address in strict mode; a rejected request rests a model for a minute, not the session; no retry after a timeout; the cost-map, credential and local token-count items left out), carried out with a subagent for each task and independent reviews.
- **Scores rule (owner, 2026-12-24):** "I like your recommendations" — the whole reply, to five questions asked together. The recommendations it accepts for scoring: coding skill uses the narrower rule (Terminal-Bench 4.1, else DeepSWE 1.1), not the mean of three benchmarks; Epoch's "Mistral Small 3.1" counts for Mistral's current Small models (general skill 0.316); Epoch's "Mistral 5 Flash Preview" and "Nano Preview" do not count for the released models. General skill stays the percentile on Epoch's capability index. Report: `docs/superpowers/specs/2026-12-24-llm-scores-spike.md`.
- **Cleared policy file (owner, 2026-12-24):** "I like your recommendations" — the whole reply, to five questions asked together. The recommendations it accepts for this file: add the name patterns a reviewer found missing (`chatglm`, `codeqwen`, `qwq`, `kimi`, `hunyuan`, `ernie`, and Yi written `yi_` or `yi `); keep an override of `true` able to clear a model whose host or lab is not on the allowlists (only the denied lists stop it), and say so in the file's header. The question "Are the four policy lists right as they stand?" carried no recommendation. The owner had the four lists in full in the same message and asked for no change; reading that as acceptance is Claude's interpretation, not the owner's words.

- **Calls made while fixing the whole-branch review (Claude, 2026-12-24; the owner can overturn each):** in strict mode a remote host whose address a base-URL variable redirects (`OPENAI_BASE_URL` and the like) is left out with a warning, where the alternative was to stop the program; only `openai`, `anthropic`, `mistral`, `google`, `xai` and `groq` become active from their keys alone, and any other host must be named in `LLMConfig.hosts`; a failed catalogue refresh is not retried for an hour and none is tried offline; a temperature is not sent to a model that models.dev marks as not accepting one. Every ruling is listed at the end of the stage 1 plan. (Since stage 3, a redirect no longer leaves out OpenAI, Anthropic or Mistral: strict mode sends to their own addresses.)

- **Calls made in the scores plan and its review fixes (Claude, 2026-12-24; the owner can overturn each):** the Epoch index and the benchmark entries are two cached documents beside the catalogue; the benchmarks file keeps scores for the rule's metrics only, and a count for the other metrics of the same benchmarks; `check` has no flagship test, and reports instead a host with no measured skill on a current model, a rule metric with fewer than 8 scores, a newer benchmark version, a dead alias, and stale or missing data; local models get no score from open data; `LLMs(catalogue=...)` without `scores=` loads no scores; the trial script is deleted and a stored ranking of all six default hosts is the regression check; a download in which a rule metric has lost its scores is refused whatever its age; a broken rule file costs only the skills; among equally recent scored parents the lowest value is inherited; scores are refreshed weekly at most. Every ruling is listed at the end of the stage 2 plan.

- **Calls made in the fix wave after the whole-branch review of stage 3 (Claude, 2026-12-26; the owner can overturn each):** the last of a call's places, if there are at least three, is kept for a local model, so that providers in trouble, however many, do not keep it from its turn; after a time-out of more than 30 s, later calls ask the other models of that host last while the model rests, since with a strategy that ranks one provider's models first almost every call hung on another of them; a model whose retry the throttle does not let through in time has used its place and rests for its failure, since otherwise one call went through 60 models and 86 requests (`max_tokens=5000`); a stand-in that lacks LiteLLM fails with a kind of its own, "library missing", so that nothing waits for it; a bare model id keeps its meaning when a local server that comes up late offers it too; a model that hung is not asked again in the second phase of the same call; the second phase ends after its first request if no host could be reached in the whole call, unless a model that could still be waited for rests for another reason, such as a rate limit; a connection that is not made in time counts as "not reached", not as "hung"; the live check deletes its own rate log before it sends, and the reviewer's decoy test is part of the suite; when a call asks a model before its rest is over, because there is nobody else to ask, what comes of that request replaces the old rest, since a longer old one would hide a new "wait 20 s" from the next call, or make a loop burn through its prompts while a server starts again.
- **Rulings on the final review of the limiter (Claude, 2026-12-27; the owner can
  overturn each):** `speed_floor` decides which model is selected, not which may
  stand in for one that fails. A program under lower limits can wait without end
  beside a faster one on the same rate log; that is documented, not changed.

## Gotchas

- The sandbox entrypoint skips first-time setup in a directory that is
  already a git repository, so this repo had no lock or environment until
  commit `d45ff38`.
- conda-forge's ruff ships no Python module; the `lint` and `format` tasks in
  `pixi.toml` call the `ruff` binary directly for that reason.
- LiteLLM resolves to 1.73.6 in this environment (conda-forge has no
  linux-aarch64 build of recent releases). `import litellm` fetches its cost
  map from GitHub; set `LITELLM_LOCAL_MODEL_COST_MAP=True` to stay offline.
- The tests here run against LiteLLM 1.73.6, but `pip install emmykit[llm]`
  gets 1.112.0 or later. Two tests of the connect limit skip on 1.73.6.
  `RELEASING.md` step 1 has the commands that run `tests/test_llm*.py` with
  1.112.0 and with the current release.
  Last done for 0.14.0 with 1.116.0, the same as for 0.13.0. Its code was compared with
  that of 1.114.2: one new address variable, `ANTHROPIC_GOOGLE_CLOUD_BASE_URL`, which does not reach
  the cleared hosts. It is in the decoy test.
  Measured with 1.73.6 and 1.114.2 against a local server, with the 60
  current models:
  - `num_retries=0` or `max_retries=0` gives exactly one request; the default
    is three. `completion_with_retries(num_retries=n)` makes n requests.
  - 1.114.2 refuses a temperature for 10 OpenAI models that models.dev says
    accept one; `drop_params=True` settles it.
  - Before 1.101.0, LiteLLM sends 15 or more of the 26 current OpenAI models
    `max_tokens`, which OpenAI's documentation says reasoning models reject
    (1.99.4 and 1.100.5 are patched too). That is one reason for the `llm`
    extra's minimum, now 1.112.0. That minimum protects pip installs only: a conda or pixi environment,
    such as this one with 1.73.6, still gets the old behaviour.
  - An explicit `api_base` wins over `OPENAI_BASE_URL`,
    `ANTHROPIC_BASE_URL`, `MISTRAL_API_BASE` and `litellm.api_base`, in
    1.73.6, 1.101.0 and 1.114.2. With `USE_LITELLM_PROXY` on, only the
    address does: the request still has the proxy's format and its
    `LITELLM_PROXY_API_KEY`, so strict mode refuses.
  - LiteLLM 1.101.0 and 1.114.2 follow a redirect (307) that a provider's own
    server answers with. Accepted: that server is the cleared host.
  - A host that cannot be reached is an `InternalServerError` 500 in all three;
    only the exception's chain of causes shows a `ConnectionError`.
  - Mistral's error `type` and `code` are set by 1.114.2 but not by 1.101.0;
    the message has the same information in both.
  - The headers of an error are in `error.litellm_response_headers` in both;
    `error.response.headers` is empty in 1.73.6.
- The owner's old `model_registry/` directory (a script, its March 2026
  JSON and notes) was superseded by `emmykit.llm` and deleted at the owner's
  request on 2026-12-24. It was never tracked, so git has no copy. Design
  section 5.11 records what was carried over and how each note was answered.
- The downloads behind the scores spike report (models.dev and Epoch AI,
  2026-12-24) are in the git-ignored scratch folder
  `.superpowers/sdd/llm-spike-data/`. They
  are not in the repository; the report lists their checksums.
- `python -m emmykit.llm check --all-hosts` exits 1 on the bundled snapshot
  because the labs `xai` and `sdaia` are on neither policy list. Both occur
  only on hosts that are not cleared. Without `--all-hosts`, on OpenAI,
  Anthropic and Mistral, it prints `ok`.
- models.dev has benchmark scores for only about a third of the rows for
  OpenAI, Anthropic and Mistral (29 of 86 on 2026-12-23), about 40% of those
  rows have no `canonical_model_id`, and models released in the last few
  days have no scores yet. Unknown skill is the normal case, not an edge.
- `README.md` is generated by `tools/generate_readme.py` and
  `tests/test_readme_generator.py` fails when it is stale, so regenerate it
  in every commit that touches `src/emmykit/`. The generator's own `--check`
  always fails in a container (the hostname differs); use the test.
- The public surface is pinned by `tests/_baseline_signatures.json`,
  `emmykit.__all__` and `tools/_layout.json`; all three change together.
- `python3` in the container is a wrapper that runs pixi; use
  `/usr/bin/python3` for scratch scripts that must not touch the project
  environment.

- By default the first `apply_config()` of a process may download
  `https://models.dev/api.json` (about 7 MB) at most once a day, and Epoch
  AI's archive (2.5 MB) and models.dev's `models.json` (0.7 MB) at most once
  a week, each with `User-Agent: emmykit`. `EMMYKIT_LLM_REFRESH=never` or
  `catalogue_refresh="never"` turns all three off; the bundled snapshots are
  then used. Whether the downloads are acceptable on a work machine is the
  owner's call.
- Never run pixi through `env -i` in the container: without `PIXI_FROZEN`
  it re-solves over the network and rewrites `pixi.lock` (it happened once
  on 2026-12-24; the file was restored with `git restore`).
- A "not modified" answer re-stamps the cached, reduced catalogue. When a
  reduction starts to extract a new field, bump its file's format number,
  or the field never arrives on a machine that already has a cache.

## Open questions

None open.

Answered and recorded under "Cross-cutting decisions": what `cleared`
means (lab and host), how far the public API may change, the approach,
the endpoints in scope, the scoring rule and its fallback metric, how the
plans were run, and how the branch is integrated.
