"""Pick a large language model by cost and skill, and call it.

Make an LLMs object, give apply_config() an LLMConfig, then call complete(),
or send_prompt() if you need only the text of the reply. Models are named
"host/model_id". The default hosts are openai, anthropic, mistral, google, xai
and groq. Each is used only if its API key is set. LLMConfig.hosts replaces
that list: to use another host, name it there together with any default hosts
you still want.

Command line:

    python -m emmykit.llm refresh   update the cached catalogue and scores
    python -m emmykit.llm show      list chat models, prices, skills and speeds
    python -m emmykit.llm check     report problems in the policy and the data

All three take --cache-dir. show and check also take --refresh auto|never,
--policy FILE and --all-hosts (every host, with or without an API key).
show takes --strict or --no-strict: whether to leave out models that are not
cleared. It is on by default on NASA computers. refresh --snapshot PATH
writes snapshot files instead of the cache: the catalogue at PATH and the
scores beside it. Without PATH it overwrites those of the installed package.
No command calls a model provider or knows about local endpoints.

Environment variables:

    EMMYKIT_LLM_REFRESH     auto (the default) or never
    EMMYKIT_LLM_CACHE_DIR   the cache folder
    EMMYKIT_LLM_POLICY      the cleared-policy file
    LLM_MODEL_SCORES_JSON   a JSON file of your own skills; see Skills

The cache and the downloads:

The cache folder is LLMConfig.cache_dir or --cache-dir if you give one, else
$EMMYKIT_LLM_CACHE_DIR, else emmykit/llm under $XDG_CACHE_HOME, else under
~/Library/Caches on macOS or ~/.cache elsewhere.
It holds catalogue.json, epoch_index.json and benchmarks.json, downloaded
from models.dev and epoch.ai. The catalogue is downloaded when there is no
cached copy or it is more than a day old (LLMConfig.catalogue_max_age). The
other two hold the scores, and are downloaded when there is no cached copy or
it is more than a week old, or older than catalogue_max_age if that is longer.
To turn this off, set EMMYKIT_LLM_REFRESH=never or
LLMConfig(catalogue_refresh="never"). The refresh command still downloads all
three.

If there is still no cached copy, because downloads are off or failed, the
snapshots in the package are used. A download that has lost the benchmark
scores that skills are read from counts as failed. If the catalogue could not
be refreshed, LLMs does not try to download the scores either.

Cleared policy:

With LLMConfig(only_cleared_models=True), the default on NASA computers, only
the models that the policy file clears are loaded. To use your own policy,
write a TOML file and name it in EMMYKIT_LLM_POLICY, in LLMConfig.policy_path
or with --policy. It replaces the packaged data/cleared_policy.toml entirely,
and a list you leave out is empty:

    cleared_hosts = ["openai", "local"]
    cleared_labs = ["openai", "meta"]
    denied_labs = ["deepseek"]
    denied_name_patterns = ["deepseek", "qwen"]

    [overrides]
    "openai/gpt-5-mini" = false

A model is cleared when its host and its lab are listed and no denied entry
matches it. Every local server is listed as "local", not under its own name.
An override decides for one model. true cannot lift a denial: with
only_cleared_models it then raises PolicyConflictError.

With only_cleared_models, a request to OpenAI, Anthropic, Mistral or Google
carries that host's own address and key, so a variable or setting that only
redirects it, such as $OPENAI_BASE_URL or litellm.api_base, has no effect.
Another remote host that is redirected is not used, nor is Google with a
LiteLLM older than 1.112.0. No remote host is used while LiteLLM's
proxy switch is on, or while it is set to use other models or to add headers
(litellm.model_fallbacks, model_alias_map, headers or proxy_auth, or
$OPENAI_CUSTOM_HEADERS). NotClearedError names what is in the way.

Calling a model:

    from emmykit.llm import LLMConfig, LLMs

    llms = LLMs()
    llms.apply_config(LLMConfig())
    answer = llms.complete("Name one ocean.", system_message="Be brief.")
    print(answer.text, answer.model, answer.cost)

complete() asks the selected model, or the one that you name in `model`. It
returns a Completion: the text, the model and the host that answered, why the
model stopped (finish_reason), the tokens, the cost in USD (0.0 for a local
model, None if unknown), the seconds that the call took, and every request
that was made (attempts). send_prompt() returns only the text. Without an
applied config, name a model; no other is asked then, and on NASA computers
that one is refused too.

Many models charge more for every token of a request once its prompt is long,
such as Claude Haiku 5.5 above 100,000 tokens. The cost counts that. The model
is chosen, and max_estimated_cost checked, for a prompt of assumed_prompt_tokens
(1,000 by default), so raise that setting if your prompts are long.

A call can come back from another model than the one you asked for: one of the
next best candidates of the applied config, which can be much weaker. To limit
the choice, name the models that will do in LLMConfig.candidate_models.
Completion.model says who answered; send_prompt() cannot. Each failed request
is logged as a warning, and a warning also says so when the requested model is
not asked because it is being left alone.

max_tokens includes what a model thinks before it answers. If an answer ended
at that limit, finish_reason is "length", and a warning says whether the text
is cut off or empty.

Use one LLMs object in one thread only; give each thread its own.

A program that starts without the internet uses its local models only, and
complete() stays with them when the internet is back. Call
refresh_selection() to choose among all models again.

Rate limits:

With rate_throttle on, the default, a request counts against the limits for a
minute. When it is sent, it counts with the tokens of its prompt and, for the
reply, with max_tokens, or with the model's longest recent reply if that is
shorter (of its last 20 replies of the last 30 days). Once it is answered, it
counts with the tokens that the reply states; a count that it does not state
stays as it was. One that never reached the provider does not count, one that
timed out keeps what was counted for it, and one that failed in another way
counts with its prompt only.

A limit that was learned from a model's responses, refusals included, counts
that model's requests only, and all your programs that share the rate log
(rate_db_path) use it. Some Claude models share one limit, as Claude Opus 5.6
and 5.5 do, and the responses do not say which. So a Claude model's limit also
counts the requests of the other models of its family, such as Claude Opus,
except those that have learned other limits. That can be more than the ones that
share it. The assumed limits are for the models of a remote host
for which nothing is learned yet, all together. The settings rate_throttle and
rate_limits are described below.

Limits are learned for each model, not for each account. Give programs that use
keys of different accounts a rate_db_path each.

A program that sends faster can keep a program with lower limits on the same rate
log waiting without end, although that one warns each minute that it waits. This
happens to emmykit 0.9.0 beside this version on an account whose limits are higher
than the assumed ones, and to a program with its own lower rate_limits
beside one without. Upgrade every program that shares the log, or give the slower
one a rate_db_path of its own.

Speed:

A reply's speed is its tokens over the seconds of the whole request, the wait
for the first token included, but not a wait for the rate limits. A model's
speed is the median over those of its last 20 replies of the last 30 days that
have at least 50 tokens, as the rate log (rate_db_path) records them;
apply_config() and refresh_selection() read it. Only models that were used have
a speed, so the strategy "fastest" prefers one of those, and speed_floor keeps
those that are known to reach it, or every model if none is. The floor decides
which model is selected, not which may stand in for one that fails: every model
that the config allows may, those known to reach the floor first. To measure a
model, name it in a call or two that get a reply of some length. With
rate_throttle=False nothing is recorded or read, and no speed is known.

Failures:

What happens depends on the kind of failure, which each attempt states:

    rate limited       wait and ask again, then the next; left alone as asked, or 60 s
    temporary failure  ask again unless it timed out, then the next; left alone for
                       30 s, or for as long as a time-out took, up to 10 min
    account refused    bad key or no credit: the whole host is left alone for 10 min
    model unavailable  next model; this one is out as long as the LLMs object lives
    prompt too long    next model; nothing is left alone
    library missing    LiteLLM, which this stand-in needs, is not installed: next
                       model; left alone 30 s
    request rejected   any other failure: next model; left alone 60 s

A refusal can quote your prompt. Words about the account that are only in such
a quote, such as "credit balance", do not count as "account refused".

A host that could not be reached is left alone for as long as the model. After
any failure but a prompt that is too long, the models of other hosts are asked
before the rest of that host's. After a time-out of more than 30 seconds, later
calls do so too, while the model is left alone. What is left alone stays so for
later calls, and when you apply a config again; only a new LLMs object starts
afresh. If nothing else is left, apply_config() selects among the models that
are left alone.

If no model answers, the call does not give up at once. It waits for the
models that a rate limit or a temporary failure keeps out, if they are back
soon enough, and asks each of them once more. A warning says for which model
it waits, and how long. So a connection that is lost for a few seconds costs a
program some time, but no answer. A model that did not answer in time is not
asked again in the same call. If no host can be reached at all, the call ends
after it has waited for one of them, usually within a minute.

If every model is left alone, and there is none that the call may wait for, it
still asks one of them once: one that timed out, had a temporary failure or
rejected an earlier prompt. Such models take turns from call to call, and one
that answers is no longer left alone.

In the end, FailoverError says what was tried, why each request failed, and
what was left alone, for how long and why.

A prompt that by emmykit's own count does not fit the requested model is a
ValueError, and a model that may not be sent to is a NotClearedError: no other
model stands in then.

These settings of LLMConfig bound a call:

    retries_per_model        most further requests to one model (2)
    rate_retry_max_wait      longest time spent waiting on one model, all its
                             waits together, in seconds (60), except before the
                             first request to the model that you asked for. A
                             longer wait that a provider asks for is not waited
                             out. If no model answers, the call waits as long
                             again for those that are back soon, for all of
                             them together
    max_failover_candidates  most models asked for one prompt, the requested
                             one included (6). One whose host could not be
                             reached does not count. Of three or more places,
                             the last is kept for a local model, if there is one
    request_timeout          seconds to wait for one answer. None, the default,
                             means 60 and 0.1 more for each token of max_tokens,
                             at most 600, and 600 for a local model
    rate_throttle            keep to rate limits (True), less a tenth, which all
                             your programs on this computer share. The limits of
                             a model are learned from the responses of OpenAI,
                             Anthropic and Mistral. A remote host's models for
                             which nothing is learned yet share what is assumed:
                             50 requests, 30,000 tokens in and 8,000 out a
                             minute. The first request to the model that you
                             asked for waits as long as it needs. Another request
                             that would have to wait for longer than
                             rate_retry_max_wait allows is not made, and the next
                             model is asked. A warning announces a wait of more
                             than 5 seconds, and says whether the limits are set
                             in rate_limits, learned or assumed
    rate_limits              your own limits a minute, instead of the learned and
                             assumed ones, such as {"openai":
                             RateLimits(rpm=500, tpm_sum=200_000)}, with
                             RateLimits from emmykit. The name is that of a model,
                             or the id of a host, whose models then share them;
                             a model's own entry wins. A host's entry also
                             holds for a model that is not in the catalogue, if
                             its name starts with that host's id, as in
                             "openai/gpt-brand-new". A tenth is taken off these
                             too, so rpm=500 means 450. The fields are rpm
                             (requests), tpm_in, tpm_out and tpm_sum (tokens in
                             and out together); one that you leave out is not
                             limited. A local server is limited only if it is
                             named here, as in "local:box"

Connecting is given up after 10 seconds, for a remote host with LiteLLM 1.112.0
or later; a warning says so if yours is older. Without LiteLLM, asking for a
remote model raises ImportError. If you asked for a local model and it fails,
the other local ones are still asked.

Local endpoints:

Declare a llama.cpp, vLLM or other OpenAI-compatible server, and the lab of
each model it serves:

    from emmykit.llm.local import LocalEndpoint

    server = LocalEndpoint(
        name="box",
        base_url="http://localhost:8080",
        models={"my-model": "meta"},
    )
    config = LLMConfig(local_endpoints=[server])

Its models are named local:box/my-model. Give api_key if the server wants
one. Requests go straight to the server, never through a proxy, and need no
LiteLLM. A redirect is not followed. A model with no declared lab is not
cleared, unless an override says true.

A server that does not answer when you apply a config is named in a warning.
Before a call gives up, it is looked for again, at most once a minute
(LLMConfig.availability_probe_ttl_sec). What it serves by then is checked
against the cleared policy like everything else, and can be used from then on.

For one vLLM server, LLMConfig.vllm_base_url or $VLLM_BASE_URL is enough
without only_cleared_models. Its models have no declared lab, so they are not
cleared: with only_cleared_models, declare a LocalEndpoint named "vllm" with
the lab of each model.

Skills:

A skill is a percentile from 0 to 1. General skill comes from Epoch AI's
capability index. Coding skill comes from the benchmark entries of models.dev:
Terminal-Bench 4.1, else DeepSWE 1.1. A model with no score of its own takes
that of the newest earlier scored model of its lab and family, the lowest if
several came out on that day. Otherwise the skill is unknown (None).
describe_selection() and the show command say where each skill came from and
which benchmark gave the coding skill.

Which benchmarks are read is set in the package's data/scores_rule.toml. If
that file is broken, LLMs logs one warning and every skill is unknown, except
those you set yourself. LLMs also warns once about a benchmark that has too few
scores in the data in use; the check command explains.

To set skills yourself, use LLMConfig.model_scores:
{"openai/gpt-5-mini": {"code": 0.7, "general": 0.6}}. A bare number sets the
coding skill. Local models are never scored; set their skills here.
$LLM_MODEL_SCORES_JSON may name a JSON file of the same form, and its entries
win over model_scores. The show command does not show those skills.
"""
from __future__ import annotations

import difflib
import logging
import math
import os
import statistics
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TypeAlias, overload

from emmykit.constants import DEFAULT_ENCODING
from emmykit.hosts import IS_NASA_COMPUTER
from emmykit.llm import rate_log
from emmykit.llm.catalogue import (AmbiguousModelError, Catalogue, CatalogueEntry, HostInfo, PriceTier,
                                    credentials_present, prices_at)
from emmykit.llm.failover import Attempt, Cooldowns, NotReadyError, run_failover
from emmykit.llm.litellm_transport import LiteLLMTransport, library_redirects, obstacles, redirects
from emmykit.llm.loading import load_rows, refresh_mode
from emmykit.llm.local import LocalEndpoint, _without_secrets, discover_local, http_get_json
from emmykit.llm.local_transport import LocalTransport
from emmykit.llm.policy import (
    ClearedPolicy,
    NotClearedError,
    PolicyConflictError,
    PolicyError,  # not used here: for callers that catch every problem with a policy
    Verdict,
    _unknown_hosts_error,
    judge,
    load_policy,
    policy_file,
    unknown_override_hosts,
)
from emmykit.llm.rate_limits import AppliedLimits, RateLimits, fill, read_limits, sharing
from emmykit.llm.refresh import SCORES_MAX_AGE, default_cache_dir, load_catalogue, load_scores
from emmykit.llm.scores import RowScores, ScoreRule, ScoreRuleError, load_rule
from emmykit.llm.scores_data import MIN_METRIC_MODELS, Benchmarks, EpochIndex, ScoresData
from emmykit.llm.transport import Reply, Request, RequestRejectedError, TransientError, Transport, TransportError
from emmykit.network import is_internet_available

class SelectionStrategy(str, Enum):
    """Enumeration of selection strategies for model selection."""
    CHEAPEST                 = "cheapest"
    CONTEXT_THEN_PRICE       = "context_then_price"
    CODE_SKILL_THEN_PRICE    = "code_skill_then_price"
    GENERAL_SKILL_THEN_PRICE = "general_skill_then_price"
    LOWEST_TTFT              = "lowest_TTFT"
    FASTEST                  = "fastest"
    SMALLEST                 = "smallest"

@dataclass
class LLMConfig:
    """Configuration for LLM selection and usage. Data only."""
    # Routing / engines
    # If only_cleared_models is True, only use a model that has been "cleared" for use at NASA on open-source code.
    only_cleared_models:    bool = IS_NASA_COMPUTER
    only_local_models:      bool = False
    allow_local_models:     bool = True

    vllm_base_url:      str | None = None                   # None = $VLLM_BASE_URL if set; unused if local_endpoints has a "vllm"
    local_endpoints:    list[LocalEndpoint] = field(default_factory=list)
    hosts:              Sequence[str] | None = None         # host ids; None = catalogue.DEFAULT_HOSTS. Only hosts with credentials are used
    catalogue_refresh:  str | None = None                   # "auto" or "never"; None = $EMMYKIT_LLM_REFRESH, else "auto"
    catalogue_max_age:  timedelta = timedelta(hours=24)     # the scores are kept for a week, or for this if longer
    cache_dir:          Path | None = None                  # None = refresh.default_cache_dir()
    policy_path:        Path | None = None                  # None = $EMMYKIT_LLM_POLICY, else packaged

    rate_throttle:          bool = True   # If true, throttle requests to avoid rate limits.
    rate_headroom:         float =  0.90  # e.g., use only 90% of limits to avoid bursts
    # Longest time spent waiting on one model, all its waits together (seconds), except before the first request to
    # the model that was asked for. If no model answers, as much again for those that are about to be back.
    rate_retry_max_wait:     int = 60
    rate_db_path:           Path = field(default_factory=lambda: rate_log.default_rate_db_path())  # SQLite rate log
    # Your own limits, by canonical model name or by host id, which then hold for all of that host's models together.
    # They replace those that are learned or assumed: {"openai": RateLimits(rpm=500, tpm_sum=200_000)}
    rate_limits: Mapping[str, RateLimits] = field(default_factory=dict)

    retries_per_model:       int =  2     # most further requests to a model after a rate limit or a temporary failure
    max_failover_candidates: int =  6     # most models to ask for one prompt, the requested one included
    request_timeout: float | None = None  # seconds to wait for one answer; None = by its length, see _time_limit()

    availability_probe:                    bool = True
    # How long an answer is kept. 0 asks local servers every time, but counts as 60 for the billed probe below,
    # which is looked up once per model and would be sent again for each.
    availability_probe_ttl_sec:           float = 60.0
    availability_probe_timeout:           float =  1.0   # seconds; keep short
    availability_probe_allow_costly:       bool = False  # if True, send each remote host a billed 1-token request

    # Selection knobs
    selection_strategy: SelectionStrategy | str = SelectionStrategy.CHEAPEST
    min_context_tokens:                     int =    0
    # A model whose context window is known to be too small for both is left out.
    assumed_prompt_tokens:                  int = 1000
    assumed_output_tokens:                  int = 1000

    # Candidates + scoring
    candidate_models:    list[str] = field(default_factory=list)    # if empty -> _default_candidate_models()

    # Optional: commonly-used knobs some programs keep near config
    default_temperature: float =    0.0
    max_tokens:            int = 1000

    model_scores: dict[str, float | dict[str, float]] = field(default_factory=dict)

    # --- multi-objective preferences ---
    prefer_code:                    bool = False  # emphasize coding skill
    prefer_low_TTFT:                bool = False  # emphasize time-to-first-token
    prefer_local:                   bool = False  # *prefer* local (not a hard requirement)
    max_estimated_cost:     float | None = None   # hard cap per (assumed_in, assumed_out)
    allow_unknown_price:            bool = False  # keep models with no known price, costed at the pool's highest

    # Optional constraints
    speed_floor:                   float | None = None  # minimum speed (in tokens/sec) (if known)
    model_filter:    str | Sequence[str] | None = None  # only use these models (e.g., ["openai/gpt-4o", "gpt-5-mini"])
    provider_filter: str | Sequence[str] | None = None  # only use these display names or host ids (e.g., "Anthropic", "openai")

    # --- weights for the composite score (lower = better) ---
    # If a weight remains 0 but a corresponding prefer_* flag is True,
    # defaults are injected in LLMs._hydrated() so you don't have to tune.
    weight_price:                  float = 1.0    # always keep some price pressure
    weight_code_skill:             float = 0.0
    weight_general_skill:          float = 0.0
    weight_TTFT:                   float = 0.0    # higher penalty when higher TTFT
    weight_speed:                  float = 0.0    # higher penalty when lower speed
    weight_nonlocal_penalty:       float = 0.0    # penalty if prefer_local=True and model is not local

_DEFAULT_MODEL_PARAMETERS: float =   9E99  # default number of parameters for models without specific parameter count

_DEFAULT_MODEL_RPM:          int =     50  # default      requests-per-minute for models without specific RPM

_DEFAULT_MODEL_TPM_IN:       int = 30_000  # default input  tokens-per-minute for models without specific  input TPM

_DEFAULT_MODEL_TPM_OUT:      int =  8_000  # default output tokens-per-minute for models without specific output TPM

_LONGEST_ANSWER:           float =  600.0  # seconds to wait for an answer, unless the config says otherwise

_ANNOUNCED_WAIT:           float =    5.0  # seconds; a longer wait for the throttle is logged before it starts

# How like a known name, from 0 to 1, a name must be to be taken for a mistyped one. Common mistakes in the names of the
# catalogue of December 2026 scored 0.70 and more, and the names of other models 0.56 and less.
_LIKE_A_MODEL:             float =    0.65

_LIKE_A_HOST:              float =    0.8  # "mistralai" is 0.88 like "mistral"; "openai_like", another provider, 0.71 like "openai"

# How a wait for the throttle names the source of the limits.
_LIMITS_ARE = {"config": "set in LLMConfig.rate_limits", "learned": "learned", "assumed": "assumed"}

@dataclass
class ModelInfo:
    """Information about a candidate Large Language Model (LLM)."""
    name:                    str
    provider:                str  # the host's display name, e.g., "OpenAI", "Anthropic", "Mistral"
    context_window:          int  # in+out, in tokens; 0 = unknown
    input_cost_per_token:  float  # $/token (normalized)
    output_cost_per_token: float  # $/token (normalized)
    available:              bool  # Is env/api key/endpoint reachable (best effort)?
    is_local:               bool  # True for a llama.cpp, vLLM or similar server
    cleared:                bool  # True if "cleared" for use at NASA on open-source code.
    # Values without defaults have to be listed before values with defaults.
    runtime:        str | None = None  # "openai-compatible" for a local model
    parameters:            float = _DEFAULT_MODEL_PARAMETERS  # number of model parameters
    code_skill:     float | None = None  # 0..1, coding-centric capability; None = unknown
    general_skill:  float | None = None  # 0..1, broad/academic capability; None = unknown
    TTFT:           float | None = None  # time-to-first-token (seconds); None = unknown
    speed:          float | None = None  # tokens/sec of whole replies on this computer; None = unknown
    meta:         dict[str, Any] = field(default_factory=dict)  # diagnostics/etc.; "price_unknown" affects selection
    host:                    str = ""    # who serves the model
    lab:              str | None = None  # who trained the model; None = unknown
    max_output_tokens: int | None = None  # None = unknown
    release_date:     str | None = None  # None = unknown
    code_skill_source:       str = "none"  # "measured", "inherited:<lab/model>", "override" or "none"
    general_skill_source:    str = "none"  # likewise
    speed_source:            str = "none"  # "observed" or "none"
    price_tiers: tuple[PriceTier, ...] = ()  # replace input_ and output_cost_per_token for a long prompt

    def __post_init__(self) -> None:
        """Post-initialization checks."""
        # Enforce runtime only when relevant.
        if self.is_local and not self.runtime:
            raise ValueError(f"runtime is required when is_local=True for model '{self.name}' (e.g., 'openai-compatible').")

    def estimate_cost(self, tokens_in: int, tokens_out: int) -> float:
        """Estimate cost for a given input/output token count."""
        price_in, price_out = prices_at(tokens_in, self.input_cost_per_token, self.output_cost_per_token, self.price_tiers)
        return price_in * tokens_in + price_out * tokens_out

@dataclass
class SelectionContext:
    """Context passed to strategy functions; extras["config"] is the LLMConfig being selected for."""
    tokens_in:          int
    tokens_out:         int
    min_context_tokens: int
    require_local:     bool = False
    require_cleared:   bool = IS_NASA_COMPUTER
    extras:  dict[str, Any] = field(default_factory=dict)

StrategyFn: TypeAlias = Callable[[Sequence[ModelInfo], SelectionContext], ModelInfo]

@dataclass(frozen=True)
class Completion:
    """
    A model's reply, and how it was got.

    Attributes:
        text:          The reply. It can be empty; finish_reason may say why. Left out of repr().
        model:         Canonical name of the model that answered, which is not the requested one after a failover.
        host:          Its host; "" for a model that is not in the catalogue.
        finish_reason: Why the model stopped, such as "stop" or "length"; None if it was not stated.
        tokens_in:     Tokens in the prompt; None if they were not stated.
        tokens_out:    Tokens in the reply; None if they were not stated.
        cost:          What the reply cost, in USD: 0.0 for a local model, None if a price or a count is unknown.
        seconds:       How long the whole call took, failed requests and waits included.
        attempts:      Every request that was made, in order. The last one is "ok".
    """
    text:                  str = field(repr=False)
    model:                 str
    host:                  str
    finish_reason:  str | None
    tokens_in:      int | None
    tokens_out:     int | None
    cost:         float | None
    seconds:             float
    attempts: tuple[Attempt, ...]

def _reaches_floor(model: ModelInfo, floor: float) -> bool:
    """Say whether a model is known to reply at `floor` tokens per second or faster."""
    return model.speed is not None and model.speed >= floor


class _LibraryMissingError(TransientError):
    """
    A model that would stand in needs a library that is not installed.

    It has a kind of its own, so that failover does not wait for the model: waiting installs nothing.
    """
    kind = "library missing"

def _as_names(value: str | Sequence[str] | None) -> set[str]:
    """Return a setting that is one name or several as a set; one string is one name."""
    if value is None:
        return set()
    return {value} if isinstance(value, str) else set(value)

def _layer_facts(data: Catalogue | EpochIndex | Benchmarks | None) -> dict[str, str | None]:
    """Return which layer some data came from and when it was fetched, for describe_selection()."""
    return {
        "layer"      : data.layer if data else None,
        "fetched_at" : data.fetched_at.isoformat() if data and data.fetched_at else None,
    }

def _time_limit(setting: float | None, max_tokens: int, *, local: bool) -> float:
    """
    Return how many seconds to wait for one answer.

    Args:
        setting:    LLMConfig.request_timeout; a number is used as it is.
        max_tokens: The longest reply that is asked for. A provider that hangs is given up the sooner the less there is
                    to write.
        local:      Whether the model is local. Such a model can be slow, whatever the length.
    """
    if setting is not None:
        return setting
    return _LONGEST_ANSWER if local else min(60.0 + 0.1 * max_tokens, _LONGEST_ANSWER)

def _vllm_address(config: LLMConfig) -> str | None:
    """Return the address of the vLLM shorthand: LLMConfig.vllm_base_url, or $VLLM_BASE_URL if that is None."""
    return os.environ.get("VLLM_BASE_URL") if config.vllm_base_url is None else config.vllm_base_url

def _check_rate_limits(config: LLMConfig) -> None:
    """
    Refuse a config whose rate limits cannot be used.

    Raises:
        TypeError: rate_limits is not a mapping, a key in it is not a str, or a value is not a RateLimits.
    """
    if not isinstance(config.rate_limits, Mapping):
        raise TypeError(f"LLMConfig.rate_limits must be a mapping, not a {type(config.rate_limits).__name__}")
    for name, limits in config.rate_limits.items():
        if not isinstance(name, str):
            raise TypeError(f"LLMConfig.rate_limits takes names as keys, not {name!r}")
        if not isinstance(limits, RateLimits):
            raise TypeError(f"LLMConfig.rate_limits[{name!r}] must be a RateLimits, not a {type(limits).__name__}")

def _limits_in_force(name: str, row: CatalogueEntry | None, host: str | None, overrides: Mapping[str, RateLimits],
                     learned: Mapping[str, RateLimits], family: Collection[str]) -> AppliedLimits:
    """
    Return the rate limits that hold for a model.

    Args:
        name:      The model's canonical name.
        row:       Its catalogue row, if it has one.
        host:      The id of its host, if that is known.
        overrides: LLMConfig.rate_limits.
        learned:   What the responses of each model have stated, by canonical name.
        family:    The canonical names of the models of its family at that host.
    """
    if name in overrides:
        return AppliedLimits(overrides[name], "config", "model")
    if host is not None and host in overrides:
        return AppliedLimits(overrides[host], "config", "provider")
    if row is None or row.is_local:
        return AppliedLimits(RateLimits(), "none", "model")
    assumed = RateLimits(rpm=_DEFAULT_MODEL_RPM, tpm_in=_DEFAULT_MODEL_TPM_IN, tpm_out=_DEFAULT_MODEL_TPM_OUT)
    if name in learned:
        others = sharing(row.host, name, family, learned)
        return AppliedLimits(fill(learned[name], assumed), "learned", "family" if others else "model", others)
    return AppliedLimits(assumed, "assumed", "provider")

def _rate_limit(applied: AppliedLimits) -> dict[str, Any]:
    """Return the rate limits that hold for a model as model_info shows them; 0 means unlimited."""
    return {"scope"   : applied.scope,
            "rpm"     : applied.limits.rpm,
            "tpm_in"  : applied.limits.tpm_in,
            "tpm_out" : applied.limits.tpm_out,
            "tpm_sum" : applied.limits.tpm_sum,
            "source"  : applied.source}

def _old_shape(row: CatalogueEntry, provider: str, cleared: bool, scores: RowScores,
               limits: AppliedLimits, speed: float | None) -> Mapping[str, Any]:
    """Return a catalogue row as a read-only `LLMs.model_info` value."""
    return MappingProxyType({
        "provider"      : provider,
        "host"          : row.host,
        "lab"           : row.lab,
        "context"       : row.context or 0,
        "code_skill"    : scores.code.value,
        "general_skill" : scores.general.value,
        "code_skill_source"    : scores.code.source,
        "general_skill_source" : scores.general.source,
        "code_skill_metric"    : scores.code.metric,  # the benchmark metric that gave it
        "TTFT"          : None,
        "speed"         : speed,
        "speed_source"  : "none" if speed is None else "observed",
        "local"         : row.is_local,
        "runtime"       : "openai-compatible" if row.is_local else None,
        "cleared"       : cleared,
        "parameters"    : row.parameters or _DEFAULT_MODEL_PARAMETERS,
        "rate_limit"    : MappingProxyType(_rate_limit(limits)),
    })

def _old_shapes(entries: Mapping[str, CatalogueEntry], hosts: Mapping[str, HostInfo], verdicts: Mapping[str, Verdict],
                scores: Mapping[str, RowScores], limits: Mapping[str, AppliedLimits],
                speeds: Mapping[str, float]) -> dict[str, Mapping[str, Any]]:
    """Return catalogue rows as the contents of `LLMs.model_info`, by row name."""
    return {name: _old_shape(row, hosts[row.host].name, verdicts[name].cleared, scores[name], limits[name],
                             speeds.get(name))
            for name, row in entries.items()}

# The attributes of LLMs that loading a config's models replaces. alternative_model() puts them back, and so does
# _find_late_servers() when what a server offers cannot be loaded.
_SET_BY_LOADING = ("_catalogue", "_scores", "_refresh_held_back", "_policy", "_policy_cache", "_entries", "_hosts",
                   "_verdicts", "_endpoints", "_silent", "_left_out", "_uncleared", "_found_late", "_speeds", "_model_info")

class LLMs:
    """
    Choose an LLM by cost, skill and availability, and send it prompts.

    - Takes its candidates from the model catalogue and local servers, under the cleared policy
    - Sends to local servers directly, and to every other host via LiteLLM
    - Builds ModelInfo list, filters by availability/context
    - Applies registered/built-in selection strategy
    - Asks the next best model when one fails, and leaves the failed one alone for a while
    - Belongs to one thread: it must not be shared between threads
    - Exposes complete(...), and send_prompt(...), which returns only the text
    """
    def __init__(self, *, catalogue: Catalogue | None = None, scores: ScoresData | None = None,
                 transports: Sequence[Transport] | None = None) -> None:
        """
        Initialize LLMs manager. Call apply_config() before use.

        Args:
            catalogue: The catalogue to take models from. By default the first
                apply_config() loads one from the cache layers.
            scores: The data to take skills from. By default it is loaded
                along with the catalogue; a catalogue given without scores
                leaves every skill unknown, except those in the config.
            transports: How to send. For each request the first one that
                handles the host is used. By default a LocalTransport, then a
                LiteLLMTransport.
        """
        self._config:                           LLMConfig | None = None
        self._base_config:                      LLMConfig | None = None  # re-apply after failure/reconnect
        self._transports:                   tuple[Transport, ...] = (
            (LocalTransport(), LiteLLMTransport()) if transports is None else tuple(transports))
        self._cooldowns:                                Cooldowns = Cooldowns(time.monotonic)  # what failed; kept when a config is applied
        self._selected:                         ModelInfo | None = None
        self._candidates_after_filter:           list[ModelInfo] = []
        self._strategies:                  dict[str, StrategyFn] = {}
        self._last_strategy:                                 str = str(SelectionStrategy.CHEAPEST.value)
        self._catalogue:                        Catalogue | None = catalogue  # every host, before any restriction
        self._scores:                          ScoresData | None = scores  # replaced only together with the catalogue
        if catalogue is not None and scores is None:
            self._scores = ScoresData()
        self._scores_given:                                 bool = scores is not None
        self._score_rule:                       ScoreRule | None = None  # the packaged one, once read; see _rule_in_force()
        self._score_rule_read:                              bool = False  # also if that failed
        self._refresh_held_back:                            bool = False  # see _load_models()
        # The last policy read, with what identified its file; see _policy_in_force().
        self._policy_cache: tuple[tuple[Path, int, int, int, int], ClearedPolicy] | None = None
        self._discovered: dict[tuple[Any, ...], tuple[HostInfo, list[CatalogueEntry], float]] = {}
        # What the last config loaded; see _load_models(), and _SET_BY_LOADING.
        self._entries:                   dict[str, CatalogueEntry] = {}
        self._hosts:                           dict[str, HostInfo] = {}
        self._verdicts:                         dict[str, Verdict] = {}
        self._endpoints:                  dict[str, LocalEndpoint] = {}  # by host id
        self._silent:                    tuple[LocalEndpoint, ...] = ()  # those that listed no model when a config was loaded
        self._found_late:                           frozenset[str] = frozenset()  # model names; see _find_late_servers()
        self._speeds:                  Mapping[str, float] = {}  # tokens/sec by model, as read when models were loaded
        self._policy:                         ClearedPolicy | None = None
        self._left_out:                  Mapping[str, Sequence[str]] = {}  # host id -> what is in strict mode's way
        self._uncleared:                 Sequence[str] = ()  # hosts in use of which the policy clears no model
        self._applied_cleared:                      frozenset[str] = frozenset()  # unlike the above, never a temporary config's
        self._model_info:   Mapping[str, Mapping[str, Any]] = MappingProxyType({})
        self._redirects_warned:                         set[str] = set()  # host ids; see _warn_redirected()
        self._refusals_warned:                          set[str] = set()  # host ids; see _warn_refused()
        self._metrics_warned:                           set[str] = set()  # see _warn_short_metrics()
        self._limits_warned:                            set[str] = set()  # names; see _warn_unknown_limits()
        self._temperature_warned:                       set[str] = set()  # model names; see _temperature_for()
        self._deprecated_warned:                        set[str] = set()  # model names; see complete()
        self._availability_cache: dict[tuple[str, bool], tuple[bool, float]] = {}  # by host id, and whether it was pinned
        self._register_builtin_strategies()

    @property
    def model_info(self) -> Mapping[str, Mapping[str, Any]]:
        """Read-only facts about each loaded model, keyed by canonical name; empty before apply_config()."""
        return self._model_info

    @property
    def selected(self) -> ModelInfo | None:
        """Read-only handle to the currently selected model (or None)."""
        return self._selected

    @property
    def model(self) -> str | None:
        """Selected model name."""
        return self._selected.name     if self._selected else None

    @property
    def provider(self) -> str | None:
        """Selected provider name."""
        return self._selected.provider if self._selected else None

    def apply_config(self, config: LLMConfig) -> None:
        """
        Store config, hydrate defaults, compute candidates, select a model.

        A warning names each declared local server that does not answer. Models that are being left alone
        after a failure are candidates only if no others are left.

        Raises:
            PolicyConflictError: only_cleared_models is set and the cleared policy contradicts itself.
            RuntimeError:        No candidate is left.
            TypeError:           rate_limits is not a mapping of names to RateLimits. The earlier config stays in force.
            ValueError:          selection_strategy is unknown, and the earlier config stays in force; or two
                local endpoints have the same name, or a bare model id in the config is offered by several
                active hosts.
        """
        _check_rate_limits(config)
        strategy_name = self._strategy_name(config.selection_strategy)
        # Keep the user-provided config so we can re-apply it later on failure
        self._base_config = replace(config)
        try:
            cfg = self._resolve_config(config)
        except Exception:
            # Fail closed: models loaded under an earlier, laxer config must not outlive this one.
            self._config = replace(config)
            self._set_loaded({}, {}, {}, {}, {}, {}, {}, {})
            self._policy = self._policy_cache = None
            self._applied_cleared = frozenset()
            self._forget_unloaded_models()
            raise
        self._config      = cfg
        self._applied_cleared = frozenset(name for name, verdict in self._verdicts.items() if verdict.cleared)
        self._forget_unloaded_models()
        for endpoint in self._silent:
            logging.warning("The local server %s at %s does not answer, or lists no model. It is looked for again when no "
                            "other model answers a call", endpoint.name, _without_secrets(endpoint.base_url))
        self._warn_unknown_limits(cfg)
        self._warn_unknown_models(config)

        # Build pool and context with the resolved cfg
        eff, ctx, reasons_map = self._selection_pool(cfg)

        # Choose strategy
        wants_multi = any([
            cfg.prefer_code,
            cfg.prefer_low_TTFT, cfg.prefer_local,
            cfg.max_estimated_cost is not None,
            bool(cfg.speed_floor),  # 0 is no floor, as None is
            cfg.weight_code_skill       > 0.0,
            cfg.weight_general_skill    > 0.0,
            cfg.weight_TTFT             > 0.0,
            cfg.weight_speed            > 0.0,
            cfg.weight_nonlocal_penalty > 0.0,
        ])
        if wants_multi and strategy_name == SelectionStrategy.CHEAPEST.value:
            strategy_name = "multi_objective"

        self._last_strategy = strategy_name

        winner              = self._strategies[strategy_name](eff, ctx)
        self._selected      = winner
        self._candidates_after_filter = eff
        for mi in self._candidates_after_filter:
            mi.meta["filter_reasons"] = reasons_map.get(mi.name, [])
        self._after_selection(winner.name, winner.provider)

    def refresh_selection(self) -> None:
        """Re-run selection from the config last passed to apply_config()."""
        if self._base_config is None:
            raise RuntimeError("refresh_selection() called before apply_config().")
        # The caller's config, not the resolved one: resolving may have forced
        # only_local_models=True while offline, which must not stick.
        self.apply_config(self._base_config)

    def get_config(self) -> LLMConfig:
        """Return a copy of the current config (or default if none applied yet)."""
        if self._config is None:
            # Return a default config if none applied yet.
            return LLMConfig()
        return replace(self._config)

    def register_strategy(self, name: str, fn: StrategyFn) -> None:
        """Register a custom strategy for model selection."""
        self._strategies[name] = fn

    def _strategy_name(self, strategy: SelectionStrategy | str) -> str:
        """
        Return the name that a strategy is registered under.

        Args:
            strategy: The strategy, or its name.

        Raises:
            ValueError: If none is registered under the name.
        """
        name = strategy.value if isinstance(strategy, SelectionStrategy) else str(strategy)
        if name not in self._strategies:
            raise ValueError(f"Unknown strategy: {name}")
        return name

    def _register_builtin_strategies(self) -> None:
        """Define built-in strategies for model selection."""

        def cheapest(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
            """Cheapest model among candidates, ignoring any other factors."""
            return min(cands, key=lambda m: m.estimate_cost(ctx.tokens_in, ctx.tokens_out))

        def context_then_price(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
            """Context-aware selection, then price."""
            # cands already filtered by context; cheapest among them
            return min(cands, key=lambda m: m.estimate_cost(ctx.tokens_in, ctx.tokens_out))

        def code_skill_then_price(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
            """Highest code skill, then cheapest among those. Unknown skill ranks last."""
            def key(m: ModelInfo) -> tuple[bool, float, float]:
                """Key function for code_skill-then-price strategy."""
                return (m.code_skill is None, -(m.code_skill or 0.0), m.estimate_cost(ctx.tokens_in, ctx.tokens_out))
            return min(cands, key=key)

        def general_skill_then_price(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
            """Highest general skill, then cheapest among those. Unknown skill ranks last."""
            def key(m: ModelInfo) -> tuple[bool, float, float]:
                """Key function for general_skill-then-price strategy."""
                return (m.general_skill is None, -(m.general_skill or 0.0), m.estimate_cost(ctx.tokens_in, ctx.tokens_out))
            return min(cands, key=key)

        def lowest_TTFT(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
            """
            Lowest TTFT (Time To First Token) among candidates.
            Treat unknown TTFT as worst; tie-break by price.
            """
            def key(m: ModelInfo) -> tuple[float, float]:
                """Key function for lowest_TTFT strategy."""
                TTFT = m.TTFT if m.TTFT is not None else float("inf")
                return (TTFT, m.estimate_cost(ctx.tokens_in, ctx.tokens_out))
            return min(cands, key=key)

        def fastest(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
            """
            Fastest model among candidates.
            Highest speed is best; unknown speed is worst; tie-break by price.
            """
            def key(m: ModelInfo) -> tuple[float, float]:
                """Key function for fastest strategy."""
                sp = m.speed if m.speed is not None else -1.0
                # We invert for max; min() will prefer higher speed by sorting negative
                return (-sp, m.estimate_cost(ctx.tokens_in, ctx.tokens_out))
            return min(cands, key=key)

        def smallest(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
            """Model with fewest parameters among candidates."""
            return min(cands, key=lambda m: m.parameters)

        def multi_objective(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
            """Using multiple preferences and weights, choose the best-fit model."""
            cfg = ctx.extras.get("config") or self._config or LLMConfig()

            # Group stats for normalization
            costs     = [m.estimate_cost(cfg.assumed_prompt_tokens,
                                         cfg.assumed_output_tokens) for m in cands]
            max_cost  = max(costs) if costs else 1.0

            TTFTs     = [m.TTFT for m in cands if m.TTFT is not None]
            max_TTFT  = max(TTFTs) if TTFTs else 1.0

            speeds    = [m.speed for m in cands if m.speed is not None]
            max_speed = max(speeds) if speeds else 1.0

            def skill_penalty(values: list[float | None]) -> Callable[[float | None], float]:
                """Return a penalty function scaled to the pool's known values of one skill."""
                known = [v for v in values if v is not None]
                if not known:
                    return lambda v: 0.0
                low, high = min(known), max(known)

                def scaled(v: float) -> float:
                    """Penalty for a known value: 0 for the pool's best, 1 for its worst."""
                    return 1.0 - ((v - low) / (high - low) if high > low else 1.0)

                median = statistics.median(scaled(v) for v in known)
                return lambda v: median if v is None else scaled(v)

            code_penalty    = skill_penalty([m.code_skill    for m in cands])
            general_penalty = skill_penalty([m.general_skill for m in cands])

            def key(m: ModelInfo) -> float:
                """Key function for multi-objective optimization."""
                # No cap is applied here: _pool_of() leaves out what costs more than max_estimated_cost. This only warns.
                est_cost = m.estimate_cost(cfg.assumed_prompt_tokens, cfg.assumed_output_tokens)
                if cfg.max_estimated_cost is not None and est_cost > cfg.max_estimated_cost:
                    logging.warning("multi_objective: candidate %s excluded by max_estimated_cost=%.6g despite the fact that _selection_pool() should have filtered it out. est_cost=%.6g", m.name, cfg.max_estimated_cost, est_cost)

                # Normalized penalties (0=best)
                cost_pen = est_cost / max_cost if max_cost > 0 else 0.0

                if m.TTFT is not None and max_TTFT > 0:
                    TTFT_pen = m.TTFT / max_TTFT
                else:
                    TTFT_pen = 1.0  # unknown => mild penalty if weighted

                if m.speed is not None and max_speed > 0:
                    speed_pen = 1.0 - (m.speed / max_speed)  # higher speed => lower penalty
                else:
                    speed_pen = 1.0  # unknown speed

                code_pen = code_penalty(m.code_skill)
                gen_pen  = general_penalty(m.general_skill)
                nonlocal_pen = 0.0 if m.is_local else 1.0

                # Optional floor on speed (soft penalty, not exclusion)
                if cfg.speed_floor:
                    if m.speed is None:
                        speed_pen += 1.0
                    elif m.speed < cfg.speed_floor:
                        # Scale the penalty relative to how far below the floor to avoid a hard jump:
                        speed_pen += (cfg.speed_floor - m.speed) / max_speed if max_speed else 1.0

                score = (  cfg.weight_price            * cost_pen
                         + cfg.weight_TTFT             * TTFT_pen
                         + cfg.weight_speed            * speed_pen
                         + cfg.weight_code_skill       * code_pen
                         + cfg.weight_general_skill    * gen_pen
                         + cfg.weight_nonlocal_penalty * nonlocal_pen)
                return score

            return min(cands, key=key)

        self._strategies[SelectionStrategy.CHEAPEST.value]                 = cheapest
        self._strategies[SelectionStrategy.CONTEXT_THEN_PRICE.value]       = context_then_price
        self._strategies[SelectionStrategy.CODE_SKILL_THEN_PRICE.value]    = code_skill_then_price
        self._strategies[SelectionStrategy.GENERAL_SKILL_THEN_PRICE.value] = general_skill_then_price
        self._strategies[SelectionStrategy.LOWEST_TTFT.value]              = lowest_TTFT
        self._strategies[SelectionStrategy.FASTEST.value]                  = fastest
        self._strategies[SelectionStrategy.SMALLEST.value]                 = smallest
        self._strategies["multi_objective"]                                = multi_objective

    def list_candidates(self, with_reasons: bool = False) -> list[ModelInfo]:
        """
        Return the candidate list after filtering.
        If with_reasons=True, include 'filter_reasons' in meta where applicable.
        """
        res = [replace(mi, meta=dict(mi.meta)) for mi in self._candidates_after_filter]  # deep-copy meta
        if not with_reasons:
            for mi in res:
                mi.meta.pop("filter_reasons", None)
        return res

    def _selection_pool(self, cfg: LLMConfig, *, with_cooling: bool = False,
                        floored: bool = True) -> tuple[list[ModelInfo], SelectionContext, dict[str, list[str]]]:
        """
        Build the effective candidate pool and SelectionContext for a given config.

        Models that are cooling down after a failure are left out, unless with_cooling is set or no other is
        left. The reasons then still say that they are cooling down. With floored=False, speed_floor leaves no
        model out: it decides which model is selected, not who may stand in.
        """
        raw_candidates = [self._build_model_info(m, cfg) for m in cfg.candidate_models]
        ctx = SelectionContext(
            tokens_in=cfg.assumed_prompt_tokens,
            tokens_out=cfg.assumed_output_tokens,
            min_context_tokens=cfg.min_context_tokens,
            require_local=cfg.only_local_models,
            require_cleared=cfg.only_cleared_models,
            # The config being selected for, which may be a temporary one built
            # by alternative_model rather than the applied config.
            extras={"config": cfg},
        )
        try:
            eff, reasons_map = self._pool_of(raw_candidates, ctx, cfg, with_cooling=with_cooling, floored=floored)
        except RuntimeError as nothing_left:
            try:
                eff, reasons_map = self._pool_of(raw_candidates, ctx, cfg, with_cooling=True, floored=floored)
            except RuntimeError:
                raise nothing_left from None
            _, resting  = self._filter_candidates(raw_candidates, ctx)
            reasons_map = {name: list(dict.fromkeys(resting[name] + why)) for name, why in reasons_map.items()}
        return eff, ctx, reasons_map

    def _pool_of(self, raw_candidates: list[ModelInfo], ctx: SelectionContext, cfg: LLMConfig, *,
                 with_cooling: bool, floored: bool) -> tuple[list[ModelInfo], dict[str, list[str]]]:
        """
        Return the candidates that a config leaves, and the reasons per model name.

        Raises:
            RuntimeError: None is left.
        """
        eff, reasons_map = self._filter_candidates(raw_candidates, ctx, with_cooling=with_cooling)
        # An unknown price is not a price of zero: leave the model out, or cost it at the highest
        # known prices. A local model's zero price says nothing about what a remote one costs.
        priced = [m for m in eff if not m.is_local and not m.meta.get("price_unknown")]
        if cfg.allow_unknown_price and priced:
            # The prices that hold for a prompt of the assumed length.
            prices   = [prices_at(cfg.assumed_prompt_tokens, m.input_cost_per_token, m.output_cost_per_token, m.price_tiers)
                        for m in priced]
            max_in   = max(price_in  for price_in, _  in prices)
            max_out  = max(price_out for _, price_out in prices)
            eff      = [replace(m, input_cost_per_token=max_in, output_cost_per_token=max_out, price_tiers=(), meta=dict(m.meta))
                        if m.meta.get("price_unknown") else m
                        for m in eff]
        else:
            for m in raw_candidates:
                if m.meta.get("price_unknown"):
                    reasons_map[m.name].append("unknown_price")
            eff = [m for m in eff if not m.meta.get("price_unknown")]
        if cfg.max_estimated_cost is not None and eff:
            capped = [
                m for m in eff
                if m.estimate_cost(cfg.assumed_prompt_tokens, cfg.assumed_output_tokens) <= cfg.max_estimated_cost
            ]
            if capped:
                eff = capped
            else:
                # Helpful failure: the cap is below the cheapest candidate
                cheapest      = min(eff, key=lambda m: m.estimate_cost(cfg.assumed_prompt_tokens,
                                                                       cfg.assumed_output_tokens))
                cheapest_cost = cheapest.estimate_cost(cfg.assumed_prompt_tokens,
                                                       cfg.assumed_output_tokens)
                raise RuntimeError(
                    f"No candidates under max_estimated_cost={cfg.max_estimated_cost:.6g}. "
                    f"Cheapest is '{cheapest.name}' at ~${cheapest_cost:.4g} "
                    f"for assumed_in={cfg.assumed_prompt_tokens}, assumed_out={cfg.assumed_output_tokens}."
                )
        if floored and cfg.speed_floor:
            tmp = [m for m in eff if _reaches_floor(m, cfg.speed_floor)]
            if tmp:
                eff = tmp
        if not eff:
            sample = dict(list(reasons_map.items())[:5])
            by_policy = ""
            if self._uncleared and not self._entries and self._policy is not None:
                by_policy = (f"The cleared policy in {self._policy.source} clears no model of "
                             f"{', '.join(self._uncleared)}, and only_cleared_models is set. ")
            raise RuntimeError(
                f"No candidates available after filtering. {by_policy}"
                f"candidates={len(raw_candidates)}; reasons_sample={sample}. "
                "Check allow_local_models, min_context_tokens, assumed_prompt_tokens, assumed_output_tokens, candidate_models, and provider availability."
            )
        return eff, reasons_map

    # Use overloads to indicate the different return types based on return_reasons to appease mypy.
    @overload
    def alternative_model(self, *, strategy: SelectionStrategy | str,
                          return_reasons: Literal[True],
                          **cfg_overrides: Any) -> tuple[ModelInfo, dict[str, list[str]]]:
        """Overload: return (ModelInfo, reasons_map) when return_reasons=True."""
        ...

    @overload
    def alternative_model(self, *, strategy: SelectionStrategy | str,
                          return_reasons: Literal[False] = False,  # This shows the default value for return_reasons is False
                          **cfg_overrides: Any) -> ModelInfo:
        """Overload: return ModelInfo when return_reasons=False (default)."""
        ...

    def alternative_model(self, *, strategy: SelectionStrategy | str,
                          return_reasons: bool = False, **cfg_overrides: Any) -> ModelInfo | tuple[ModelInfo, dict[str, list[str]]]:
        """
        Return the best candidate under a given strategy using a TEMPORARY config
        built from the config last passed to apply_config() + partial overrides
        (e.g., only_local_models=True), WITHOUT mutating the current selection or
        anything else that the applied config has loaded.

        An override can also widen the choice, such as hosts=[...] or
        only_cleared_models=False. What may be sent to is still up to the applied
        config. A paid availability probe is made only if both configs ask for it.

        Args:
            strategy:        SelectionStrategy enum or string name of a registered strategy.
            return_reasons:  If True, return a tuple (ModelInfo, reasons_map) where
                             reasons_map is a dict of model name -> list of filter reasons.
            **cfg_overrides: Partial overrides to apply to that config, or to
                             LLMConfig() if there is none (e.g., only_local_models=True).

        Returns:
            The selected ModelInfo, or (ModelInfo, reasons_map) if return_reasons is True.

        Raises:
            ValueError:   If the strategy is unknown, if overrides are invalid, or if a bare model id
                          in the config is offered by several active hosts.
            RuntimeError: If no candidate is left.
        """
        # The caller's config, not the resolved one, whose candidates are those that it left over.
        base_cfg = self._base_config or LLMConfig()
        # apply partial overrides
        try:
            tmp_cfg = replace(base_cfg, **cfg_overrides)
            _check_rate_limits(tmp_cfg)
        except TypeError as e:
            raise ValueError(f"Invalid override(s): {e}")
        before = {name: getattr(self, name) for name in _SET_BY_LOADING}
        try:
            tmp_cfg  = self._resolve_config(tmp_cfg)
            # Build pool (handles forced-local inside)
            eff, ctx, reasons_map = self._selection_pool(tmp_cfg)
        finally:
            # The temporary config may have loaded other models, such as uncleared ones, or another catalogue.
            for attribute, value in before.items():
                setattr(self, attribute, value)
        winner = self._strategies[self._strategy_name(strategy)](eff, ctx)
        return (winner, reasons_map) if return_reasons else winner

    def describe_selection(self) -> dict[str, Any]:
        """Describe the current model selection."""
        chosen = self._selected
        cfg    = self._config or LLMConfig()
        if chosen is None:
            return {
                "chosen_model" : None,
                "provider"     : None,
                "strategy"     : getattr(self, "_last_strategy", str(cfg.selection_strategy)),
                "explanation"  : "No selection computed yet. Call apply_config().",
            }
        scores     = self._scores or ScoresData()
        limits     = self._limits_of({mi.name: self._row_of(mi.name) for mi in self._candidates_after_filter}, cfg)
        considered = []
        for mi in self._candidates_after_filter:
            meta: dict[str, Any] = {"filter_reasons": mi.meta.get("filter_reasons", [])}
            if mi.meta.get("price_unknown"):
                meta["price_unknown"] = True  # the prices shown were imputed
            considered.append({
                "name"                  : mi.name,
                "provider"              : mi.provider,
                "context_window"        : mi.context_window,
                "input_cost_per_token"  : mi.input_cost_per_token,
                "output_cost_per_token" : mi.output_cost_per_token,
                "code_skill"            : mi.code_skill,
                "general_skill"         : mi.general_skill,
                "code_skill_source"     : mi.code_skill_source,
                "general_skill_source"  : mi.general_skill_source,
                "code_skill_metric"     : mi.meta.get("code_skill_metric"),
                "TTFT"                  : mi.TTFT,
                "speed"                 : mi.speed,
                "speed_source"          : mi.speed_source,
                "estimated_cost"        : mi.estimate_cost(cfg.assumed_prompt_tokens,
                                                           cfg.assumed_output_tokens),
                "available"             : mi.available,
                "local"                 : mi.is_local,
                "runtime"               : mi.runtime,
                "source"                : mi.meta.get("source"),  # of the catalogue fields
                "lab_source"            : mi.meta.get("lab_source"),
                "rate_limit"            : _rate_limit(limits[mi.name]),  # as of now, unlike the rest
                "meta"                  : meta,
            })
        return {
            "chosen_model"   : chosen.name,
            "provider"       : chosen.provider,
            "context_window" : chosen.context_window,
            "estimated_cost" : chosen.estimate_cost(cfg.assumed_prompt_tokens,
                                                    cfg.assumed_output_tokens),
            "strategy"       : getattr(self, "_last_strategy", str(cfg.selection_strategy)),
            "weights"        : {
                "price"               : cfg.weight_price,
                "code_skill"          : cfg.weight_code_skill,
                "general_skill"       : cfg.weight_general_skill,
                "TTFT"                : cfg.weight_TTFT,
                "speed"               : cfg.weight_speed,
                "nonlocal_penalty"    : cfg.weight_nonlocal_penalty,
            },
            "prefs": {
                "prefer_code"         : cfg.prefer_code,
                "prefer_low_TTFT"     : cfg.prefer_low_TTFT,
                "prefer_local"        : cfg.prefer_local,
                "max_estimated_cost"  : cfg.max_estimated_cost,
                "speed_floor"         : cfg.speed_floor,
                "provider_filter"     : cfg.provider_filter,
                "model_filter"        : cfg.model_filter,
                "only_local_models"   : cfg.only_local_models,
                "only_cleared_models" : cfg.only_cleared_models,
            },
            "considered"     : considered,
            "catalogue"      : _layer_facts(self._catalogue),
            "scores"         : {
                "epoch"               : _layer_facts(scores.epoch),
                "benchmarks"          : _layer_facts(scores.benchmarks),
            },
        }

    def complete(self, prompt: str, system_message: str = "", model: str | None = None,
                 temperature: float | None = None, max_tokens: int | None = None) -> Completion:
        """
        Send a prompt to a model, and to the next best ones if it fails; say who answered and what it cost.

        The other candidates are those of the applied config, best first under its strategy. A model
        whose limits are known to be too small for the prompt is left out. If the requested model is being
        left alone after an earlier failure, a warning says so when another one is asked instead. If no model
        answers, those that are about to be usable again are waited for. If there was none to ask at all, one
        that is being left alone is asked once. The policy file is not read again, and the selected model stays
        the same.

        Without an applied config, name a model. It is then the only one asked, by its name as given; where
        only_cleared_models is on by default it is refused.

        Args:
            prompt:         The user prompt to send.
            system_message: The system message to include; none is sent if it is empty.
            model:          A canonical name ("openai/gpt-5-mini"), or a bare id that one active host
                            offers. A deprecated model is used with a warning; with only_cleared_models,
                            only if the config names it. Any other name is sent as given, with a
                            warning, which suggests a loaded model if one has a similar name. None means
                            the selected model.
            temperature:    Sampling temperature; None means LLMConfig.default_temperature. Left out, with
                            one warning per model, if the catalogue says that the model does not accept one.
                            LiteLLM may also drop it, silently, for a model that it knows does not.
            max_tokens:     Maximum tokens to generate in the response; None means LLMConfig.max_tokens. It is
                            cut to what each model has room for.

        Returns:
            The reply, and how it was got.

        Raises:
            ImportError:     If the requested model is remote, it is asked, and LiteLLM is not installed. Another
                             remote model that would stand in counts as one whose host was not reached.
            NotClearedError: If only_cleared_models is set and a model that is to be asked is not loaded and
                             cleared, or its requests cannot be kept to its cleared host and that host's
                             own key. No other model stands in for it.
            FailoverError:   If no model answered (a RuntimeError). It lists every request, and says what was
                             left alone and why.
            RuntimeError:    If no model is named and none is selected.
            ValueError:      If the prompt is empty, if by emmykit's own count it does not fit the requested
                             model, or if several active hosts offer the bare model id.
        """
        began = time.monotonic()
        if prompt is None:
            raise ValueError("prompt must not be None")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        cfg = self._config or LLMConfig()
        if model is None:
            if self._selected is None:
                raise RuntimeError("No model is selected: call apply_config() first, or name a model.")
            model = self._selected.name
        asked_tokens = cfg.max_tokens          if max_tokens  is None else max_tokens
        asked_temp   = cfg.default_temperature if temperature is None else temperature
        messages: tuple[Mapping[str, str], ...] = ({"role": "user", "content": prompt},)
        if system_message:
            messages = ({"role": "system", "content": system_message}, *messages)
        requested = self._named_in_call(model)
        if self._silent_server_of(requested) is not None and self._find_late_servers():
            requested = self._named_in_call(model)

        fitted: dict[str, tuple[int, int]] = {}  # by model, as counting a long prompt takes time
        prepared:                 set[str] = set()  # models
        reserved:     dict[str, int | None] = {}  # by model: the row in the rate log of a request that is about to be made

        def fit(name: str) -> tuple[int, int]:
            """Return the prompt's tokens and the room for a reply; ValueError if the prompt does not fit."""
            if name not in fitted:
                fitted[name] = self._fit_to_model(messages, name, asked_tokens)
            return fitted[name]

        def prepare(name: str, may_wait: float) -> float:
            """Make sure that a request may be sent, wait until the rate limits allow it, and say how long that took."""
            self._assert_sendable(name)
            tokens_in, room = fit(name)
            waited = 0.0
            if not self._lacks_litellm(name):  # else nothing will be sent, so there is nothing to wait for or to log
                waited, reserved[name] = self._throttle_if_needed(
                    provider=self._logged_provider(name),
                    model=name,
                    tokens_in=tokens_in,
                    tokens_out=room,
                    may_wait=may_wait,
                )
            if name not in prepared:  # not a retry
                if name != requested and not prepared:  # the engine passes over the first one only if it is cooling
                    self._warn_passed_over(requested, name)
                if room < asked_tokens:
                    logging.warning("Clamped max_tokens from %d to %d to fit %s", asked_tokens, room, name)
                prepared.add(name)
            return waited

        def attempt(name: str) -> Reply:
            """Make one request, and settle its reservation."""
            reservation = reserved.pop(name, None)  # at once: a row may be settled once only, as its id is used again
            try:
                silent = self._silent_server_of(name)
                if silent is not None:  # nothing else can serve the model, and only a server that answers says more of it
                    raise TransientError(f"the local server {silent.name} does not answer", connection=True, timed_out=True)
                row     = self._row_of(name)
                room    = fit(name)[1]
                request = self._request_for(name, messages, max_tokens=room,
                                            timeout=_time_limit(cfg.request_timeout, room,
                                                                local=row is not None and row.is_local),
                                            temperature=self._temperature_for(name, asked_temp))
                transport = self._transport_for(request.host)
                self._assert_sendable(name)  # again, as the throttle can have waited for a minute
            except BaseException:  # nothing was sent
                self._release(reservation)
                raise
            sent = time.monotonic()
            try:
                reply = transport.send(request)
            except ImportError as error:
                self._release(reservation)
                if name == requested:
                    raise
                # The caller did not ask for this one, and a local model may still answer. Nothing was sent, so it
                # takes no place among the models that are asked.
                raise _LibraryMissingError(" ".join(str(error).split()), connection=True, timed_out=True) from None
            except TransportError as error:
                self._settle(name, reservation, error)
                raise
            self._settle(name, reservation, reply, seconds=time.monotonic() - sent)
            return reply

        # A refusal and a prompt that does not fit are found before each request too. But the engine passes
        # over a model that is cooling down, and what the caller is told must not depend on that.
        self._assert_sendable(requested)
        if self._row_of(requested) is None and self._silent_server_of(requested) is None:
            logging.warning("Model %s is not in the catalogue as loaded; sending it as given%s", requested,
                            self._did_you_mean(requested))
        elif requested not in self._entries and requested not in self._deprecated_warned:
            logging.warning("Model %s is deprecated, and may stop working; it is used because it was named", requested)
            self._deprecated_warned.add(requested)
        fit(requested)

        try:
            name, reply, attempts = run_failover(
                self._failover_candidates(requested, fit),
                attempt,
                cooldowns=self._cooldowns,
                max_candidates=cfg.max_failover_candidates,
                retries=cfg.retries_per_model,
                max_wait=cfg.rate_retry_max_wait,
                sleep=time.sleep,
                clock=time.monotonic,
                prepare=prepare,
                last_resort=self._last_resort(requested, fit),
            )
        finally:
            # attempt() takes a reservation out before it does anything, so what is left was never sent.
            for reservation in reserved.values():
                self._release(reservation)
        if reply.finish_reason == "length":
            self._warn_cut_off(name, fit(name)[1], empty=not (reply.text or "").strip())
        row = self._row_of(name)
        return Completion(
            text=reply.text,
            model=name,
            host=row.host if row is not None else "",
            finish_reason=reply.finish_reason,
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
            cost=self._cost_of(row, reply),
            seconds=time.monotonic() - began,
            attempts=attempts,
        )

    def send_prompt(self, prompt: str, system_message: str,
                    model: str, temperature: float,
                    max_tokens: int = 1000) -> str:
        """
        Send a prompt+system message to the specified model, return the text response.

        This is complete(...).text: see complete() for the arguments, for what happens when the
        model fails, and for the errors raised.

        Args:
            prompt:         The user prompt to send.
            system_message: The system message to include.
            model:          A canonical name ("openai/gpt-5-mini"), or a bare id that one active host offers.
            temperature:    Sampling temperature.
            max_tokens:     Maximum tokens to generate in the response.

        Returns:
            The text response from the model that answered.
        """
        return self.complete(prompt, system_message, model, temperature, max_tokens).text

    # ====================================================
    # overridable hooks (tiny, intentional)
    # ====================================================

    def _default_candidate_models(self) -> list[str]:
        """Return the names of every loaded model, remote and local."""
        return list(self.model_info.keys())

    def _after_selection(self, model: str, provider: str) -> None:
        """Optional hook for telemetry/logging; default no-op."""
        if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("Selected model %s (%s)", model, provider)

    # ====================================================
    # internals
    # ====================================================

    def _failover_candidates(self, requested: str, fit: Callable[[str], object]) -> Iterator[tuple[str, str]]:
        """
        Yield the models to ask, with their hosts: the requested one, then the others from best to worst.

        Args:
            requested: The requested model's canonical name.
            fit:       Raises ValueError for a model that the prompt does not fit; it is left out.
        """
        yield requested, self._account_host(requested)
        if self._config is None:
            return
        others = [name for name in self._config.candidate_models if name != requested]
        if not others:  # the config names no other model, so there is nothing to explain
            return
        try:
            # The engine passes over what is cooling down, and says which model is usable again first.
            pool, ctx, _ = self._selection_pool(self._config, with_cooling=True, floored=False)
            pool         = [mi for mi in pool if mi.name != requested]
            if not pool:  # selecting without the requested model raises what rules out the others
                self._selection_pool(replace(self._config, candidate_models=others), with_cooling=True, floored=False)
        except RuntimeError as e:
            logging.warning("No other model can stand in for %s: %s", requested, e)
            return
        yield from self._best_first(pool, ctx, fit)

    def _last_resort(self, requested: str, fit: Callable[[str], object]) -> Iterator[tuple[str, str]]:
        """
        Yield the local models with their hosts, from best to worst, before a call gives up.

        Declared servers that had not answered are looked for again first. Those models that are candidates
        anyway are offered here too, as the call may be about to end before their turn.

        Args:
            requested: The requested model's canonical name.
            fit:       Raises ValueError for a model that the prompt does not fit; it is left out.
        """
        self._find_late_servers()
        if self._config is None:
            return
        local = [name for name in self._config.candidate_models
                 if name != requested and name in self._entries and self._entries[name].is_local]
        if not local:
            return
        try:
            pool, ctx, _ = self._selection_pool(replace(self._config, candidate_models=local), with_cooling=True,
                                                floored=False)
        except RuntimeError as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("No local model can stand in for %s: %s", requested, e)
            return
        yield from self._best_first(pool, ctx, fit)

    def _best_first(self, pool: list[ModelInfo], ctx: SelectionContext,
                    fit: Callable[[str], object]) -> Iterator[tuple[str, str]]:
        """
        Yield the models of a pool with their hosts, from best to worst.

        Those that reach the config's speed_floor come first, then the others. In each of the two groups the
        strategy is applied again and again to those that are left, so any strategy can be used. It ends the
        ranking of the group by failing, or by returning something that is not among them.

        Args:
            pool: The models.
            ctx:  What the strategy is told.
            fit:  Raises ValueError for a model that the prompt does not fit; it is left out.
        """
        strategy = self._strategies.get(self._last_strategy) or self._strategies[SelectionStrategy.CHEAPEST.value]
        floor    = self._config.speed_floor if self._config is not None else None
        groups   = [pool]
        if floor:
            groups = [[mi for mi in pool if _reaches_floor(mi, floor)],
                      [mi for mi in pool if not _reaches_floor(mi, floor)]]
        for group in groups:
            while group:
                try:
                    winner = strategy(group, ctx).name
                except Exception as e:  # a strategy of the caller's
                    logging.warning("Strategy %s ranked no more models: %s", self._last_strategy, type(e).__name__)
                    break
                if all(mi.name != winner for mi in group):
                    logging.warning("Strategy %s ranked no more models: it returned %r, which is not a candidate",
                                    self._last_strategy, winner)
                    break
                group = [mi for mi in group if mi.name != winner]
                try:
                    fit(winner)
                except ValueError:
                    continue
                yield winner, self._account_host(winner)

    def _warn_passed_over(self, requested: str, instead: str) -> None:
        """
        Warn that the requested model is not asked, as it or its host was cooling down when its turn came.

        Args:
            requested: The requested model's canonical name.
            instead:   The model that is asked instead.
        """
        left   = max(self._cooldowns.model_left(requested), self._cooldowns.host_left(self._account_host(requested)))
        if math.isinf(left):
            period = "is left alone for the rest of this session"
        elif left > 0:
            period = f"is left alone for the next {math.ceil(left)} s"
        else:  # the other model had to wait for the throttle meanwhile
            period = "was left alone until now"
        logging.warning("Model %s %s, because it or its host failed; asking %s instead", requested, period, instead)

    def _warn_cut_off(self, name: str, max_tokens: int, *, empty: bool) -> None:
        """
        Warn that an answer ended at its limit.

        Args:
            name:       The model's canonical name.
            max_tokens: The limit.
            empty:      Whether there is no text at all.
        """
        if empty:
            logging.warning("Model %s spent its whole limit of max_tokens=%d before it answered, so the text is empty; "
                            "raise max_tokens", name, max_tokens)
        else:
            logging.warning("The answer of model %s is cut off at its limit of max_tokens=%d; raise max_tokens to get "
                            "all of it", name, max_tokens)

    def _account_host(self, name: str) -> str:
        """Return the host that a model's failures are held against; outside the catalogue, LiteLLM's provider prefix."""
        row = self._row_of(name)
        return row.host if row is not None else name.partition("/")[0]

    def _transport_for(self, host: HostInfo | None) -> Transport:
        """
        Return the first transport that handles a host.

        Raises:
            RequestRejectedError: None does.
        """
        for transport in self._transports:
            if transport.handles(host):
                return transport
        raise RequestRejectedError(f"No transport handles the host {host.id if host else 'of this model'}; nothing was sent")

    def _lacks_litellm(self, name: str) -> bool:
        """
        Say whether requests to a model need LiteLLM, and it is not installed.

        Args:
            name: The model's canonical name.
        """
        row       = self._row_of(name)
        host      = self._hosts[row.host] if row is not None else None
        transport = next((transport for transport in self._transports if transport.handles(host)), None)
        return isinstance(transport, LiteLLMTransport) and not transport.is_installed()

    def _request_for(self, name: str, messages: Sequence[Mapping[str, str]], *, max_tokens: int = 1,
                     temperature: float | None = None, timeout: float = 1.0, pinned: bool = False) -> Request:
        """
        Describe a request to a model; the defaults are for a request that is only to be counted.

        It is pinned to the host's own address if the applied config is strict, or if `pinned` is set.
        """
        row      = self._row_of(name)
        endpoint = self._endpoints.get(row.host) if row is not None else None
        return Request(
            model=name,
            messages=tuple(messages),
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            row=row,
            host=self._hosts[row.host] if row is not None else None,
            api_key=endpoint.api_key if endpoint is not None else None,
            pin_address=pinned or (self._config or LLMConfig()).only_cleared_models,
        )

    def _temperature_for(self, name: str, temperature: float) -> float | None:
        """
        Return the temperature to send to a model: None, logged once per model, if it is known not to accept one.

        Args:
            name:        The model's canonical name.
            temperature: The temperature asked for.
        """
        row = self._row_of(name)
        if row is None or row.accepts_temperature is not False:  # None = unknown
            return temperature
        if name not in self._temperature_warned:
            logging.warning("Model %s does not accept a temperature; it is left out of the requests", name)
            self._temperature_warned.add(name)
        return None

    def _fit_to_model(self, messages: Sequence[Mapping[str, str]], name: str, max_tokens: int) -> tuple[int, int]:
        """
        Count a prompt, and cut the length of the reply to what a model has room for.

        Args:
            messages:   The prompt.
            name:       The model's canonical name. A limit that is not known does not count.
            max_tokens: The longest reply asked for.

        Returns:
            The tokens of the prompt, and the longest reply to ask for.

        Raises:
            ValueError: The prompt does not fit.
        """
        tokens_in = self._count_chat_tokens(messages, name)
        row       = self._row_of(name)
        if row is None:
            return tokens_in, max_tokens
        if row.max_input and tokens_in > row.max_input:
            raise ValueError(f"Prompt+system ({tokens_in} toks) exceeds the {row.max_input} token input limit of {name}.")
        if row.context and tokens_in >= row.context:
            raise ValueError(f"Prompt+system ({tokens_in} toks) fully occupies the {row.context} token window for {name}.")
        room = min(max_tokens, row.max_output or max_tokens)
        if row.context:
            room = min(room, row.context - tokens_in)
        return tokens_in, room

    def _cost_of(self, row: CatalogueEntry | None, reply: Reply) -> float | None:
        """Return what a reply cost in USD: 0.0 from a local model, None if a price or a count is unknown."""
        if row is None or not row.price_known:
            return None
        if row.is_local:
            return 0.0
        # A caller's own transport can give anything, and the reply is paid for.
        if not isinstance(reply.tokens_in, (int, float)) or not isinstance(reply.tokens_out, (int, float)):
            return None
        return row.cost_of(reply.tokens_in, reply.tokens_out)

    def _canonical(self, name: str) -> str:
        """
        Return the canonical name of the loaded model that a name means.

        Args:
            name: A canonical name, or a bare model id.

        Returns:
            The canonical name, or the input unchanged if no loaded model matches.

        Raises:
            AmbiguousModelError: Several active hosts offer the bare id (a ValueError).
        """
        try:
            return Catalogue(hosts=self._hosts, entries=self._entries, family_labs={}).resolve(name).name
        except KeyError:
            return name
        except AmbiguousModelError:
            # A server that came up late must not change what a program's bare id means, or make it an error.
            before = [key for key, row in self._entries.items() if row.model_id == name and key not in self._found_late]
            if len(before) != 1:
                raise
            return before[0]

    def _named_in_call(self, name: str) -> str:
        """
        Return the canonical name of the model that a name in a call means.

        A bare id means a loaded model if there is one, before a deprecated one that is not loaded.

        Args:
            name: A canonical name, or a bare model id.

        Returns:
            The canonical name, or the input unchanged if nothing is known of the model; see _row_of().

        Raises:
            AmbiguousModelError: Several active hosts offer the bare id (a ValueError).
        """
        if self._row_of(name) is not None:
            return name
        loaded = self._canonical(name)
        if loaded != name or self._catalogue is None:
            return loaded
        alike = {key: row for key, row in self._catalogue.entries.items()
                 if row.model_id == name and self._row_of(key) is not None}
        try:
            return Catalogue(hosts=self._hosts, entries=alike, family_labs={}).resolve(name).name
        except KeyError:
            return name

    def _row_of(self, name: str) -> CatalogueEntry | None:
        """
        Return what is known of a model that a call may be sent to.

        Args:
            name: The model's canonical name.

        Returns:
            The row of a loaded model or, outside strict mode, of a deprecated chat model of an active
            host, which is not loaded unless the config names it. None for any other name.
        """
        row = self._entries.get(name)
        if row is not None or self._catalogue is None or (self._config or LLMConfig()).only_cleared_models:
            return row
        row = self._catalogue.entries.get(name)
        return row if row is not None and row.host in self._hosts and row.is_deprecated and row.is_chat else None

    def _is_known(self, name: str) -> bool:
        """Say whether a canonical name, or a bare model id, is that of a model in the catalogue, loaded or not."""
        rows = {**(self._catalogue.entries if self._catalogue is not None else {}), **self._entries}
        return name in rows or any(row.model_id == name for row in rows.values())

    def _did_you_mean(self, name: str) -> str:
        """
        Suggest the loaded model that a mistyped name most likely means.

        A name that starts with something other than a host, as "azure/gpt-5-mini" does, may be a route that only
        LiteLLM knows, so nothing is suggested for it.

        Args:
            name: A canonical name, or a bare model id.

        Returns:
            The end of a sentence, such as ". Did you mean openai/gpt-5-mini?"; "" if the name is that of a known
            model, or like none that is loaded.
        """
        if self._is_known(name):
            return ""
        prefix, slash, wanted = name.casefold().partition("/")
        hosts = {row.host for row in self._entries.values()}
        if slash:
            hosts = set(difflib.get_close_matches(prefix, sorted(hosts), n=1, cutoff=_LIKE_A_HOST))
        else:
            wanted = prefix
        names = {row.model_id.casefold(): key for key, row in sorted(self._entries.items()) if row.host in hosts}
        alike = difflib.get_close_matches(wanted, names, n=1, cutoff=_LIKE_A_MODEL)
        return f". Did you mean {names[alike[0]]}?" if alike else ""

    def _warn_unknown_models(self, cfg: LLMConfig) -> None:
        """
        Warn that candidate_models or model_filter names a model that is not known, as after a typing mistake.

        Args:
            cfg: The config as the caller gave it, once its models are loaded.
        """
        for setting, names in (("candidate_models", cfg.candidate_models), ("model_filter", sorted(_as_names(cfg.model_filter)))):
            for name in dict.fromkeys(names):
                if self._is_known(name) or self._silent_server_of(name) is not None:
                    continue
                logging.warning("LLMConfig.%s names %s, which is not in the catalogue, so it is left out%s", setting, name,
                                self._did_you_mean(name))

    def _provider_of(self, name: str) -> str:
        """Return the display name of a model's host; "Unknown" if it is not known. Requests are logged under _logged_provider()."""
        row = self._row_of(name)
        return self._hosts[row.host].name if row is not None else "Unknown"

    def _host_with_an_entry(self, name: str, entries: Mapping[str, RateLimits]) -> HostInfo | None:
        """
        Return the host whose entry in rate_limits holds for a model that is not in the catalogue; None if none does.

        That is the known host whose id the model's name starts with, as in "openai/gpt-brand-new".

        Args:
            name:    The name of a model without a catalogue row.
            entries: LLMConfig.rate_limits.
        """
        host_id, slash, _ = name.partition("/")
        if not slash or host_id not in entries:
            return None
        known = self._catalogue.hosts if self._catalogue is not None else {}
        return self._hosts.get(host_id) or known.get(host_id)

    def _logged_provider(self, name: str) -> str:
        """Return the display name under which a model's requests are logged: its host's, if an entry of it holds."""
        if self._row_of(name) is None:
            host = self._host_with_an_entry(name, (self._config or LLMConfig()).rate_limits)
            if host is not None:
                return host.name
        return self._provider_of(name)

    def _assert_sendable(self, name: str) -> None:
        """
        Refuse, in strict mode, a model that is not both loaded and cleared, or whose requests cannot be pinned.

        Outside strict mode, there is only a warning if LiteLLM would send the requests elsewhere, or add headers.

        Args:
            name: The model's canonical name.

        Raises:
            NotClearedError: only_cleared_models is set and the model may not be sent to.
        """
        if not (self._config or LLMConfig()).only_cleared_models:
            row = self._row_of(name)
            if row is not None:
                self._warn_redirected(row.host, self._redirect_of(row.host))
            return
        verdict = self._verdicts.get(name) if name in self._entries else None
        if verdict is None and self._is_deprecated_but_cleared(name):
            raise NotClearedError(f"Model {name!r} is deprecated, so it is not among the loaded models, and "
                                  "only_cleared_models is set; nothing was sent to it. Naming it in "
                                  "LLMConfig.candidate_models or model_filter makes it a candidate")
        obstacle = self._obstacle_at_loading(name) if verdict is None else ""
        if obstacle:
            raise NotClearedError(f"Requests for {name!r} could not be kept to its cleared host and that host's own key "
                                  f"when the config was applied, because {obstacle} was set, and only_cleared_models "
                                  "is set; nothing was sent to it. Once that is changed, apply the config again")
        if verdict is None:
            raise NotClearedError(f"Model {name!r} is not among the loaded, cleared models, and only_cleared_models "
                                  f"is set; nothing was sent to it{self._did_you_mean(name)}")
        if not verdict.cleared:
            raise NotClearedError(f"Model {name!r} is not cleared ({verdict.reason}), "
                                  "and only_cleared_models is set; nothing was sent to it")
        obstacle = self._obstacle_to(name)
        if obstacle:
            raise NotClearedError(f"Requests for {name!r} cannot be kept to its cleared host and that host's own key, "
                                  f"because {obstacle} is set, and only_cleared_models is set; nothing was sent to it")

    def _is_deprecated_but_cleared(self, name: str) -> bool:
        """
        Say whether being deprecated is all that kept a model of an active host from being loaded.

        Args:
            name: A canonical name, or a bare model id.
        """
        row = self._cleared_row(name, self._hosts.keys())
        return row is not None and row.is_deprecated

    def _obstacle_at_loading(self, name: str) -> str:
        """
        Name what made strict mode leave out the host of a model that the policy clears.

        Args:
            name: A canonical name, or a bare model id.

        Returns:
            Names only, since a value can hold a password; "" if the model's host was not left out.
        """
        row = self._cleared_row(name, self._left_out.keys())
        return ", ".join(self._left_out[row.host]) if row is not None else ""

    def _cleared_row(self, name: str, host_ids: Collection[str]) -> CatalogueEntry | None:
        """
        Return the row of a chat model that the policy in force clears, loaded or not.

        Args:
            name:     A canonical name, or a bare model id.
            host_ids: The hosts to look at.

        Returns:
            The row; None if there is none, or if several of the hosts offer the bare id.
        """
        if self._catalogue is None or self._policy is None:
            return None
        try:
            row = self._catalogue.restrict(host_ids).resolve(name)
        except (KeyError, AmbiguousModelError):
            return None
        return row if row.is_chat and judge(row, self._policy).cleared else None

    def _redirect_of(self, host_id: str) -> str:
        """
        Name what makes LiteLLM redirect the requests of an active host or add headers to them, outside strict mode.

        Args:
            host_id: The host.

        Returns:
            Names only, since a value can hold a password; "" if there is nothing.
        """
        host = self._hosts[host_id]
        if host.is_local:  # requests for it do not go through LiteLLM
            return ""
        return ", ".join(redirects(host, os.environ) + library_redirects())

    def _obstacle_to(self, name: str) -> str:
        """
        Name what keeps strict mode from pinning a loaded model's requests to its host's own address and key.

        The answer can change when LiteLLM is imported, so it is asked for again before every request.

        Args:
            name: The model's canonical name.

        Returns:
            Names only, since a value can hold a password; "" if the requests can be pinned.
        """
        return ", ".join(obstacles(self._hosts[self._entries[name].host], os.environ))

    def _warn_redirected(self, host_id: str, redirect: str) -> None:
        """
        Warn, once per host, that a host's requests may not go to it as they are; for use outside strict mode.

        Args:
            host_id:  The host.
            redirect: The names of what redirects them or adds headers; "" if nothing does.
        """
        if redirect and host_id not in self._redirects_warned:
            logging.warning("Requests for host %s may go to another address or another model, or carry added headers, "
                            "because %s is set", host_id, redirect)
            self._redirects_warned.add(host_id)

    def _warn_refused(self, host_id: str, outcome: str, obstacle: str) -> None:
        """
        Warn, once per host, that strict mode does not use a host because its requests cannot be pinned.

        Args:
            host_id:  The host.
            outcome:  What becomes of the host, such as "left out".
            obstacle: The names of what is in the way.
        """
        if host_id not in self._refusals_warned:
            logging.warning("Host %s is %s: its requests cannot be kept to the cleared host and its own key, "
                            "because %s is set", host_id, outcome, obstacle)
            self._refusals_warned.add(host_id)

    def _rule_in_force(self) -> ScoreRule | None:
        """Return the scoring rule, read once; None, with one warning, if its file is unusable."""
        if not self._score_rule_read:
            self._score_rule_read = True
            try:
                self._score_rule = load_rule()
            except ScoreRuleError as e:  # it names the file
                logging.warning("Every skill is unknown, except those in the config: %s", e)
        return self._score_rule

    def _warn_short_metrics(self, scores: ScoresData, rule: ScoreRule | None) -> None:
        """
        Warn, once per metric, that the benchmarks in use hardly score a metric that the scoring rule reads.

        Args:
            scores: The scores in use.
            rule:   The scoring rule; None if its file is unusable.
        """
        if rule is None or scores.benchmarks is None:  # there was a warning about that
            return
        for metric in rule.code_metrics:
            count = len(scores.benchmarks.metrics.get(metric, {}))
            if count < MIN_METRIC_MODELS and metric.label not in self._metrics_warned:
                logging.warning("The benchmark data in use has only %d scores for %s, so coding skills from it are "
                                "missing; `python -m emmykit.llm check` explains", count, metric.label)
                self._metrics_warned.add(metric.label)

    def _warn_unknown_limits(self, cfg: LLMConfig) -> None:
        """
        Warn, once per name, that rate_limits names something that is not known, as after a typing mistake.

        Args:
            cfg: The config, once its models are loaded.
        """
        # Not self._endpoints: with allow_local_models=False it is empty, and the servers are declared all the same.
        servers = {endpoint.host_id for endpoint in cfg.local_endpoints}
        if _vllm_address(cfg):
            servers.add("local:vllm")
        silent  = servers - {row.host for row in self._entries.values()}  # nobody can say which models these have
        known   = servers.union(self._entries)
        if self._catalogue is not None:
            known = known.union(self._catalogue.hosts, self._catalogue.entries)
        for name in cfg.rate_limits:
            if name in known or name in self._limits_warned or name.partition("/")[0] in silent:
                continue
            logging.warning("LLMConfig.rate_limits names %r, which is no known host, declared local server or model; "
                            "it takes names such as 'openai' and 'openai/gpt-5-mini'", name)
            self._limits_warned.add(name)

    def _load_models(self, cfg: LLMConfig) -> None:
        """
        Load the models a config allows: those of its active hosts and of its local servers.

        Nothing is changed if this raises. In strict mode (only_cleared_models=True)
        a model that the cleared policy refuses, or whose requests cannot be kept
        to its host's own address and key, is never loaded, shown or called.
        A kept model's skill source may still read "inherited:<lab/model>" for a
        benchmark entry of the same lab: it names where a number came from, not
        a model that is loaded.

        Raises:
            PolicyConflictError: Strict mode is on and the policy contradicts
                itself, or overrides a model on an unknown host.
            ValueError: Two local endpoints have the same name.
        """
        # only_local_models is set by _resolve_config() when offline too: a download would only be waited for in vain.
        refresh   = refresh_mode(cfg.catalogue_refresh, os.environ, local_only=cfg.only_local_models)
        hold_back = refresh != refresh_mode(cfg.catalogue_refresh, os.environ, local_only=False)
        rule      = self._rule_in_force()
        if self._catalogue is None or (self._refresh_held_back and refresh != "never"):
            cache_dir = cfg.cache_dir or default_cache_dir()
            now       = datetime.now(UTC)
            catalogue = load_catalogue(cache_dir, max_age=cfg.catalogue_max_age, refresh=refresh, now=now)
            if self._scores_given:
                scores = self._scores
            elif rule is None:  # which scores to keep is not known
                scores = ScoresData()
            else:
                # After a refresh that failed, the caller doesn't wait for two more downloads.
                scores = load_scores(cache_dir, max_age=max(SCORES_MAX_AGE, cfg.catalogue_max_age), now=now,
                                     code_metrics=rule.code_metrics,
                                     refresh=refresh if catalogue.layer == "cache" else "never")
            self._catalogue, self._scores = catalogue, scores  # both or neither
            self._refresh_held_back = hold_back  # if so, load again once a refresh is of use
        policy    = self._policy_in_force(cfg)
        endpoints = self._configured_endpoints(cfg) if cfg.allow_local_models else {}

        # A mistyped host would silently disable a refusal.
        unknown = unknown_override_hosts(policy, self._catalogue.hosts.keys())
        if unknown and cfg.only_cleared_models:
            raise _unknown_hosts_error(policy, unknown, self._catalogue.layer)
        for key in unknown:
            logging.warning("The cleared policy in %s overrides %s, whose host is unknown", policy.source, key)

        local  = [self._discover(endpoint, cfg.availability_probe_ttl_sec) for endpoint in endpoints.values()]
        loaded = load_rows(
            self._catalogue, policy, self._scores or ScoresData(), rule, os.environ,
            strict=cfg.only_cleared_models,
            redirects=redirects,
            obstacles=obstacles,
            hosts=cfg.hosts,
            named={*cfg.candidate_models, *_as_names(cfg.model_filter)},
            local=local,
        )
        for host_id, found in loaded.left_out.items():
            self._warn_refused(host_id, "left out", ", ".join(found))
        for host_id, found in loaded.redirected.items():
            self._warn_redirected(host_id, ", ".join(found))
        for name, row in loaded.catalogue.entries.items():
            if row.is_deprecated:
                logging.warning("Model %s is deprecated; it is a candidate only because it was named", name)
        self._warn_short_metrics(self._scores or ScoresData(), rule)
        self._policy = policy
        self._set_loaded(dict(loaded.catalogue.entries), dict(loaded.catalogue.hosts),
                         dict(loaded.verdicts), endpoints, loaded.scores,
                         self._limits_of(loaded.catalogue.entries, cfg), loaded.left_out,
                         rate_log.RateLog(cfg.rate_db_path).speeds() if cfg.rate_throttle else {})
        self._silent = tuple(endpoints[host.id] for host, rows in local if not rows)
        self._uncleared = loaded.uncleared

    def _servers_without_models(self) -> list[LocalEndpoint]:
        """Return the declared local servers of which no model is loaded."""
        if not self._endpoints:
            return []
        loaded = {row.host for row in self._entries.values()}
        return [endpoint for host_id, endpoint in self._endpoints.items() if host_id not in loaded]

    def _find_late_servers(self) -> bool:
        """
        Look again for the declared local servers of which no model is loaded, and load what they serve now.

        A server is asked at most once every availability_probe_ttl_sec seconds. Its models are judged as those of
        the applied config were, by the policy in force: the policy file is not read again. The selected model stays
        the same.

        Returns:
            Whether models were added.
        """
        cfg = self._config
        if cfg is None or self._catalogue is None or self._policy is None:
            return False
        found = [self._discover(endpoint, cfg.availability_probe_ttl_sec) for endpoint in self._servers_without_models()]
        if not any(rows for _, rows in found):
            return False
        before = {name: getattr(self, name) for name in _SET_BY_LOADING}
        try:
            loaded = load_rows(
                self._catalogue, self._policy, self._scores or ScoresData(), self._rule_in_force(), os.environ,
                strict=cfg.only_cleared_models,
                redirects=redirects,
                obstacles=obstacles,
                hosts=(),  # the remote rows stay as they are
                local=found,
            )
            self._entries    = {**self._entries,  **loaded.catalogue.entries}
            self._hosts      = {**self._hosts,    **loaded.catalogue.hosts}
            self._verdicts   = {**self._verdicts, **loaded.verdicts}
            self._model_info = MappingProxyType({**self._model_info, **_old_shapes(loaded.catalogue.entries, loaded.catalogue.hosts,
                                                                                    loaded.verdicts, loaded.scores,
                                                                                    self._limits_of(loaded.catalogue.entries, cfg),
                                                                                    self._speeds)})
            self._found_late = self._found_late.union(loaded.catalogue.entries)
            # From the caller's config again: it can name, filter or score a model that was not known until now.
            self._config = self._hydrated(replace(self._base_config or cfg, only_local_models=cfg.only_local_models))
        except (PolicyConflictError, ValueError) as e:  # then nothing that the servers offer is loaded
            for attribute, value in before.items():
                setattr(self, attribute, value)
            logging.warning("A local server answers now, but its models are not used: %s", e)
            return False
        self._applied_cleared |= {name for name, verdict in loaded.verdicts.items() if verdict.cleared}
        return bool(loaded.catalogue.entries)

    def _silent_server_of(self, name: str) -> LocalEndpoint | None:
        """
        Return the declared local server that a name in a call belongs to, if no model of that server is loaded.

        Args:
            name: A canonical name, or a bare model id that the server is declared to have.
        """
        if self._row_of(name) is not None:
            return None
        return next((endpoint for endpoint in self._servers_without_models()
                     if name.startswith(f"{endpoint.host_id}/") or name in endpoint.models), None)

    def _policy_in_force(self, cfg: LLMConfig) -> ClearedPolicy:
        """Return the cleared policy, reading its file again only when the file in force has changed."""
        cached, self._policy_cache = self._policy_cache, None  # stays empty if anything below raises
        path = policy_file(cfg.policy_path)
        try:
            stat = path.stat()  # before reading, so an edit made meanwhile is noticed next time
            key  = (path.resolve(), stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns)
        except OSError:
            return load_policy(path)  # raises the PolicyError that says what is wrong
        if cached is None or cached[0] != key:
            cached = (key, load_policy(path))
        self._policy_cache = cached
        return cached[1]

    def _set_loaded(self, entries: dict[str, CatalogueEntry], hosts: dict[str, HostInfo],
                    verdicts: dict[str, Verdict], endpoints: dict[str, LocalEndpoint],
                    scores: Mapping[str, RowScores], limits: Mapping[str, AppliedLimits],
                    left_out: Mapping[str, Sequence[str]], speeds: Mapping[str, float]) -> None:
        """Replace the loaded models, the model_info view of them, and what is known of the hosts left out."""
        self._entries    = entries
        self._hosts      = hosts
        self._verdicts   = verdicts
        self._endpoints  = endpoints
        self._left_out   = left_out
        self._uncleared  = ()
        self._found_late = frozenset()
        self._silent     = ()
        self._speeds     = speeds
        self._model_info = MappingProxyType(_old_shapes(entries, hosts, verdicts, scores, limits, speeds))

    def _forget_unloaded_models(self) -> None:
        """Drop the earlier selection and candidates that are no longer loaded."""
        self._candidates_after_filter = [mi for mi in self._candidates_after_filter if mi.name in self._entries]
        if self._selected is not None and self._selected.name not in self._entries:
            self._selected = None

    def _configured_endpoints(self, cfg: LLMConfig) -> dict[str, LocalEndpoint]:
        """Return the config's local endpoints by host id; the vLLM shorthand yields to one named "vllm"."""
        configured = list(cfg.local_endpoints)
        vllm_url   = _vllm_address(cfg)
        if vllm_url and all(endpoint.name != "vllm" for endpoint in configured):
            configured.append(LocalEndpoint(name="vllm", base_url=vllm_url))
        endpoints: dict[str, LocalEndpoint] = {}
        for endpoint in configured:
            if endpoint.host_id in endpoints:
                raise ValueError(f"Two local endpoints are named {endpoint.name!r}")
            endpoints[endpoint.host_id] = endpoint
        return endpoints

    def _discover(self, endpoint: LocalEndpoint, ttl: float) -> tuple[HostInfo, list[CatalogueEntry]]:
        """Ask a local server what it serves, at most once every `ttl` seconds."""
        # Every field, so a changed declaration or key takes effect at once.
        key    = (endpoint.host_id, endpoint.base_url, endpoint.api_key, frozenset(endpoint.models.items()))
        cached = self._discovered.get(key)
        now    = time.monotonic()
        if cached is None or now - cached[2] >= ttl:
            host, rows = discover_local(endpoint, get_json=self._http_get_json)
            cached     = self._discovered[key] = (host, rows, now)
        return cached[0], cached[1]

    def _resolve_config(self, config: LLMConfig) -> LLMConfig:
        """
        Load the models the config allows, and hydrate defaults: candidates, scores (with env JSON merge).

        Model names in the result are canonical, except those that match no loaded model.
        """
        try:
            if not config.only_local_models and not is_internet_available():
                logging.warning("Internet not available; forcing only_local_models=True")
                config = replace(config, only_local_models=True)
        except Exception as e:
            # Never fail just because connectivity check had an issue
            logging.warning("Ignoring the fact that the internet connectivity check failed: %s", e)
        self._load_models(config)
        return self._hydrated(config)

    def _hydrated(self, config: LLMConfig) -> LLMConfig:
        """
        Hydrate a config's defaults from the loaded models: candidates, scores (with env JSON merge).

        Model names in the result are canonical, except those that match no loaded model.
        """
        # Candidate models
        cands = list(config.candidate_models) if config.candidate_models else self._default_candidate_models()
        cands = list(dict.fromkeys(self._canonical(m) for m in cands))
        if not config.allow_local_models:
            cands = [m for m in cands if not self.model_info.get(m, {}).get("local",   False)]
        if     config.only_local_models:
            cands = [m for m in cands if     self.model_info.get(m, {}).get("local",   False)]
        if     config.only_cleared_models:
            cands = [m for m in cands if     self.model_info.get(m, {}).get("cleared", False)]

        # Provider filter (accepts str or sequence of str)
        if config.provider_filter:
            allowed_providers = _as_names(config.provider_filter)  # display names or host ids
            cands = [m for m in cands if allowed_providers & {self.model_info.get(m, {}).get("provider"),
                                                              self.model_info.get(m, {}).get("host")}]

        # Model filter (accepts str or sequence of str)
        if config.model_filter:
            allowed_models = {self._canonical(m) for m in _as_names(config.model_filter)}
            config = replace(config, model_filter=self._canonical(config.model_filter)
                             if isinstance(config.model_filter, str) else sorted(allowed_models))
            cands = [m for m in cands if m in allowed_models]

        # Merge env JSON (if present) into cfg.model_scores; allow both float and {'code','general'} forms
        scores        = dict(config.model_scores)  # copy
        json_path_str = os.getenv("LLM_MODEL_SCORES_JSON")
        if json_path_str:
            try:
                import json
                with open(json_path_str, "r", encoding=DEFAULT_ENCODING) as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    scores.update(data)
            except Exception as e:
                logging.warning("Failed to load LLM_MODEL_SCORES_JSON from %s: %s", json_path_str, e)

        scores   = {self._canonical(m): score for m, score in scores.items()}
        hydrated = replace(config, candidate_models=cands, model_scores=scores)

        # If user flipped prefs but left weights at 0, inject reasonable defaults.
        # Price stays at 1.0 unless user overrides.
        if hydrated.prefer_code and hydrated.weight_code_skill == 0.0:
            hydrated = replace(hydrated, weight_code_skill=0.60)
        if hydrated.prefer_low_TTFT and hydrated.weight_TTFT == 0.0:
            hydrated = replace(hydrated, weight_TTFT=0.40)
        if hydrated.prefer_local and hydrated.weight_nonlocal_penalty == 0.0:
            hydrated = replace(hydrated, weight_nonlocal_penalty=0.30)
        # You can optionally bias throughput when TTFT isn't critical
        if hydrated.weight_speed == 0.0 and not hydrated.prefer_low_TTFT and hydrated.speed_floor:
            hydrated = replace(hydrated, weight_speed=0.20)

        return hydrated

    def _filter_candidates(self, candidates: list[ModelInfo], ctx: SelectionContext, *,
                           with_cooling: bool = False) -> tuple[list[ModelInfo], dict[str, list[str]]]:
        """
        Filter by availability, context, optional locality and, unless with_cooling is set, recent failures.

        Return filtered list and reasons per model name.
        """
        filtered:     list[ModelInfo] = []
        reasons: dict[str, list[str]] = {}
        assumed = ctx.tokens_in + ctx.tokens_out
        for mi in candidates:
            r: list[str] = []
            if not mi.available:
                r.append("provider_not_available")
            # An unknown window (0) fails only a minimum that was asked for.
            needed = max(ctx.min_context_tokens, assumed) if mi.context_window else ctx.min_context_tokens
            if mi.context_window < needed:
                r.append(f"context_too_small({mi.context_window}<{needed})")
            if ctx.require_local and not mi.is_local:
                r.append("requires_local")
            if ctx.require_cleared and not mi.cleared:
                r.append("requires_cleared")
            if not with_cooling and self._cooldowns.model_left(mi.name) > 0:
                r.append("temporarily_unavailable(model)")
            if not with_cooling and self._cooldowns.host_left(mi.host) > 0:
                r.append("temporarily_unavailable(provider)")
            if r:
                reasons[mi.name] = r
            else:
                filtered.append(mi)
                reasons[mi.name] = []  # << capture "no reasons" for included models
        return filtered, reasons

    def _probe_provider_available(self, host: str, selecting: LLMConfig) -> bool:
        """
        Say whether a remote host answers, by a billed 1-token completion with a tiny timeout.

        Only sent when availability_probe and availability_probe_allow_costly are
        on, in the applied config and in the one being selected for; otherwise the
        host's credentials are taken as enough. It goes to the host's cheapest chat
        model with a known price; a host without one counts as available. Any failure
        means "no".

        It obeys strict mode if either config is strict. Then it can go to another
        address than outside strict mode, so an answer counts for one of the two
        only. Answers are cached for availability_probe_ttl_sec, or for 60 seconds if
        that is 0: this is called for each model, and would bill each of them.

        Args:
            host:      The host's id.
            selecting: The config being selected for: the applied one, or a temporary one of alternative_model().
        """
        cfg = self._config or LLMConfig()
        if not all(c.availability_probe and c.availability_probe_allow_costly for c in (cfg, selecting)):
            return True

        strict = cfg.only_cleared_models or selecting.only_cleared_models
        now    = time.time()
        ttl    = float(getattr(cfg, "availability_probe_ttl_sec", 60.0) or 60.0)
        cached = self._availability_cache.get((host, strict))
        if cached and (now - cached[1] < ttl):
            return bool(cached[0])

        # The loaded rows and verdicts are those of the config being selected for, which can be laxer or
        # stricter than the applied one. A request is only sent to what every strict one of the two clears.
        rows = [row for name, row in self._entries.items()
                if row.host == host and row.is_chat and row.price_known
                and (name in self._applied_cleared or not cfg.only_cleared_models)
                and (self._verdicts[name].cleared  or not selecting.only_cleared_models)]
        if not rows:
            return True
        model = min(rows, key=lambda row: row.cost_of(cfg.assumed_prompt_tokens, cfg.assumed_output_tokens)).name

        obstacle = self._obstacle_to(model) if strict else ""
        if obstacle:  # a probe is a request too; not cached, so clearing the setting takes effect at once
            self._warn_refused(host, "unavailable", obstacle)
            return False
        logging.warning("Availability probe: doing 1-token completion for %s", model)
        request = self._request_for(model, [{"role": "user", "content": "ping"}], max_tokens=1,
                                    temperature=self._temperature_for(model, 0.0),
                                    timeout=cfg.availability_probe_timeout or 1.0, pinned=strict)
        try:
            self._transport_for(request.host).send(request)  # once: it is billed
            ok = True
        except Exception as e:  # also what a caller's transport lets through: unless cached, each model would be billed
            why = e if isinstance(e, (TransportError, ImportError)) else type(e).__name__  # others may quote anything
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("availability probe (1-token completion) failed for %s: %s", model, why)
            ok = False
        self._availability_cache[host, strict] = (ok, time.time())  # not from before the request, which can outlast the window
        return ok

    def _is_provider_available(self, provider: str, model: str, cfg: LLMConfig) -> bool:
        """
        Say whether a loaded model can be called: a local one was discovered, a remote one's host has credentials.

        Args:
            provider: The host's display name, for the log.
            model:    The model's canonical name.
            cfg:      The config being selected for.
        """
        row = self._entries.get(model)
        if row is None:
            return False
        if row.is_local:
            return True
        if not credentials_present(self._hosts[row.host], os.environ):
            return False
        # Optional probe + cached result to avoid "env set but broken" DX
        try:
            if not self._probe_provider_available(row.host, cfg):
                return False
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("Ignoring availability probe failure for %s/%s: %s", provider, model, type(e).__name__)
            # Fail-open to avoid blocking selection entirely on probe hiccups
        return True

    def _build_model_info(self, model: str, cfg: LLMConfig) -> ModelInfo:
        """Build ModelInfo for a given model name from its catalogue row and the config's score overrides."""
        entry                  = self.model_info.get(model, {})
        row                    = self._entries.get(model)
        provider               = entry.get("provider", "Unknown")
        available              = self._is_provider_available(provider, model, cfg)
        in_cost, out_cost, ctx = self._get_model_pricing_and_context(model)

        # ---- an unknown skill or speed stays None ----
        code_skill,    code_source    = self._score_override(cfg, model, "code"),    "override"
        if code_skill is None:
            code_skill,    code_source    = entry.get("code_skill"),    entry.get("code_skill_source",    "none")
        general_skill, general_source = self._score_override(cfg, model, "general"), "override"
        if general_skill is None:
            general_skill, general_source = entry.get("general_skill"), entry.get("general_skill_source", "none")
        TTFT       = entry.get("TTFT")
        speed      = entry.get("speed")
        parameters = entry.get("parameters", _DEFAULT_MODEL_PARAMETERS)
        is_local   = bool(entry.get("local",   False))
        cleared    = bool(entry.get("cleared", False))
        runtime    = entry.get("runtime")

        meta: dict[str, Any] = {
            "code_skill_metric": None if code_source == "override" else entry.get("code_skill_metric"),
        }
        if row is not None:
            meta["source"]     = row.host if row.is_local else "models.dev"
            meta["lab_source"] = row.lab_source
        if row is None or not row.price_known:
            meta["price_unknown"] = True  # the prices below are placeholders; see _pool_of()

        return ModelInfo(
            name=model,
            provider=provider,
            context_window=ctx,
            input_cost_per_token=in_cost,
            output_cost_per_token=out_cost,
            available=available,
            is_local=is_local,
            cleared=cleared,
            parameters=parameters,
            runtime=runtime,
            code_skill=None if code_skill is None else float(code_skill),
            general_skill=None if general_skill is None else float(general_skill),
            TTFT=TTFT,
            speed=speed,
            speed_source=entry.get("speed_source", "none"),
            meta=meta,
            host=entry.get("host", ""),
            lab=entry.get("lab"),
            price_tiers=row.price_tiers if row is not None else (),
            max_output_tokens=row.max_output if row else None,
            release_date=row.release_date if row else None,
            code_skill_source=code_source,
            general_skill_source=general_source,
        )

    # --- BEGIN: rate throttling helpers ---

    def _limits_of(self, rows: Mapping[str, CatalogueEntry | None], cfg: LLMConfig) -> dict[str, AppliedLimits]:
        """
        Return the rate limits that hold now for some models.

        Args:
            rows: Their catalogue rows by canonical name; None for a model without one.
            cfg:  The config. If it turns the throttle off, the rate log is not read for what was learned.
        """
        learned = rate_log.RateLog(cfg.rate_db_path).learned() if cfg.rate_throttle else {}
        # Of the whole catalogue, as another program on the same rate log can have loaded other models.
        families: dict[tuple[str, str], list[str]] = {}
        for known in (self._catalogue.entries if self._catalogue is not None else {}).values():
            if known.family is not None:
                families.setdefault((known.host, known.family), []).append(known.name)
        limits = {}
        for name, row in rows.items():
            if row is not None:
                host_id: str | None = row.host
            else:
                host    = self._host_with_an_entry(name, cfg.rate_limits)
                host_id = None if host is None else host.id
            family = [] if row is None or row.family is None else families.get((row.host, row.family), [])
            limits[name] = _limits_in_force(name, row, host_id, cfg.rate_limits, learned, family)
        return limits

    def _limits_for(self, name: str) -> AppliedLimits:
        """Return the rate limits that hold now for a model."""
        return self._limits_of({name: self._row_of(name)}, self._config or LLMConfig())[name]

    def _throttle_if_needed(self, provider: str, model: str,
                            tokens_in: int, tokens_out: int, may_wait: float = math.inf) -> tuple[float, int | None]:
        """
        Wait until the rate limits have room for a request, and reserve it.

        A long wait is logged before it starts. LLMConfig.rate_throttle=False turns all of this off.

        Args:
            provider:   The display name of the model's host.
            model:      The model's canonical name.
            tokens_in:  Tokens of the prompt.
            tokens_out: The longest reply asked for.
            may_wait:   The longest time to wait, in seconds.

        Returns:
            How many seconds were waited, and the reservation's row in the rate log (None if nothing was logged).

        Raises:
            NotReadyError: There is no room in time. Nothing is reserved.
        """
        cfg = self._config or LLMConfig()
        if not cfg.rate_throttle:
            return 0.0, None
        log    = rate_log.RateLog(cfg.rate_db_path, headroom=cfg.rate_headroom)
        waited = 0.0
        while True:
            applied = self._limits_for(model)
            grant   = log.reserve(provider, model, applied, tokens_in, tokens_out)
            if grant.wait <= 0.0:
                return waited, grant.row
            whose = {"provider": provider, "family": f"{model} and the models that may share them",
                     "model": model}[applied.scope]
            why   = f"to keep to the rate limits {_LIMITS_ARE[applied.source]} for {whose}"
            if waited + grant.wait > may_wait:
                raise NotReadyError(why, grant.wait)
            if grant.wait > _ANNOUNCED_WAIT:
                logging.warning("Waiting %d s before the next request to %s, %s (LLMConfig.rate_throttle)",
                                math.ceil(grant.wait), model, why)
            time.sleep(grant.wait)
            # And look again: other processes may have used the room meanwhile, or learned other limits.
            waited += grant.wait

    def _release(self, reservation: int | None) -> None:
        """
        Take back the reservation of a request that was not sent.

        Args:
            reservation: Its row in the rate log; None if nothing was logged. It must not be used again.
        """
        rate_log.RateLog((self._config or LLMConfig()).rate_db_path).release(reservation)

    def _settle(self, model: str, reservation: int | None, result: Reply | TransportError,
                *, seconds: float | None = None) -> None:
        """
        Correct a request's reservation by what came of it, and keep what the response tells of the model.

        That is how long a reply took, and the rate limits that its headers, or those of a refusal, state.

        A failed request has no reply that counts, unless it timed out: the reply may still be written then.
        LLMConfig.rate_throttle=False turns all of this off.

        Args:
            model:       The model's canonical name.
            reservation: The request's row in the rate log; None if nothing was logged. It must not be used again.
            result:      The reply, or why there is none.
            seconds:     How long the reply took.
        """
        cfg = self._config or LLMConfig()
        if not cfg.rate_throttle:
            return
        # Look at these first: such a failure can count as timed out too.
        if isinstance(result, TransportError) and (not result.sent or (isinstance(result, TransientError)
                                                                        and result.connection)):
            self._release(reservation)
            return
        # A caller's own transport can give anything, and bookkeeping must not cost a reply that has been paid for.
        try:
            log     = rate_log.RateLog(cfg.rate_db_path)
            row     = self._row_of(model)
            learned = None
            try:  # on its own, so that odd headers don't keep the tokens and the time from being recorded
                if row is not None:
                    learned = read_limits(row.host, result.headers)
            except Exception as error:
                if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("Rate limits not read for %s: %s", model, type(error).__name__)
            if isinstance(result, Reply):
                log.finish(model, reservation, tokens_in=result.tokens_in, tokens_out=result.tokens_out, seconds=seconds,
                           learned=learned)
            elif isinstance(result, TransientError) and result.timed_out:
                log.finish(model, reservation, learned=learned)
            else:
                log.finish(model, reservation, tokens_out=0, learned=learned)
        except Exception as error:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("Rate log not updated for %s: %s", model, type(error).__name__)

    # --- END: rate throttling helpers ---

    def _http_get_json(self, url: str, timeout: float = 2.0, headers: Mapping[str, str] | None = None) -> Any | None:
        """GET a URL from a local server and parse JSON, returning None on any failure."""
        return http_get_json(url, timeout, headers)

    def _get_model_pricing_and_context(self, model: str) -> tuple[float, float, int]:
        """
        Returns (input_cost_per_token, output_cost_per_token, context_window) from the model's row.
        A price that is not known is returned as 0.0, and _build_model_info() flags the
        model with meta["price_unknown"]. A context of 0 means unknown.
        """
        row = self._entries.get(model)
        if row is None:
            return 0.0, 0.0, 0
        return row.price_input or 0.0, row.price_output or 0.0, row.context or 0

    def _score_override(self, cfg: LLMConfig, model: str, which: str) -> float | None:
        """
        which: 'code' or 'general'
        Accepts cfg.model_scores[model] as float (code only) or dict with keys 'code'/'general'.
        """
        if not cfg.model_scores:
            return None
        val = cfg.model_scores.get(model)
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val) if which == "code" else None
        if isinstance(val, dict):
            v = val.get(which)
            return float(v) if v is not None else None
        return None

    def _count_chat_tokens(self, messages: Sequence[Mapping[str, str]], model: str) -> int:
        """
        Return token count for a chat payload.

        Prefers the count of the transport, which includes role/markup overhead,
        otherwise counts the joined text, with a tiny overhead for OpenAI models.
        """
        model   = self._named_in_call(model)
        counted = self._transport_count(messages, model)
        if counted is not None:
            return counted
        tokens = self._count_text("\n".join(message["content"] for message in messages), model)
        # Tiny overhead heuristic for chat separators (mostly OpenAI-style ChatML)
        if self._is_from_openai(model):
            tokens += 4 * len(messages) + 2
        return tokens

    def tokenize(self, text: str, model: str | None = None) -> int:
        """
        Return the number of tokens in 'text' under the tokenizer best-suited to 'model'.

        Preference order:
        1) The token counter of the model's transport, such as LiteLLM's (if it is installed)
        2) tiktoken, for OpenAI models (o200k_base vs cl100k_base)
        3) Rough heuristic fallback

        A local model always gets the rough heuristic: the libraries may download
        a tokenizer, which stalls when the internet is down.

        Args:
            text: The input text to tokenize.
            model: The model to use for tokenization, by canonical name or bare id (optional).

        Returns:
            The number of tokens in the input text.

        Raises:
            ValueError: If several active hosts offer the bare model id.
        """
        if not text:
            return 0
        if model is None:
            model = self._selected.name if self._selected else ""
        model = self._named_in_call(model)
        # Transports count whole prompts. What an empty one takes is not part of the text.
        whole = self._transport_count([{"role": "user", "content": text}], model)
        if whole is not None:
            empty = self._transport_count([{"role": "user", "content": ""}], model)
            if empty is not None and whole > empty:
                return whole - empty
        return self._count_text(text, model)

    def _transport_count(self, messages: Sequence[Mapping[str, str]], model: str) -> int | None:
        """
        Ask a model's transport to count a prompt.

        Args:
            messages: The prompt.
            model:    The model's canonical name.

        Returns:
            The number of tokens; None if the transport can't say, or if the model is local.
        """
        row = self._row_of(model)
        if row is not None and row.is_local:
            return None
        request = self._request_for(model, messages)
        try:
            return self._transport_for(request.host).count_tokens(request)
        except Exception as e:  # its text can hold the prompt
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("The transport could not count tokens for %s: %s", model, type(e).__name__)
            return None

    def _is_from_openai(self, model: str) -> bool:
        """
        Say whether a model is OpenAI's, on whatever host; never for a local one, whose tokenizer is not asked for.

        Args:
            model: The model's canonical name. One that is not in the catalogue is judged by its name.
        """
        row = self._row_of(model)
        if row is None:
            return model.casefold().startswith(("openai/", "gpt", "o1", "o3", "o4"))
        return not row.is_local and "openai" in (row.host, row.lab)

    def _count_text(self, text: str, model: str) -> int:
        """
        Count the tokens in a text without a transport: by tiktoken for an OpenAI model, else roughly.

        Args:
            text:  The text; not empty.
            model: The model's canonical name.

        Returns:
            The number of tokens.
        """
        if not self._is_from_openai(model):
            return self._rough_token_count(text)
        try:
            import re
            import tiktoken  # type: ignore

            # GPT-3.5, the first GPT-4 models and the embeddings use cl100k_base. All later ones, and those
            # that are newer than tiktoken, get o200k_base, the newest encoding.
            older    = re.search(r"gpt-3|gpt-4(?![.\do])|embedding", model.casefold())
            enc_name = "cl100k_base" if older else "o200k_base"
            try:
                enc = tiktoken.get_encoding(enc_name)
            except Exception as e:
                if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                    "tiktoken.get_encoding(%s) failed for %s: %s", enc_name, model, type(e).__name__
                )
                # fallback to cl100k_base if the preferred encoding is unavailable
                enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception as e:  # its text can hold the prompt
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "tiktoken-based tokenization failed for %s: %s", model, type(e).__name__
            )
        return self._rough_token_count(text)

    @staticmethod
    def _rough_token_count(text: str) -> int:
        """
        Estimate a token count without any library.

        Args:
            text: The text to count; not empty.

        Returns:
            The number of words and punctuation marks, at least 1.
        """
        import re
        s = text if isinstance(text, str) else str(text)
        # Count word-like + punctuation chunks; ensure at least 1
        rough = len(re.findall(r"\w+|[^\s\w]", s, flags=re.UNICODE))
        if rough == 0:
            rough = math.ceil(len(s) / 4.0) or 1
        return int(rough)
