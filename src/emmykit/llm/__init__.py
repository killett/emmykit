"""Pick a large language model by cost and skill, and call it.

Make an LLMs object, give apply_config() an LLMConfig, then call
send_prompt(). Models are named "host/model_id". The default hosts are openai,
anthropic, mistral, google, xai and groq. Each is used only if its API key is
set. LLMConfig.hosts replaces that list: to use another host, name it there
together with any default hosts you still want.

Command line:

    python -m emmykit.llm refresh   update the cached catalogue and scores
    python -m emmykit.llm show      list chat models, prices and skills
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
one. A model with no declared lab is not cleared, unless an override says
true. For one vLLM server, LLMConfig.vllm_base_url or $VLLM_BASE_URL is
enough without only_cleared_models. Its models have no declared lab, so they
are not cleared: with only_cleared_models, declare a LocalEndpoint named
"vllm" with the lab of each model.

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

import logging
import os
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, TypeAlias, overload

from emmykit.constants import DEFAULT_ENCODING
from emmykit.hosts import IS_NASA_COMPUTER
from emmykit.llm.catalogue import AmbiguousModelError, Catalogue, CatalogueEntry, HostInfo, credentials_present, redirect_variables
from emmykit.llm.loading import load_rows, refresh_mode
from emmykit.llm.local import LocalEndpoint, discover_local, http_get_json
from emmykit.llm.policy import (
    ClearedPolicy,
    NotClearedError,
    PolicyConflictError,
    PolicyError,
    Verdict,
    _unknown_hosts_error,
    judge,
    load_policy,
    policy_file,
    unknown_override_hosts,
)
from emmykit.llm.refresh import SCORES_MAX_AGE, default_cache_dir, load_catalogue, load_scores
from emmykit.llm.scores import RowScores, ScoreRule, ScoreRuleError, load_rule
from emmykit.llm.scores_data import MIN_METRIC_MODELS, Benchmarks, EpochIndex, ScoresData
from emmykit.network import is_internet_available

LITELLM_PROVIDER: Final[dict[str, str]] = {"google": "gemini"}  # host id -> LiteLLM provider prefix, where they differ

def _redirects(host: HostInfo, environ: Mapping[str, str]) -> list[str]:
    """Return the names of the variables that make LiteLLM use another address for a host."""
    return redirect_variables(host, environ, prefixes=[LITELLM_PROVIDER.get(host.id, host.id)])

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
    rate_retry_max_attempts: int =  6     # Tenacity: max retries on 429/ratelimit
    rate_retry_max_wait:     int = 60     # Tenacity: cap exponential backoff (seconds)
    rate_db_path:           Path = (Path.home() / ".univ_defs_llms_rate_tracking.db").resolve()  # SQLite DB for rate tracking

    availability_probe:                    bool = True
    availability_probe_ttl_sec:           float = 60.0   # cache window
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
    # defaults are injected in _resolve_config() so you don't have to tune.
    weight_price:                  float = 1.0    # always keep some price pressure
    weight_code_skill:             float = 0.0
    weight_general_skill:          float = 0.0
    weight_TTFT:                   float = 0.0    # lower penalty when higher TTFT
    weight_speed:                  float = 0.0    # lower penalty when lower speed
    weight_nonlocal_penalty:       float = 0.0    # penalty if prefer_local=True and model is not local

_DEFAULT_MODEL_PARAMETERS: float =   9E99  # default number of parameters for models without specific parameter count

_DEFAULT_MODEL_RPM:          int =     50  # default      requests-per-minute for models without specific RPM

_DEFAULT_MODEL_TPM_IN:       int = 30_000  # default input  tokens-per-minute for models without specific  input TPM

_DEFAULT_MODEL_TPM_OUT:      int =  8_000  # default output tokens-per-minute for models without specific output TPM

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
    speed:          float | None = None  # tokens/sec after first token;  None = unknown
    meta:         dict[str, Any] = field(default_factory=dict)  # diagnostics/etc.; "price_unknown" affects selection
    host:                    str = ""    # who serves the model
    lab:              str | None = None  # who trained the model; None = unknown
    max_output_tokens: int | None = None  # None = unknown
    release_date:     str | None = None  # None = unknown
    code_skill_source:       str = "none"  # "measured", "inherited:<lab/model>", "override" or "none"
    general_skill_source:    str = "none"  # likewise

    def __post_init__(self) -> None:
        """Post-initialization checks."""
        # Enforce runtime only when relevant.
        if self.is_local and not self.runtime:
            raise ValueError(f"runtime is required when is_local=True for model '{self.name}' (e.g., 'openai-compatible').")

    def estimate_cost(self, tokens_in: int, tokens_out: int) -> float:
        """Estimate cost for a given input/output token count."""
        return self.input_cost_per_token * tokens_in + self.output_cost_per_token * tokens_out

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

def _old_shape(row: CatalogueEntry, provider: str, cleared: bool, scores: RowScores) -> Mapping[str, Any]:
    """Return a catalogue row as a read-only `LLMs.model_info` value."""
    if row.is_local:  # unlimited
        rate_limit = {"scope": "model", "rpm": 0, "tpm_in": 0, "tpm_out": 0}
    else:
        rate_limit = {"scope"   : "provider",
                      "rpm"     : _DEFAULT_MODEL_RPM,
                      "tpm_in"  : _DEFAULT_MODEL_TPM_IN,
                      "tpm_out" : _DEFAULT_MODEL_TPM_OUT}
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
        "speed"         : None,
        "local"         : row.is_local,
        "runtime"       : "openai-compatible" if row.is_local else None,
        "cleared"       : cleared,
        "parameters"    : row.parameters or _DEFAULT_MODEL_PARAMETERS,
        "rate_limit"    : MappingProxyType(rate_limit),
    })

class LLMs:
    """
    Choose an LLM by cost, skill and availability, and send it prompts through LiteLLM.

    - Takes its candidates from the model catalogue and local servers, under the cleared policy
    - Routes via LiteLLM
    - Builds ModelInfo list, filters by availability/context
    - Applies registered/built-in selection strategy
    - Exposes stable send_prompt(...)
    """
    def __init__(self, *, catalogue: Catalogue | None = None, scores: ScoresData | None = None) -> None:
        """
        Initialize LLMs manager. Call apply_config() before use.

        Args:
            catalogue: The catalogue to take models from. By default the first
                apply_config() loads one from the cache layers.
            scores: The data to take skills from. By default it is loaded
                along with the catalogue; a catalogue given without scores
                leaves every skill unknown, except those in the config.
        """
        self._config:                           LLMConfig | None = None
        self._base_config:                      LLMConfig | None = None  # re-apply after failure/reconnect
        self._temp_unavailable_models:                  set[str] = set()  # transient banlist after failures
        self._temp_unavailable_providers:               set[str] = set()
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
        # What the last config loaded; see _load_models().
        self._entries:                   dict[str, CatalogueEntry] = {}
        self._hosts:                           dict[str, HostInfo] = {}
        self._verdicts:                         dict[str, Verdict] = {}
        self._endpoints:                  dict[str, LocalEndpoint] = {}  # by host id
        self._policy:                         ClearedPolicy | None = None
        self._applied_cleared:                      frozenset[str] = frozenset()  # unlike the above, never a temporary config's
        self._model_info:   Mapping[str, Mapping[str, Any]] = MappingProxyType({})
        self._redirects_warned:                         set[str] = set()  # host ids; see _warn_redirected()
        self._refusals_warned:                          set[str] = set()  # host ids; see _warn_refused()
        self._metrics_warned:                           set[str] = set()  # see _warn_short_metrics()
        self._temperature_warned:                       set[str] = set()  # model names; see _temperature_args()
        self._litellm_ready:                                bool = False  # True when/if LiteLLM client has been imported
        self._litellm_mod:                            Any | None = None
        self._availability_cache:       dict[str, tuple[bool, float]] = {}  # by host id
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

        Raises:
            PolicyConflictError: only_cleared_models is set and the cleared policy contradicts itself.
            RuntimeError:        No candidate is left.
            ValueError:          Two local endpoints have the same name, or a bare
                model id in the config is offered by several active hosts.
        """
        # Keep the user-provided config so we can re-apply it later on failure
        self._base_config = replace(config)
        try:
            cfg = self._resolve_config(config)
        except Exception:
            # Fail closed: models loaded under an earlier, laxer config must not outlive this one.
            self._config = replace(config)
            self._set_loaded({}, {}, {}, {}, {})
            self._policy = self._policy_cache = None
            self._applied_cleared = frozenset()
            self._forget_unloaded_models()
            raise
        self._config      = cfg
        self._applied_cleared = frozenset(name for name, verdict in self._verdicts.items() if verdict.cleared)
        self._forget_unloaded_models()

        # Build pool and context with the resolved cfg
        eff, ctx, reasons_map = self._selection_pool(cfg)

        # Choose strategy
        if isinstance(cfg.selection_strategy, SelectionStrategy):
            strategy_name = cfg.selection_strategy.value
        else:
            strategy_name = str(cfg.selection_strategy)

        wants_multi = any([
            cfg.prefer_code,
            cfg.prefer_low_TTFT, cfg.prefer_local,
            cfg.max_estimated_cost is not None,
            cfg.speed_floor        is not None,
            cfg.weight_code_skill       > 0.0,
            cfg.weight_general_skill    > 0.0,
            cfg.weight_TTFT             > 0.0,
            cfg.weight_speed            > 0.0,
            cfg.weight_nonlocal_penalty > 0.0,
        ])
        if wants_multi and strategy_name == SelectionStrategy.CHEAPEST.value:
            strategy_name = "multi_objective"

        strategy_fn         = self._strategies.get(strategy_name) or \
                              self._strategies[SelectionStrategy.CHEAPEST.value]
        self._last_strategy = strategy_name

        winner              = strategy_fn(eff, ctx)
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
                # Hard caps first: if user set max cost, filter; if all filtered, caller will fallback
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
                if cfg.speed_floor is not None:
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

    def _selection_pool(self, cfg: LLMConfig) -> tuple[list[ModelInfo],
                                                       SelectionContext,
                                                       dict[str, list[str]]]:
        """Build the effective candidate pool and SelectionContext for a given config."""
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
        eff, reasons_map = self._filter_candidates(raw_candidates, ctx)
        # An unknown price is not a price of zero: leave the model out, or cost it at the highest
        # known prices. A local model's zero price says nothing about what a remote one costs.
        priced = [m for m in eff if not m.is_local and not m.meta.get("price_unknown")]
        if cfg.allow_unknown_price and priced:
            max_in   = max(m.input_cost_per_token  for m in priced)
            max_out  = max(m.output_cost_per_token for m in priced)
            eff      = [replace(m, input_cost_per_token=max_in, output_cost_per_token=max_out, meta=dict(m.meta))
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
        if cfg.speed_floor is not None:
            tmp = [m for m in eff if (m.speed is not None and m.speed >= cfg.speed_floor)]
            if tmp:
                eff = tmp
        if not eff:
            sample = dict(list(reasons_map.items())[:5])
            raise RuntimeError(
                "No candidates available after filtering. "
                f"candidates={len(raw_candidates)}; reasons_sample={sample}. "
                "Check allow_local_models, min_context_tokens, assumed_prompt_tokens, assumed_output_tokens, candidate_models, and provider availability."
            )
        return eff, ctx, reasons_map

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
        built from the current config + partial overrides (e.g., only_local_models=True),
        WITHOUT mutating the current selection.

        Args:
            strategy:        SelectionStrategy enum or string name of a registered strategy.
            return_reasons:  If True, return a tuple (ModelInfo, reasons_map) where
                             reasons_map is a dict of model name -> list of filter reasons.
            **cfg_overrides: Partial overrides to apply to the current config
                             (e.g., only_local_models=True).

        Returns:
            The selected ModelInfo, or (ModelInfo, reasons_map) if return_reasons is True.

        Raises:
            ValueError: If the strategy is unknown or if overrides are invalid.
        """
        base_cfg = self.get_config()  # snapshot of current config (already resolved by apply_config)
        # apply partial overrides
        try:
            tmp_cfg = replace(base_cfg, **cfg_overrides)
        except TypeError as e:
            raise ValueError(f"Invalid override(s): {e}")
        # Re-resolve in case overrides trigger weight injections, etc.
        loaded = (self._entries, self._hosts, self._verdicts, self._endpoints, self._policy, self._model_info)
        try:
            tmp_cfg  = self._resolve_config(tmp_cfg)
            # Build pool (handles forced-local inside)
            eff, ctx, reasons_map = self._selection_pool(tmp_cfg)
        finally:
            # The temporary config may have loaded other models, such as uncleared ones.
            (self._entries, self._hosts, self._verdicts, self._endpoints, self._policy, self._model_info) = loaded
        # Pick strategy
        name = strategy.value if isinstance(strategy, SelectionStrategy) else str(strategy)
        fn = self._strategies.get(name)
        if fn is None:
            raise ValueError(f"Unknown strategy: {name}")
        winner = fn(eff, ctx)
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
                "estimated_cost"        : mi.estimate_cost(cfg.assumed_prompt_tokens,
                                                           cfg.assumed_output_tokens),
                "available"             : mi.available,
                "local"                 : mi.is_local,
                "runtime"               : mi.runtime,
                "source"                : mi.meta.get("source"),  # of the catalogue fields
                "lab_source"            : mi.meta.get("lab_source"),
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

    def _call_with_backoff(self, litellm_mod: Any, **kwargs: Any) -> Any:
        """
        When rate_throttle=True, use Tenacity to retry on 429/ratelimit-ish errors
        with exponential backoff. Otherwise call once (respecting LiteLLM's built-in retries if used).
        """
        cfg         = self._config or LLMConfig()
        use_backoff = bool(cfg.rate_throttle)

        # Helper to detect rate-limit-ish errors
        def _is_rate_limit_exc(err: Exception) -> bool:
            """Return True if the exception looks like a rate-limit error."""
            m = str(err).casefold()
            return ("rate limit" in m) or ("ratelimit" in m) or ("429" in m) or ("too many requests" in m)

        if not use_backoff:
            comp_with_retries = getattr(litellm_mod, "completion_with_retries", None)
            if callable(comp_with_retries):
                # num_retries counts attempts; completion_with_retries ignores max_retries.
                return comp_with_retries(num_retries=3, **kwargs)
            return litellm_mod.completion(**kwargs)

        try:
            from tenacity import retry, stop_after_attempt, wait_random_exponential, retry_if_exception
        except Exception:
            # Tenacity not installed: do a light single backoff using Retry-After if present
            try:
                return litellm_mod.completion(**kwargs)
            except Exception as e:
                if _is_rate_limit_exc(e):
                    import re
                    import time
                    m = re.search(r"retry[- ]after[:=]\s*(\d+)", str(e).lower())
                    if m:
                        time.sleep(float(m.group(1)))
                    else:
                        time.sleep(2.0)
                    return litellm_mod.completion(**kwargs)
                raise

        # With Tenacity
        max_attempts = int(getattr(cfg, "rate_retry_max_attempts", 6))
        max_wait     = int(getattr(cfg, "rate_retry_max_wait",    60))

        @retry(
            retry=retry_if_exception(_is_rate_limit_exc),           # only 429-ish
            wait=wait_random_exponential(min=1, max=max_wait),
            stop=stop_after_attempt(max_attempts),
            reraise=True,
        )
        def _do() -> Any:
            """Inner function to apply Tenacity retry logic."""
            comp_with_retries = getattr(litellm_mod, "completion_with_retries", None)
            if callable(comp_with_retries):
                return comp_with_retries(num_retries=2, **kwargs)   # one retry; Tenacity handles rate limits
            return litellm_mod.completion(**kwargs)

        return _do()

    def send_prompt(self, prompt: str, system_message: str,
                    model: str, temperature: float,
                    max_tokens: int = 1000) -> str:
        """
        Send a prompt+system message to the specified model, return the text response.

        Args:
            prompt:         The user prompt to send.
            system_message: The system message to include.
            model:          A canonical name ("openai/gpt-5-mini"), or a bare id that one active host
                            offers. Any other name is sent as given, with a warning.
            temperature:    Sampling temperature. Left out, with one warning per model, if the catalogue
                            says that the model does not accept one. LiteLLM may also drop it, silently,
                            for a model that it knows does not.
            max_tokens:     Maximum tokens to generate in the response.

        Returns:
            The text response from the model.

        Raises:
            ImportError:  If litellm is not installed.
            NotClearedError: If only_cleared_models is set and the model is not loaded and cleared.
            PolicyError:  If the cleared policy can't be used when failover reads it again
                          (PolicyConflictError if it contradicts itself).
            RuntimeError: If the request and every failover attempt fail.
            ValueError:   If the prompt is empty, if it fills the model's whole context window, or
                          if several active hosts offer the bare model id.
        """
        if prompt is None:
            raise ValueError("prompt must not be None")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        model = self._canonical(model)
        self._assert_sendable(model)  # before the prompt is counted, throttled or logged
        if model not in self._entries:
            logging.warning("Model %s is not in the catalogue as loaded; sending it as given", model)

        # Ensure LiteLLM and prepare common kwargs
        self._ensure_litellm()
        litellm = self._litellm_mod  # type: ignore
        messages = [{"role": "system", "content": system_message},
                  {"role": "user",   "content": prompt}]

        # --- Throttle preflight: estimate tokens and enforce caps ---
        inp_tok, out_tok = self._estimate_tokens_io(messages, model, max_tokens)
        self._throttle_if_needed(
            provider=(self.model_info.get(model, {}) or {}).get("provider", "Unknown"),
            model=model,
            tokens_in=inp_tok,
            tokens_out=out_tok,
        )

        # ---- Preflight: fit max_tokens into the context window ----
        # Counting is best-effort: if it fails, the call goes ahead unclamped.
        context_window: int | None = None
        input_tokens:   int | None = None
        try:
            _, _, context_window = self._get_model_pricing_and_context(model)
            if context_window:
                input_tokens = self._count_chat_tokens(messages, model)
        except Exception as e:
            logging.warning("send_prompt: context window check failed for %s: %s", model, e)
        if context_window and input_tokens is not None and input_tokens + max_tokens > context_window:
            orig       = max_tokens
            max_tokens = max(0, context_window - input_tokens)
            if max_tokens == 0:  # outside the try above, so it reaches the caller
                raise ValueError(f"Prompt+system ({input_tokens} toks) fully occupies the {context_window} token window for {model}.")
            logging.warning("Clamped max_tokens from %d to %d to fit context for %s",
                            orig, max_tokens, model)

        # ---- Invoke LiteLLM (prefer retries when available) ----
        kwargs = dict(messages=messages,
                      max_tokens=max_tokens,
                      **self._temperature_args(model, temperature),
                      **self._litellm_call_args(model))
        try:
            self._assert_sendable(model)
            self._assert_local_id_kept(litellm, model, kwargs)
            resp = self._call_with_backoff(litellm, **kwargs)
            try:
                self._temp_unavailable_models.clear()
                self._temp_unavailable_providers.clear()
            except Exception as e2:
                logging.warning("Could not clear temporary banlists: %s", e2)
        except (PolicyError, AmbiguousModelError):
            raise  # for the caller to settle; no other model may stand in
        except Exception as e:
            logging.warning("The request to %s failed: %s: %s", model, type(e).__name__, e)
            # Mark the current model as temporarily unavailable for re-selection
            try:
                self._temp_unavailable_models.add(model)
                prov = (self.model_info.get(model, {}) or {}).get("provider")
                # Only ban the provider if it looks like a provider-wide issue
                if isinstance(prov, str) and prov and self._should_ban_provider_for(e):
                    self._temp_unavailable_providers.add(prov)
            except Exception as e3:
                logging.warning("Could not update temporary banlists: %s", e3)
            # ---- Iterative failover: try the next best candidates under the same strategy ----
            base_cfg = self._base_config or self.get_config()
            last_exc = e
            tried_models: set[str] = {model}
            max_attempts = 5
            for _ in range(max_attempts):
                attempted: str | None = None  # for the log; stays None if no model is left to try
                try:
                    self.apply_config(base_cfg)
                    failover_model = self.model or model
                    if failover_model in tried_models:
                        alt = self.alternative_model(strategy=self._last_strategy)
                        failover_model = alt.name
                    tried_models.add(failover_model)
                    attempted = failover_model
                    kwargs2 = dict(messages=messages,
                                   max_tokens=max_tokens,
                                   **self._temperature_args(failover_model, temperature),
                                   **self._litellm_call_args(failover_model))
                    self._assert_sendable(failover_model)
                    self._assert_local_id_kept(litellm, failover_model, kwargs2)
                    resp = self._call_with_backoff(litellm, **kwargs2)
                    # success -> clear bans and RETURN immediately
                    try:
                        self._temp_unavailable_models.clear()
                        self._temp_unavailable_providers.clear()
                    except Exception as e4:
                        logging.warning("Could not clear temporary banlists: %s", e4)
                    return self._extract_text_from_openai_like(resp)
                except (PolicyError, AmbiguousModelError):
                    raise
                except Exception as e5:
                    last_exc = e5
                    logging.warning("Failover attempt with %s failed: %s: %s", attempted or "no model", type(e5).__name__, e5)
                    try:
                        self._temp_unavailable_models.add(failover_model)
                        prov2 = (self.model_info.get(failover_model, {}) or {}).get("provider")
                        if isinstance(prov2, str) and prov2 and self._should_ban_provider_for(e5):
                            self._temp_unavailable_providers.add(prov2)
                    except Exception as e6:
                        logging.warning("Could not update temporary banlists: %s", e6)
            # If we reach here, all failovers failed
            raise RuntimeError(
                f"LiteLLM request failed for model '{model}' and iterative failover also failed. "
                f"original_error={e}; last_error={last_exc}"
            ) from last_exc
        return self._extract_text_from_openai_like(resp)

    # ====================================================
    # overridable hooks (tiny, intentional)
    # ====================================================

    def _default_candidate_models(self) -> list[str]:
        """Return the names of every loaded model, remote and local."""
        return list(self.model_info.keys())

    def _litellm_call_args(self, name: str) -> dict[str, Any]:
        """
        Return the model string LiteLLM needs for a model, and its server's address if it is local.

        If you override this, the arguments must address the named row: strict
        mode's checks are made against that row, not against what is returned here.
        """
        row = self._entries.get(name)
        if row is None:  # off-catalogue: as given
            return {"model": name}
        if row.is_local:
            return {
                "model"               : f"openai/{row.model_id}",  # LiteLLM strips one "openai/"
                "custom_llm_provider" : "openai",
                "api_base"            : self._hosts[row.host].api,
                "api_key"             : self._endpoints[row.host].api_key or "not-needed",
            }
        return {"model": f"{LITELLM_PROVIDER.get(row.host, row.host)}/{row.model_id}"}

    def _temperature_args(self, name: str, temperature: float) -> dict[str, Any]:
        """
        Return the temperature as a request argument, or nothing if the model is known not to accept one.

        LiteLLM refuses some models a temperature that the catalogue says they accept, so it is
        also told to drop one it would refuse.

        Args:
            name:        The model's canonical name.
            temperature: The temperature asked for.

        Returns:
            The temperature with LiteLLM's drop_params, or {}, which is logged once per model.
        """
        row = self._entries.get(name)
        if row is None or row.accepts_temperature is not False:  # None = unknown
            return {"temperature": temperature, "drop_params": True}
        if name not in self._temperature_warned:
            logging.warning("Model %s does not accept a temperature; it is left out of the requests", name)
            self._temperature_warned.add(name)
        return {}

    def _after_selection(self, model: str, provider: str) -> None:
        """Optional hook for telemetry/logging; default no-op."""
        if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("Selected model %s (%s)", model, provider)

    # ====================================================
    # internals
    # ====================================================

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

    def _assert_sendable(self, name: str) -> None:
        """
        Refuse, in strict mode, a model that is not both loaded and cleared, or that LiteLLM would send elsewhere.

        Outside strict mode, the latter is only a warning.

        Args:
            name: The model's canonical name.

        Raises:
            NotClearedError: only_cleared_models is set and the model may not be sent to.
        """
        if not (self._config or LLMConfig()).only_cleared_models:
            if name in self._entries:
                self._warn_redirected(self._entries[name].host, self._redirect_of(name, self._litellm_mod))
            return
        verdict = self._verdicts.get(name) if name in self._entries else None
        if verdict is None and self._is_deprecated_but_cleared(name):
            raise NotClearedError(f"Model {name!r} is deprecated, so it is not among the loaded models, and "
                                  "only_cleared_models is set; nothing was sent to it. Naming it in "
                                  "LLMConfig.candidate_models or model_filter makes it a candidate")
        if verdict is None:
            raise NotClearedError(f"Model {name!r} is not among the loaded, cleared models, "
                                  "and only_cleared_models is set; nothing was sent to it")
        if not verdict.cleared:
            raise NotClearedError(f"Model {name!r} is not cleared ({verdict.reason}), "
                                  "and only_cleared_models is set; nothing was sent to it")
        redirect = self._redirect_of(name, self._litellm_mod)
        if redirect:
            raise NotClearedError(f"Requests for {name!r} would not go to its cleared host, because {redirect} is set, "
                                  "and only_cleared_models is set; nothing was sent to it")

    def _is_deprecated_but_cleared(self, name: str) -> bool:
        """
        Say whether being deprecated is all that kept a model of an active host from being loaded.

        Args:
            name: A canonical name, or a bare model id.
        """
        if self._catalogue is None or self._policy is None:
            return False
        try:
            row = self._catalogue.restrict(self._hosts.keys()).resolve(name)
        except (KeyError, AmbiguousModelError):
            return False
        return row.is_deprecated and row.is_chat and judge(row, self._policy).cleared

    def _redirect_of(self, name: str, litellm_mod: Any) -> str:
        """
        Name what would make LiteLLM send a loaded model's requests to another address than its host's.

        Args:
            name:        The model's canonical name.
            litellm_mod: The litellm module that will send the request; None if it is not imported yet.

        Returns:
            Names only, since an address can hold a password; "" if nothing redirects the model.
        """
        host = self._hosts[self._entries[name].host]
        if host.is_local:  # requests for it carry its own address
            return ""
        found = _redirects(host, os.environ)
        found += [f"litellm.{attribute}" for attribute in ("api_base", "use_litellm_proxy")
                  if getattr(litellm_mod, attribute, None)]
        return ", ".join(found)

    def _warn_redirected(self, host_id: str, redirect: str) -> None:
        """
        Warn, once per host, that a host's requests go to another address; for use outside strict mode.

        Args:
            host_id:  The host.
            redirect: The names of what redirects it; "" if nothing does.
        """
        if redirect and host_id not in self._redirects_warned:
            logging.warning("Requests for host %s go where %s points", host_id, redirect)
            self._redirects_warned.add(host_id)

    def _warn_refused(self, host_id: str, outcome: str, redirect: str) -> None:
        """
        Warn, once per host, that strict mode does not use a host because its requests would go elsewhere.

        Args:
            host_id:  The host.
            outcome:  What becomes of the host, such as "left out".
            redirect: The names of what redirects it.
        """
        if host_id not in self._refusals_warned:
            logging.warning("Host %s is %s: its requests would not go to the cleared host, because %s is set",
                            host_id, outcome, redirect)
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

    def _assert_local_id_kept(self, litellm_mod: Any, name: str, call_args: Mapping[str, Any]) -> None:
        """
        Refuse to send to a local server if LiteLLM would ask it for another model than the one checked.

        Args:
            litellm_mod: The litellm module that will send the request.
            name:        The model's canonical name; nothing is checked for a remote model.
            call_args:   What _litellm_call_args() returned for it.

        Raises:
            RuntimeError: LiteLLM would request another id, or, in strict mode, can't say which.
        """
        row = self._entries.get(name)
        if row is None or not row.is_local:
            return
        if row.model_id.startswith("responses/"):
            # completion() drops this prefix and calls /v1/responses, which get_llm_provider() doesn't show.
            requested = row.model_id.split("/")[1]
        else:
            try:
                requested = litellm_mod.get_llm_provider(model=call_args["model"],
                                                         custom_llm_provider=call_args["custom_llm_provider"],
                                                         api_base=call_args["api_base"])[0]
            except Exception as e:
                problem = f"LiteLLM can't say which id it would request from the server for {name!r} ({e!r})"
                if (self._config or LLMConfig()).only_cleared_models:
                    raise RuntimeError(f"{problem}, so this local model cannot be addressed safely") from e
                logging.warning("%s; sending anyway", problem)
                return
        if requested != row.model_id:
            raise RuntimeError(f"For {name!r}, LiteLLM would request {requested!r} from the server instead of "
                               f"{row.model_id!r}, so this local model cannot be addressed safely")

    def _load_models(self, cfg: LLMConfig) -> None:
        """
        Load the models a config allows: those of its active hosts and of its local servers.

        Nothing is changed if this raises. In strict mode (only_cleared_models=True)
        a model that the cleared policy refuses, or whose host's address is
        changed by an environment variable, is never loaded, shown or called.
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

        loaded = load_rows(
            self._catalogue, policy, self._scores or ScoresData(), rule, os.environ,
            strict=cfg.only_cleared_models,
            redirects=_redirects,
            hosts=cfg.hosts,
            named={*cfg.candidate_models, *_as_names(cfg.model_filter)},
            local=[self._discover(endpoint, cfg.availability_probe_ttl_sec) for endpoint in endpoints.values()],
        )
        for host_id, found in loaded.redirected.items():
            if cfg.only_cleared_models:
                self._warn_refused(host_id, "left out", ", ".join(found))
            else:
                self._warn_redirected(host_id, ", ".join(found))
        for name, row in loaded.catalogue.entries.items():
            if row.is_deprecated:
                logging.warning("Model %s is deprecated; it is a candidate only because it was named", name)
        self._warn_short_metrics(self._scores or ScoresData(), rule)
        self._policy = policy
        self._set_loaded(dict(loaded.catalogue.entries), dict(loaded.catalogue.hosts),
                         dict(loaded.verdicts), endpoints, loaded.scores)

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
                    scores: Mapping[str, RowScores]) -> None:
        """Replace the loaded models, and the model_info view of them."""
        self._entries    = entries
        self._hosts      = hosts
        self._verdicts   = verdicts
        self._endpoints  = endpoints
        self._model_info = MappingProxyType({
            name: _old_shape(row, hosts[row.host].name, verdicts[name].cleared, scores[name])
            for name, row in entries.items()
        })

    def _forget_unloaded_models(self) -> None:
        """Drop the earlier selection and candidates that are no longer loaded."""
        self._candidates_after_filter = [mi for mi in self._candidates_after_filter if mi.name in self._entries]
        if self._selected is not None and self._selected.name not in self._entries:
            self._selected = None

    def _configured_endpoints(self, cfg: LLMConfig) -> dict[str, LocalEndpoint]:
        """Return the config's local endpoints by host id; the vLLM shorthand yields to one named "vllm"."""
        configured = list(cfg.local_endpoints)
        vllm_url   = os.environ.get("VLLM_BASE_URL") if cfg.vllm_base_url is None else cfg.vllm_base_url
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

    def _filter_candidates(self, candidates: list[ModelInfo],
                           ctx: SelectionContext) -> tuple[list[ModelInfo], dict[str, list[str]]]:
        """Filter by availability, context, and optional locality. Return filtered list and reasons per model name."""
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
            if mi.name in getattr(self, "_temp_unavailable_models", set()):
                r.append("temporarily_unavailable(model)")
            if mi.provider in getattr(self, "_temp_unavailable_providers", set()):
                r.append("temporarily_unavailable(provider)")
            if r:
                reasons[mi.name] = r
            else:
                filtered.append(mi)
                reasons[mi.name] = []  # << capture "no reasons" for included models
        return filtered, reasons

    def _probe_provider_available(self, host: str) -> bool:
        """
        Say whether a remote host answers, by a billed 1-token completion with a tiny timeout.

        Only sent when availability_probe and availability_probe_allow_costly are
        both on; otherwise the host's credentials are taken as enough. It goes to
        the host's cheapest chat model with a known price; a host without one
        counts as available. Results cached by host for availability_probe_ttl_sec.
        """
        cfg = self._config or LLMConfig()
        if not (cfg.availability_probe and cfg.availability_probe_allow_costly):
            return True

        now    = time.time()
        ttl    = float(getattr(cfg, "availability_probe_ttl_sec", 60.0) or 60.0)
        cached = self._availability_cache.get(host)
        if cached and (now - cached[1] < ttl):
            return bool(cached[0])

        # The loaded rows and verdicts can be those of a laxer temporary config (alternative_model),
        # but a request is only sent to what the applied config clears.
        rows = [row for name, row in self._entries.items()
                if row.host == host and row.is_chat and row.price_known
                and (name in self._applied_cleared or not cfg.only_cleared_models)]
        if not rows:
            return True
        model = min(rows, key=lambda row: (row.price_input  or 0.0) * cfg.assumed_prompt_tokens
                                        + (row.price_output or 0.0) * cfg.assumed_output_tokens).name

        ok = False
        try:
            # Not _ensure_litellm(), which raises ImportError: without litellm the
            # model is simply unavailable (see the except below).
            import litellm  # type: ignore
            redirect = self._redirect_of(model, litellm) if cfg.only_cleared_models else ""
            if redirect:  # a probe is a request too; not cached, so clearing the setting takes effect at once
                self._warn_refused(host, "unavailable", redirect)
                return False
            # Minimal completion. Guard with tiny timeout & 1 token.
            try:
                logging.warning("Availability probe: doing 1-token completion for %s", model)
                kwargs = dict(
                    messages=[{"role": "user", "content": "ping"}],
                    max_tokens=1,
                    **self._temperature_args(model, 0),
                    **self._litellm_call_args(model),
                )

                # Respect a tiny timeout if litellm supports it
                # (newer versions accept request_timeout; older may ignore)
                if "request_timeout" not in kwargs:
                    kwargs["request_timeout"] = float(getattr(cfg, "availability_probe_timeout", 1.0) or 1.0)

                # Call with minimal retries; failures should be fast.
                comp_with_retries = getattr(litellm, "completion_with_retries", None)
                if callable(comp_with_retries):
                    comp_with_retries(num_retries=1, **kwargs)  # one attempt: it is billed
                else:
                    litellm.completion(**kwargs)
                ok = True
            except Exception as e:
                if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("availability probe (1-token completion) failed for %s: %s", model, e)
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("availability probe setup failed for %s: %s", model, e)
            ok = False
        self._availability_cache[host] = (ok, now)
        return ok

    def _is_provider_available(self, provider: str, model: str) -> bool:
        """Say whether a loaded model can be called: a local one was discovered, a remote one's host has credentials."""
        row = self._entries.get(model)
        if row is None:
            return False
        if row.is_local:
            return True
        if not credentials_present(self._hosts[row.host], os.environ):
            return False
        # Optional probe + cached result to avoid "env set but broken" DX
        try:
            if not self._probe_provider_available(row.host):
                return False
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("Ignoring availability probe failure for %s/%s: %s", provider, model, e)
            # Fail-open to avoid blocking selection entirely on probe hiccups
        return True

    def _build_model_info(self, model: str, cfg: LLMConfig) -> ModelInfo:
        """Build ModelInfo for a given model name from its catalogue row and the config's score overrides."""
        entry                  = self.model_info.get(model, {})
        row                    = self._entries.get(model)
        provider               = entry.get("provider", "Unknown")
        available              = self._is_provider_available(provider, model)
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
            meta["price_unknown"] = True  # the prices below are placeholders; see _selection_pool()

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
            meta=meta,
            host=entry.get("host", ""),
            lab=entry.get("lab"),
            max_output_tokens=row.max_output if row else None,
            release_date=row.release_date if row else None,
            code_skill_source=code_source,
            general_skill_source=general_source,
        )

    def _ensure_litellm(self) -> None:
        """
        Ensure LiteLLM is imported and ready to use.

        Raises:
            ImportError: If litellm is not installed.
        """
        if self._litellm_ready:
            return
        try:
            import litellm  # type: ignore
            self._litellm_mod   = litellm
            self._litellm_ready = True
        except ImportError as e:
            raise ImportError(f"LiteLLM is enabled but not installed. 'pip install litellm' Error: {e}") from e

    def _should_ban_provider_for(self, exc: Exception) -> bool:
        """
        Return True only for likely provider-wide issues. We avoid banning the provider
        for BadRequest/unknown-model style errors so a single bad alias doesn't knock out
        the whole vendor.
        """
        msg = str(exc).casefold()
        # Heuristics for "broad" provider problems
        provider_wide_hints = (
            "rate limit", "ratelimit", "too many requests",
            "service unavailable", "temporarily unavailable",
            "overloaded", "timeout", "timed out",
            "connection error", "api connection", "dns",
            "authentication error", "invalid api key", "unauthorized"
        )
        # Heuristics for "bad request / model not found" -> DO NOT provider-ban
        model_only_hints = (
            "llm provider not provided",    # LiteLLM unknown model/provider mapping
            "invalid request", "bad request",
            "unknown model", "model not found",
            "unsupported model", "unrecognized model"
        )
        if any(h in msg for h in model_only_hints):
            return False
        return any(h in msg for h in provider_wide_hints)

    # --- BEGIN: rate throttling helpers ---

    def _init_rate_db(self, path: Path) -> None:
        """Initialize the SQLite rate log if not already present."""
        import sqlite3
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(os.fspath(path), timeout=5.0, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS requests(
                provider   TEXT NOT NULL,
                model      TEXT NOT NULL,   -- '*' when bucket is provider-wide
                ts         REAL NOT NULL,   -- time.time()
                tokens_in  INTEGER NOT NULL,
                tokens_out INTEGER NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_req_scope ON requests(provider, model, ts)")
        finally:
            conn.close()

    def _get_rate_limits_for(self, model: str) -> dict[str, int | str]:
        """Return the rate limit dict for a given model, with defaults filled in."""
        entry = self.model_info.get(model, {}) or {}
        rl    = entry.get("rate_limit") or {}
        return {
            "scope"  : str(rl.get("scope") or "provider"),   # "provider" | "model"
            "rpm"    : int(rl.get("rpm")    or 0),           # 0 = unlimited
            "tpm_in" : int(rl.get("tpm_in") or 0),
            "tpm_out": int(rl.get("tpm_out") or 0),
            "tpm_sum": int(rl.get("tpm_sum") or 0),          # OPTIONAL blanket cap
        }

    def _effective_scope_bucket(self, provider: str,
                                model: str, scope: str) -> tuple[str, str]:
        """
        Return the (provider, model) tuple to use for rate limiting based on scope.
        If scope=="provider", model is replaced with "*".
        """
        # provider bucket stores model='*'; model bucket stores the model
        return (provider, "*") if scope == "provider" else (provider, model)

    def _estimate_tokens_io(self, messages: list[dict[str, Any]],
                            model: str, max_tokens: int) -> tuple[int, int]:
        """Estimate input/output tokens for rate limiting purposes."""
        try:
            inp = int(self._count_chat_tokens(messages, model))
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_count_chat_tokens(messages, model) failed for %s, %s: %s", messages, model, e
            )
            inp = 0
        return inp, int(max_tokens)

    def _throttle_if_needed(self, provider: str, model: str,
                            tokens_in: int, tokens_out: int) -> None:
        """
        Enforce RPM / TPM_IN / TPM_OUT / TPM_SUM over a sliding 60s window
        using a cross-process SQLite log. Inserts a row before sending to
        serialize bursts across agents/processes.
        """
        cfg = self._config or LLMConfig()
        if not cfg.rate_throttle:
            return

        try:
            self._init_rate_db(cfg.rate_db_path)
        except Exception as e:  # fail-open, as for the other throttle-store problems below
            logging.warning("Rate throttling skipped: can't use the rate log at %s: %s", cfg.rate_db_path, e)
            return

        import time
        import sqlite3
        now     = time.time()
        rl      = self._get_rate_limits_for(model)
        scope   = str(rl["scope"])
        rpm     = int(rl["rpm"])
        tpm_in  = int(rl["tpm_in"])
        tpm_out = int(rl["tpm_out"])
        tpm_sum = int(rl["tpm_sum"])

        # Apply headroom so we don't run into boundary flapping
        head = float(getattr(cfg, "rate_headroom", 1.0) or 1.0)
        if head <= 0.0 or head > 1.0:
            head = 1.0
        rpm     = int(rpm     * head) if rpm     > 0 else 0
        tpm_in  = int(tpm_in  * head) if tpm_in  > 0 else 0
        tpm_out = int(tpm_out * head) if tpm_out > 0 else 0
        tpm_sum = int(tpm_sum * head) if tpm_sum > 0 else 0

        # Unlimited?
        if rpm == 0 and tpm_in == 0 and tpm_out == 0 and tpm_sum == 0:
            return

        bucket_provider, bucket_model = self._effective_scope_bucket(provider, model, scope)
        conn = sqlite3.connect(str(cfg.rate_db_path), timeout=5.0, isolation_level=None)
        try:
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")  # lock to make check+insert atomic
            window_start = now - 60.0

            # Scope filter
            where  = "provider=? AND model=? AND ts>=?"
            params = (bucket_provider, bucket_model, window_start)

            need_sleep = 0.0

            # Requests per minute
            if rpm > 0:
                cur.execute(f"SELECT COUNT(*) FROM requests WHERE {where}", params)
                used_req = int(cur.fetchone()[0])
                if used_req >= rpm:
                    # when does the oldest in-window request expire?
                    cur.execute(f"""
                        SELECT MIN(ts) FROM (
                        SELECT ts FROM requests WHERE {where} ORDER BY ts DESC LIMIT ?
                        )
                    """, params + (rpm,))
                    oldest = float(cur.fetchone()[0] or now)
                    need_sleep = max(need_sleep, (oldest + 60.0) - now)

            # Tokens per minute (in/out/sum)
            oversized = False

            def _wait_for_room(col: str, cap: int, new: int) -> float:
                """
                Return the seconds until the window has room for 'new' more of 'col' under 'cap'.

                A request bigger than 'cap' on its own can never fit; it waits for an
                empty window instead and is then sent anyway (see 'oversized').
                """
                nonlocal oversized
                cur.execute(f"SELECT ts, {col} FROM requests WHERE {where} ORDER BY ts ASC", params)
                rows  = cur.fetchall()
                total = sum(int(t) for _, t in rows)
                if total + new <= cap:
                    return 0.0
                if new > cap:
                    oversized = True
                    return (float(rows[-1][0]) + 60.0) - now if rows else 0.0
                # Wait until enough of the oldest requests have left the window.
                for ts, t in rows:
                    total -= int(t)
                    if total + new <= cap:
                        return (float(ts) + 60.0) - now
                return 0.0  # unreachable: with every row gone, total + new = new <= cap

            if tpm_in > 0:
                need_sleep = max(need_sleep, _wait_for_room("tokens_in", tpm_in, int(tokens_in)))
            if tpm_out > 0:
                need_sleep = max(need_sleep, _wait_for_room("tokens_out", tpm_out, int(tokens_out)))
            if tpm_sum > 0:
                need_sleep = max(need_sleep, _wait_for_room("(tokens_in + tokens_out)", tpm_sum,
                                                            int(tokens_in) + int(tokens_out)))

            if need_sleep > 0.0:
                cur.execute("COMMIT")   # release lock while sleeping
                time.sleep(max(0.0, need_sleep))
                # check again: other processes may have used the room meanwhile
                self._throttle_if_needed(provider, model, tokens_in, tokens_out)
                return

            if oversized:
                logging.warning("%s/%s: this request alone exceeds the per-minute token cap "
                                "(with %.0f%% headroom); sending it now that the rate window is "
                                "empty, though the provider may still refuse it.",
                                provider, model, head * 100)

            # Reserve capacity by recording now (serialize bursts)
            cur.execute(
                "INSERT INTO requests(provider, model, ts, tokens_in, tokens_out) VALUES (?,?,?,?,?)",
                (bucket_provider, bucket_model, now, int(tokens_in), int(tokens_out)),
            )
            cur.execute("COMMIT")
        except Exception as e1:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_throttle_if_needed failed for %s/%s: %s", provider, model, e1
            )
            try:
                cur.execute("ROLLBACK")
            except Exception as e2:
                if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                    "_throttle_if_needed ROLLBACK failed for %s/%s: %s", provider, model, e2
                )
            # fail-open on throttle store problems
            return
        finally:
            conn.close()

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

    @staticmethod
    def _extract_text_from_openai_like(resp: Any) -> str:
        """Normalize content extraction across dict/object forms."""
        def as_text(content: Any) -> str:
            """Return message content as text: lists of text segments joined, None as ""."""
            if content is None:
                return ""
            if isinstance(content, list):  # Anthropic / segment-style content
                parts = []
                for seg in content:
                    if isinstance(seg, dict):
                        if isinstance(seg.get("text"), str):
                            parts.append(seg["text"])
                        elif seg.get("type") == "output_text" and isinstance(seg.get("content"), str):
                            parts.append(seg["content"])
                return "".join(parts)
            return content if isinstance(content, str) else str(content)

        # pydantic-like / attribute
        try:
            return as_text(resp.choices[0].message.content)  # type: ignore[attr-defined]
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_extract_text_from_openai_like: pydantic-like extraction failed for %s: %s", resp, e
            )
        # dict-like
        try:
            return as_text(resp["choices"][0]["message"]["content"])  # type: ignore[index]
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_extract_text_from_openai_like: dict-like extraction failed for %s: %s", resp, e
            )
        # object-like with dict message
        try:
            return as_text(resp.choices[0].message["content"])  # type: ignore[index]
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_extract_text_from_openai_like: object-like extraction failed for %s: %s", resp, e
            )
        # completion-style (no chat message wrapper)
        try:
            return resp["choices"][0]["text"]  # type: ignore[index]
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_extract_text_from_openai_like: completion-style extraction failed for %s: %s", resp, e
            )
        try:
            return resp.choices[0].text  # type: ignore[attr-defined]
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_extract_text_from_openai_like: completion-style extraction failed for %s: %s", resp, e
            )
        # delta fragments (best-effort)
        try:
            d = resp["choices"][0].get("delta")  # type: ignore[index]
            if isinstance(d, dict):
                if "content" in d and isinstance(d["content"], str):
                    return d["content"]
                if "text" in d and isinstance(d["text"], str):
                    return d["text"]
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_extract_text_from_openai_like: delta extraction failed for %s: %s", resp, e
            )
        # As last resort, stringify
        return str(resp)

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

    def _count_chat_tokens(self, messages: list[dict[str, Any]], model: str) -> int:
        """
        Return token count for a chat payload.
        Prefers litellm.token_counter(messages=...) to include role/markup overhead,
        otherwise falls back to self.tokenize() on joined text with a tiny overhead.
        A local model always gets the fallback; see tokenize().
        """
        model = self._canonical(model)
        row   = self._entries.get(model)
        local = row is not None and row.is_local

        # 1) Prefer litellm's chat-aware counter
        try:
            import importlib
            litellm = None if local else getattr(self, "_litellm_mod", None) or importlib.import_module("litellm")  # type: ignore
            token_counter = getattr(litellm, "token_counter", None)
            if callable(token_counter):
                res = token_counter(model=self._litellm_call_args(model)["model"], messages=messages)
                if isinstance(res, dict):
                    for k in ("input_tokens", "total_tokens", "num_tokens"):
                        v = res.get(k)
                        if isinstance(v, (int, float)):
                            return int(v)
                elif isinstance(res, int):
                    return int(res)
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_count_chat_tokens: litellm.token_counter failed for %s: %s", model, e
            )

        # 2) Fallback: join textual parts and use self.tokenize()
        chunks: list[str] = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, str):
                chunks.append(c)
            elif isinstance(c, list):
                # e.g., Anthropic-style [{"type":"text","text": "..."}]
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        t = part.get("text")
                        if isinstance(t, str):
                            chunks.append(t)
        text = "\n".join(chunks)
        tokens = self.tokenize(text, model)

        # 3) Tiny overhead heuristic for chat separators (mostly OpenAI-style ChatML)
        try:
            provider = (self.model_info.get(model, {}) or {}).get("provider", "")
            if isinstance(provider, str) and provider.strip() == "OpenAI":
                 tokens += 4 * len(messages) + 2
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_count_chat_tokens: tiny overhead heuristic failed for %s: %s", model, e
            )
        return int(tokens)

    def tokenize(self, text: str, model: str | None = None) -> int:
        """
        Return the number of tokens in 'text' under the tokenizer best-suited to 'model'.

        Preference order:
        1) LiteLLM's token counters (if importable)
        2) tiktoken with OpenAI-family heuristics (o200k_base vs cl100k_base)
        3) Rough heuristic fallback

        A local model always gets the rough heuristic: the libraries may download
        a tokenizer, which stalls when the internet is down.

        Args:
            text: The input text to tokenize.
            model: The model to use for tokenization, by canonical name or bare id (optional).

        Returns:
            The number of tokens in the input text.

        Raises:
            ValueError: If tokenization fails, or several active hosts offer the bare model id.
        """
        if not text:
            return 0

        if model is None:
            model = self._selected.name if self._selected else ""
        model         = self._canonical(model)
        row           = self._entries.get(model)
        if row is not None and row.is_local:
            return self._rough_token_count(text)
        litellm_model = self._litellm_call_args(model)["model"]

        entry    = self.model_info.get(model, {})
        provider = (entry.get("provider") or "").strip()

        # --- 1) LiteLLM counters (if the library is available) ---
        try:
            import importlib
            litellm = importlib.import_module("litellm")  # type: ignore

            # Preferred: get_num_tokens(model=..., text=...)
            get_num_tokens = getattr(litellm, "get_num_tokens", None)
            if callable(get_num_tokens):
                try:
                    return int(get_num_tokens(model=litellm_model, text=text))
                except Exception as e:
                    if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                        "_count_chat_tokens: litellm.get_num_tokens failed for %s: %s", model, e
                    )

            # Fallbacks: token_counter APIs across versions
            token_counter = getattr(litellm, "token_counter", None)
            if token_counter:
                # Some versions accept raw text
                try:
                    out = token_counter(model=litellm_model, text=text)
                    if isinstance(out, int):
                        return int(out)
                except Exception as e:
                    if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                        "_count_chat_tokens: litellm.token_counter (raw text) failed for %s: %s", model, e
                    )
                # Others want chat messages, returning a dict
                try:
                    out = token_counter(model=litellm_model, messages=[{"role": "user", "content": text}])
                    if isinstance(out, dict):
                        for k in ("input_tokens", "total_tokens", "num_tokens"):
                            v = out.get(k)
                            if isinstance(v, (int, float)):
                                return int(v)
                except Exception as e:
                    if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                        "_count_chat_tokens: litellm.token_counter (chat messages) failed for %s: %s", model, e
                    )
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "_count_chat_tokens: litellm.token_counter failed for %s: %s", model, e
            )

        # --- 2) tiktoken heuristics (works well for OpenAI families) ---
        try:
            import tiktoken  # type: ignore

            enc_name = "cl100k_base"
            m        = model.casefold()

            # Use o200k_base for OpenAI's o*/4o/4.1/5 families (long-context tokenization)
            if provider == "OpenAI" or m.startswith(("gpt", "o")):
                if any(x in m for x in ("gpt-4.1", "gpt-4o", "gpt-5", "o1", "o3", "o4", "4.1", "4o")):
                    enc_name = "o200k_base"

            try:
                enc = tiktoken.get_encoding(enc_name)
            except Exception as e:
                if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                    "tiktoken.get_encoding(%s) failed for %s: %s", enc_name, model, e
                )
                # fallback to cl100k_base if the preferred encoding is unavailable
                enc = tiktoken.get_encoding("cl100k_base")

            return len(enc.encode(text))
        except Exception as e:
            if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                "tiktoken-based tokenization failed for %s: %s", model, e
            )

        # --- 3) Rough heuristic fallback (no libs / no server tokenizer) ---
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
        import math
        import re
        s = text if isinstance(text, str) else str(text)
        # Count word-like + punctuation chunks; ensure at least 1
        rough = len(re.findall(r"\w+|[^\s\w]", s, flags=re.UNICODE))
        if rough == 0:
            rough = math.ceil(len(s) / 4.0) or 1
        return int(rough)
