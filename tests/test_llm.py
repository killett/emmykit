"""`LLMs` model selection, run entirely offline.

The catalogue is a small sample handed to each `LLMs`. Only an OpenAI key is
set, the internet check reports success, and every real socket connection
fails, so a test that reached the network would notice.
"""

from __future__ import annotations

import os
import re
import socket
import sqlite3
import sys
import time
import types
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from emmykit import llm
from emmykit.llm import LLMConfig, LLMs, LocalEndpoint, PolicyConflictError
from emmykit.llm.catalogue import Catalogue
from emmykit.llm.policy import DEFAULT_POLICY_PATH, PolicyError, load_policy
from tests._llm_samples import sample_catalogue

# Restrict selection to OpenAI, and skip the availability probe, so a set API
# key is enough.
CONFIG = {"provider_filter": "OpenAI", "availability_probe": False}


@pytest.fixture(autouse=True)
def offline_with_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake an OpenAI key and a working connection; refuse every real connection."""
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("tests must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(llm, "is_internet_available", lambda *args, **kwargs: True)
    for var in ("ANTHROPIC_API_KEY", "MISTRAL_API_KEY", "MIRROR_API_KEY", "VLLM_BASE_URL",
                "EMMYKIT_LLM_REFRESH", "EMMYKIT_LLM_POLICY", "LLM_MODEL_SCORES_JSON"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


def _llms() -> LLMs:
    """Return an `LLMs` that takes its candidates from the sample catalogue."""
    return LLMs(catalogue=sample_catalogue())


def _openai_models(models: LLMs) -> set[str]:
    """Return the loaded OpenAI model names."""
    return {name for name, entry in models.model_info.items() if entry.get("provider") == "OpenAI"}


def test_apply_config_selects_a_model_from_the_allowed_provider() -> None:
    """Selection runs and honours the provider filter.

    Fails with NameError if `dataclasses.replace` isn't imported, as in 0.3.0–0.6.3.
    """
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))

    assert models.provider == "OpenAI"
    assert models.model in _openai_models(models)


def test_get_config_returns_a_copy_of_the_applied_config() -> None:
    """Changing the returned config doesn't change the one in use."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, max_tokens=500))

    copy = models.get_config()
    copy.max_tokens = 1

    assert models.get_config().max_tokens == 500
    assert models.get_config().provider_filter == "OpenAI"


def test_refresh_selection_keeps_the_same_model_when_nothing_changed() -> None:
    """Re-running selection on an unchanged config picks the same model."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))
    chosen = models.model

    models.refresh_selection()

    assert models.model == chosen


# --- rate throttle -----------------------------------------------------------

class _SleptForever(BaseException):
    """Raised by the fake sleep; a BaseException, so the throttle's fail-open can't swallow it."""


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Make time.time a fake clock that time.sleep advances; return the list of sleeps."""
    now = [1_000_000.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) > 5:
            raise _SleptForever(sleeps)
        now[0] += seconds

    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", sleep)
    return sleeps


@pytest.fixture
def throttled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LLMs:
    """An LLMs whose model may take 1000 input tokens a minute (900 after the 0.9 headroom)."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_db_path=tmp_path / "rate.db"))
    limits = {"scope": "model", "rpm": 0, "tpm_in": 1000, "tpm_out": 0, "tpm_sum": 0}
    monkeypatch.setattr(models, "_get_rate_limits_for", lambda model: limits)
    return models


def _rows(models: LLMs) -> int:
    """Count the requests recorded in the rate log."""
    # closing(): a sqlite3 connection's own `with` commits but doesn't close.
    with closing(sqlite3.connect(models.get_config().rate_db_path)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0])


def test_throttle_waits_until_the_oldest_request_leaves_the_window(
    throttled: LLMs, clock: list[float]
) -> None:
    """500 + 500 input tokens exceed 900, so the second waits for the first to expire."""
    throttled._throttle_if_needed("OpenAI", throttled.model, 500, 0)
    time.sleep(15)

    throttled._throttle_if_needed("OpenAI", throttled.model, 500, 0)

    assert clock == [15, pytest.approx(45.0)]
    assert _rows(throttled) == 2


def test_oversized_request_is_sent_at_once_when_the_window_is_empty(
    throttled: LLMs, clock: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """A request bigger than the cap on its own goes out with a warning, not after a wait.

    Fails, by sleeping forever, if the throttle waits for room that can never exist.
    """
    throttled._throttle_if_needed("OpenAI", throttled.model, 2000, 0)

    assert clock == []
    assert _rows(throttled) == 1
    assert "exceeds the per-minute token cap" in caplog.text


def test_oversized_request_waits_only_for_an_empty_window(
    throttled: LLMs, clock: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """With other traffic in the window, an oversized request waits for it to clear, once."""
    throttled._throttle_if_needed("OpenAI", throttled.model, 100, 0)
    time.sleep(10)

    throttled._throttle_if_needed("OpenAI", throttled.model, 2000, 0)

    assert clock == [10, pytest.approx(50.0)]
    assert _rows(throttled) == 2
    assert "exceeds the per-minute token cap" in caplog.text


# --- selection with overrides and after reconnecting --------------------------

def test_alternative_model_scores_with_its_own_overrides() -> None:
    """multi_objective under overrides picks what apply_config with those settings picks.

    Fails if the strategy reads its weights from the applied config, ignoring
    the overrides it was asked to use.
    """
    overrides = {"weight_price": 0.0, "weight_code_skill": 10.0}
    scores = {"openai/gpt-6-sol": {"code": 0.9}, "openai/gpt-6-luna": {"code": 0.5}, "openai/gpt-5-mini": {"code": 0.2}}
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, model_scores=scores))
    reference = _llms()
    reference.apply_config(LLMConfig(**CONFIG, **overrides, model_scores=scores))
    assert (models.model, reference.model) == ("openai/gpt-5-mini", "openai/gpt-6-sol")

    assert models.alternative_model(strategy="multi_objective", **overrides).name == "openai/gpt-6-sol"


LLAMACPP = LocalEndpoint(name="llamacpp", base_url="http://localhost:8080", models={"llama-local": "meta"})


def _serving(*model_ids: str, asked: list[str] | None = None) -> Callable[..., Any]:
    """Return a stand-in for `_http_get_json` whose server lists `model_ids`; URLs go to `asked`."""
    def get_json(url: str, timeout: float = 2.0, headers: Mapping[str, str] | None = None) -> Any:
        if asked is not None:
            asked.append(url)
        return {"data": [{"id": model_id} for model_id in model_ids]} if url.endswith("/v1/models") else None
    return get_json


def test_refresh_after_reconnecting_no_longer_forces_local_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Being offline once doesn't pin only_local_models=True for good.

    Fails if refresh_selection re-applies the resolved config, in which the
    offline check had already switched only_local_models on.
    """
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    online = [False]
    monkeypatch.setattr(llm, "is_internet_available", lambda *args, **kwargs: online[0])

    models.apply_config(LLMConfig(availability_probe=False, local_endpoints=[LLAMACPP]))
    assert models.get_config().only_local_models is True  # forced while offline
    assert models.model == "local:llamacpp/llama-local"

    online[0] = True
    models.refresh_selection()

    assert models.get_config().only_local_models is False


# --- send_prompt preflight, rate-store failures, litellm absence, retries ------

class _Sent(BaseException):
    """Raised by a fake completion call; a BaseException, so no handler swallows it."""


def test_prompt_filling_the_context_window_is_a_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prompt that leaves no room for a reply raises before anything is sent.

    Fails if the error is swallowed and the request goes out with max_tokens=0.
    """
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    monkeypatch.setattr(models, "_get_model_pricing_and_context", lambda model: (0.0, 0.0, 100))
    monkeypatch.setattr(models, "_count_chat_tokens", lambda messages, model: 150)

    def send(*args: object, **kwargs: object) -> object:
        raise _Sent(kwargs.get("max_tokens"))

    monkeypatch.setattr(models, "_call_with_backoff", send)
    with pytest.raises(ValueError, match="fully occupies"):
        models.send_prompt("hello", "be brief", model=models.model, temperature=0.0)


def test_unusable_rate_store_skips_throttling_instead_of_failing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A rate database that can't be created turns throttling off for the call, with a warning."""
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("")
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_db_path=blocker / "rate.db"))

    models._throttle_if_needed("OpenAI", models.model, 10, 10)

    assert "throttling" in caplog.text


def test_missing_litellm_makes_a_model_unavailable_not_the_process_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The availability probe reports False without litellm; it must not call sys.exit."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))
    models._config = LLMConfig(**CONFIG | {"availability_probe": True, "availability_probe_allow_costly": True})
    monkeypatch.setattr(models, "_litellm_ready", False)
    monkeypatch.setitem(sys.modules, "litellm", None)

    assert models._probe_provider_available("OpenAI", "openai/gpt-5-mini") is False


def test_send_prompt_without_litellm_raises_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """send_prompt with litellm missing is an ImportError saying so, not sys.exit."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    monkeypatch.setattr(models, "_litellm_ready", False)
    monkeypatch.setitem(sys.modules, "litellm", None)

    with pytest.raises(ImportError, match=r"^LiteLLM is enabled but not installed\. 'pip install litellm' Error: "):
        models.send_prompt("hello", "be brief", model=models.model, temperature=0.0)


class _Down(Exception):
    """A provider error from the fake completion call."""


def test_send_prompt_raises_when_every_failover_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once the failover runs out of models, send_prompt raises RuntimeError chained to the last error."""
    cat = sample_catalogue()
    # More models than failover attempts, so the last error is a provider's, not an empty pool.
    spares = [replace(cat.entries["openai/gpt-6-luna"], model_id=f"gpt-6-spare-{i}") for i in range(6)]
    models = LLMs(catalogue=cat.extended([], spares))
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    monkeypatch.setattr(models, "_litellm_ready", True)
    tried: list[str] = []

    def down(litellm: object, **kwargs: object) -> object:
        tried.append(str(kwargs["model"]))
        raise _Down(f"{kwargs['model']} is down")

    monkeypatch.setattr(models, "_call_with_backoff", down)
    first = models.model

    with pytest.raises(RuntimeError, match=rf"^LiteLLM request failed for model '{re.escape(first)}' and iterative failover also failed\. ") as excinfo:
        models.send_prompt("hello", "be brief", model=first, temperature=0.0)

    assert tried[0] == first and len(tried) > 1
    assert isinstance(excinfo.value.__cause__, _Down)
    assert str(excinfo.value.__cause__) == f"{tried[-1]} is down"


def test_paid_availability_probe_makes_one_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 1-token probe is billed, so it is tried exactly once.

    Fails if it passes max_retries=0, which completion_with_retries ignores in
    favour of num_retries (default 3 attempts).
    """
    litellm = pytest.importorskip("litellm")
    attempts: list[str] = []

    def completion(*args: object, **kwargs: object) -> object:
        attempts.append(str(kwargs.get("model")))
        raise RuntimeError("auth failed")

    monkeypatch.setattr(litellm.main, "completion", completion)
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))
    models._config = LLMConfig(**CONFIG | {"availability_probe": True, "availability_probe_allow_costly": True})

    assert models._probe_provider_available("OpenAI", "openai/gpt-5-mini") is False
    assert attempts == ["openai/gpt-5-mini"]


def test_send_under_tenacity_retries_a_non_rate_limit_error_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Under Tenacity, LiteLLM's own retry layer makes two attempts (one retry), not three."""
    litellm = pytest.importorskip("litellm")
    attempts: list[int] = []

    def completion(*args: object, **kwargs: object) -> object:
        attempts.append(1)
        raise RuntimeError("server error")

    monkeypatch.setattr(litellm.main, "completion", completion)
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_db_path=tmp_path / "rate.db"))

    with pytest.raises(RuntimeError, match="server error"):
        models._call_with_backoff(litellm, model=models.model, messages=[])
    assert len(attempts) == 2


# --- candidates from the catalogue --------------------------------------------

def _considered(models: LLMs) -> set[str]:
    """Return every model name a caller can see after `apply_config`."""
    return (set(models.model_info)
            | {mi.name for mi in models.list_candidates()}
            | {row["name"] for row in models.describe_selection().get("considered", [])})


def _policy_file(tmp_path: Path, overrides: str) -> Path:
    """Write the packaged policy with some `[overrides]` lines added."""
    path = tmp_path / "policy.toml"
    path.write_text(DEFAULT_POLICY_PATH.read_text(encoding="utf-8") + f"\n{overrides}\n", encoding="utf-8")
    return path


def test_only_hosts_with_credentials_are_loaded() -> None:
    """Fails if a host with no key, such as Anthropic here, is loaded."""
    models = _llms()
    models.apply_config(LLMConfig(availability_probe=False, only_cleared_models=False))
    assert {entry["host"] for entry in models.model_info.values()} == {"openai"}


def test_an_empty_api_key_is_not_a_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a key variable that is set but empty makes its host active."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(RuntimeError, match="No candidates"):
        _llms().apply_config(LLMConfig(availability_probe=False))


def test_the_cheapest_known_price_wins_by_default() -> None:
    """Fails if the row's price, host, lab, limits or sources don't reach `ModelInfo`."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))
    chosen = models.selected
    assert chosen is not None
    assert (chosen.name, chosen.provider) == ("openai/gpt-5-mini", "OpenAI")
    assert (chosen.host, chosen.lab, chosen.context_window) == ("openai", "openai", 200_000)
    assert (chosen.input_cost_per_token, chosen.output_cost_per_token) == pytest.approx((0.25e-6, 1e-6))
    assert (chosen.max_output_tokens, chosen.release_date) == (64_000, "2026-06-01")
    assert (chosen.meta["source"], chosen.meta["lab_source"]) == ("models.dev", "family")


def test_embeddings_deprecated_and_unpriced_models_are_not_candidates() -> None:
    """Fails if any of the three kinds is offered, or a normal chat model is lost."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))
    _, reasons = models.alternative_model(strategy="cheapest", return_reasons=True)

    assert {mi.name for mi in models.list_candidates()} == {
        "openai/gpt-6-sol", "openai/gpt-6-luna", "openai/gpt-5-mini"}
    assert reasons["openai/gpt-free"] == ["unknown_price"]
    assert not {"openai/gpt-4o", "openai/text-embedding-3-small"} & set(models.model_info)


def test_an_unknown_price_is_flagged_on_the_model() -> None:
    """Fails if the flag is missing on an unpriced row, or set on a priced one."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, allow_unknown_price=True))
    assert {mi.name for mi in models.list_candidates() if mi.meta.get("price_unknown")} == {"openai/gpt-free"}


def test_an_unknown_context_is_zero_and_fails_any_minimum() -> None:
    """Fails if a context the catalogue lacks is replaced by a plausible one."""
    cat = sample_catalogue()
    row = replace(cat.entries["openai/gpt-5-mini"], context=None)
    models = LLMs(catalogue=cat.extended([], [row]))
    models.apply_config(LLMConfig(**CONFIG))
    assert models.selected is not None and models.selected.context_window == 0

    models.apply_config(LLMConfig(**CONFIG, min_context_tokens=1))
    assert "openai/gpt-5-mini" not in {mi.name for mi in models.list_candidates()}


@pytest.mark.parametrize("setting", [
    {"model_filter": "openai/gpt-4o"},
    {"candidate_models": ["openai/gpt-4o"]},
])
def test_a_deprecated_model_is_used_only_when_named(setting: dict[str, Any], caplog: pytest.LogCaptureFixture) -> None:
    """Fails if naming it doesn't admit it, or admits it without a warning."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, **setting))
    assert models.model == "openai/gpt-4o"
    assert "openai/gpt-4o is deprecated" in caplog.text


def test_naming_an_embedding_model_does_not_make_it_a_candidate() -> None:
    """Fails if naming a model that can't chat lets it through like a deprecated one."""
    with pytest.raises(RuntimeError, match="No candidates"):
        _llms().apply_config(LLMConfig(**CONFIG, only_cleared_models=False,
                                       model_filter="openai/text-embedding-3-small"))


def test_a_name_outside_the_catalogue_is_not_available() -> None:
    """Fails if an unknown model is taken as available, or as free."""
    with pytest.raises(RuntimeError, match="provider_not_available.*unknown_price"):
        _llms().apply_config(LLMConfig(availability_probe=False, only_cleared_models=False,
                                       candidate_models=["openai/gpt-nope"]))


def test_hosts_setting_narrows_the_active_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if `hosts` is ignored, or loads a host that has no key."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(availability_probe=False, hosts=["anthropic", "mistral"]))
    assert {entry["host"] for entry in models.model_info.values()} == {"anthropic"}


def test_hosts_given_as_one_string_means_that_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a string is searched: "mirror-x" would admit the host "mirror"."""
    monkeypatch.setenv("MIRROR_API_KEY", "k")
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    config = LLMConfig(availability_probe=False, only_cleared_models=False, hosts="mistral")
    models.apply_config(config)
    assert {entry["host"] for entry in models.model_info.values()} == {"mistral"}

    with pytest.raises(RuntimeError, match="No candidates"):
        models.apply_config(replace(config, hosts="mirror-x"))


@pytest.mark.parametrize("wanted", ["Mistral", "mistral", ["mistral"]])
def test_provider_filter_takes_a_display_name_or_a_host_id(
    monkeypatch: pytest.MonkeyPatch, wanted: str | list[str]
) -> None:
    """Fails if only one of the two spellings matches."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(availability_probe=False, provider_filter=wanted))
    assert {mi.host for mi in models.list_candidates()} == {"mistral"}


def test_model_info_is_read_only() -> None:
    """Fails if a caller can add a model, or mark one as cleared."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))
    info: Any = models.model_info
    with pytest.raises(TypeError):
        info["x"] = {}
    with pytest.raises(TypeError):
        info["openai/gpt-5-mini"]["cleared"] = False


def test_model_info_keeps_the_old_shape() -> None:
    """Fails if a key is lost, or an unknown skill is given a number."""
    models = _llms()
    assert dict(models.model_info) == {}
    models.apply_config(LLMConfig(**CONFIG))
    entry = dict(models.model_info["openai/gpt-5-mini"])
    assert entry.pop("parameters") > 1e90
    assert dict(entry.pop("rate_limit")) == {"scope": "provider", "rpm": 50, "tpm_in": 30_000, "tpm_out": 8_000}
    assert entry == {"provider": "OpenAI", "host": "openai", "lab": "openai", "context": 200_000,
                     "code_skill": None, "general_skill": None, "TTFT": None, "speed": None,
                     "local": False, "runtime": None, "cleared": True}


def test_describe_selection_reports_where_the_catalogue_came_from() -> None:
    """Fails if the layer or the fetch time is missing or not plain data."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))
    assert models.describe_selection()["catalogue"] == {"layer": "memory", "fetched_at": "2026-12-24T12:00:00+00:00"}


def _recorded_loads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, dict[str, Any]]]:
    """Replace `load_catalogue` with one that returns the sample; return the calls it gets."""
    calls: list[tuple[Path, dict[str, Any]]] = []

    def load(cache_dir: Path, **kwargs: Any) -> Catalogue:
        calls.append((cache_dir, kwargs))
        return sample_catalogue()

    monkeypatch.setattr(llm, "load_catalogue", load)
    return calls


def test_without_an_injected_catalogue_the_cache_layers_are_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the settings aren't passed on, or each `apply_config` loads again."""
    calls = _recorded_loads(monkeypatch)
    models = LLMs()
    assert calls == []
    config = LLMConfig(**CONFIG, cache_dir=tmp_path, catalogue_refresh="never", catalogue_max_age=timedelta(hours=3))
    models.apply_config(config)
    models.apply_config(config)

    [(cache_dir, kwargs)] = calls
    assert (cache_dir, kwargs["refresh"], kwargs["max_age"]) == (tmp_path, "never", timedelta(hours=3))
    assert kwargs["now"].tzinfo is not None


@pytest.mark.parametrize(("value", "refresh"), [("never", "never"), (None, "auto")])
def test_catalogue_defaults_come_from_the_environment_when_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None, refresh: str
) -> None:
    """Fails if the environment is read when the config is made, or not at all."""
    calls = _recorded_loads(monkeypatch)
    config = LLMConfig(**CONFIG)
    monkeypatch.setenv("EMMYKIT_LLM_CACHE_DIR", str(tmp_path))
    if value is not None:
        monkeypatch.setenv("EMMYKIT_LLM_REFRESH", value)
    LLMs().apply_config(config)
    assert [(cache_dir, kwargs["refresh"]) for cache_dir, kwargs in calls] == [(tmp_path, refresh)]


# --- strict mode and the cleared policy ----------------------------------------

STRICT  = {"availability_probe": False, "only_cleared_models": True}
LENIENT = {"availability_probe": False, "only_cleared_models": False}


def test_strict_mode_never_loads_an_uncleared_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the Mistral-hosted DeepSeek or GLM row is visible anywhere."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, hosts=["mistral"]))
    cleared = {"mistral/mistral-large-4", "mistral/mistral-small-2603"}
    assert _considered(models) == cleared
    assert set(models._verdicts) == set(models._entries) == cleared
    assert set(models.get_config().candidate_models) == cleared


def test_lenient_mode_keeps_uncleared_models_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if an uncleared model is dropped, or shown as cleared."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(**LENIENT, hosts=["mistral"]))
    assert models.model_info["mistral/zai-glm-5-4"]["cleared"] is False
    assert models.model_info["mistral/mistral-large-4"]["cleared"] is True


@pytest.mark.parametrize("setting", ["candidate_models", "model_filter"])
def test_naming_an_uncleared_model_does_not_admit_it_in_strict_mode(
    monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    """Fails if an explicit request gets round the policy."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    with pytest.raises(RuntimeError, match="No candidates"):
        models.apply_config(LLMConfig(**STRICT, **{setting: ["mistral/zai-glm-5-4"]}))
    assert "mistral/zai-glm-5-4" not in _considered(models)
    assert models.model is None


def test_a_failed_strict_config_leaves_no_uncleared_model_from_a_lenient_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if selection finding nothing keeps the earlier lenient choice on show."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(**LENIENT, model_filter="mistral/zai-glm-5-4"))
    assert models.model == "mistral/zai-glm-5-4"

    with pytest.raises(RuntimeError, match="No candidates"):
        models.apply_config(LLMConfig(**STRICT, min_context_tokens=10**9))

    assert models.model is None
    assert models.list_candidates() == []
    assert "mistral/zai-glm-5-4" not in models.model_info


def test_a_policy_conflict_leaves_nothing_selected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a caller that catches the error can go on with the lenient selection."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(**LENIENT, model_filter="mistral/zai-glm-5-4"))
    policy = _policy_file(tmp_path, '"mistral/zai-glm-5-4" = true')

    with pytest.raises(PolicyConflictError, match="mistral/zai-glm-5-4"):
        models.apply_config(LLMConfig(**STRICT, policy_path=policy))

    assert models.model is None
    assert _considered(models) == set()
    with pytest.raises(PolicyConflictError):
        models.alternative_model(strategy="cheapest")


def test_a_temporary_lenient_config_does_not_change_what_strict_mode_shows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if `alternative_model` leaves its own rows loaded, on success or on error."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(**STRICT))
    before = (models.model, _considered(models), dict(models._verdicts))

    models.alternative_model(strategy="cheapest", only_cleared_models=False)
    assert (models.model, _considered(models), dict(models._verdicts)) == before

    with pytest.raises(RuntimeError, match="No candidates"):
        models.alternative_model(strategy="cheapest", only_cleared_models=False, min_context_tokens=10**9)
    assert (models.model, _considered(models), dict(models._verdicts)) == before


def test_a_conflict_on_a_host_without_credentials_does_not_stop_strict_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the policy is applied before inactive hosts are left out."""
    config = LLMConfig(**STRICT, policy_path=_policy_file(tmp_path, '"mistral/zai-glm-5-4" = true'))
    models = _llms()
    models.apply_config(config)
    assert models.provider == "OpenAI"

    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    with pytest.raises(PolicyConflictError, match="mistral/zai-glm-5-4"):
        models.apply_config(config)


@pytest.mark.parametrize("name", ["openai/gpt-4o", "openai/text-embedding-3-small"])
def test_an_override_for_a_model_that_is_no_candidate_is_not_a_conflict(tmp_path: Path, name: str) -> None:
    """Fails if a listed but deprecated or non-chat model reads as a misspelt override."""
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, policy_path=_policy_file(tmp_path, f'"{name}" = false')))
    assert models.model == "openai/gpt-5-mini"


def test_an_override_for_an_unlisted_model_still_stops_strict_mode(tmp_path: Path) -> None:
    """Fails if tolerating an override for a dropped row also hides a misspelt model."""
    policy = _policy_file(tmp_path, '"openai/gpt-6-soll" = false')
    with pytest.raises(PolicyConflictError, match="openai/gpt-6-soll"):
        _llms().apply_config(LLMConfig(**STRICT, policy_path=policy))


def test_an_override_for_an_unknown_host_stops_strict_mode(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a mistyped host silently disables a refusal."""
    policy = _policy_file(tmp_path, '"Openai/gpt-6-sol" = false')
    with pytest.raises(PolicyConflictError, match="Openai/gpt-6-sol") as excinfo:
        _llms().apply_config(LLMConfig(**STRICT, policy_path=policy))
    assert str(policy) in str(excinfo.value)
    assert "Openai/gpt-6-sol" not in caplog.text

    _llms().apply_config(LLMConfig(**LENIENT, policy_path=policy))
    assert "Openai/gpt-6-sol" in caplog.text


def test_an_override_for_a_known_but_inactive_host_is_accepted(tmp_path: Path) -> None:
    """Fails if a host without a key, or a configured server that is down, counts as unknown."""
    policy = _policy_file(tmp_path, '"mistral/mistral-large-4" = false\n"local:llamacpp/x" = false')
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, policy_path=policy, local_endpoints=[LLAMACPP]))
    assert models.provider == "OpenAI"


def test_an_unchanged_policy_file_is_loaded_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if each `apply_config` reads the file again, or a new path is ignored."""
    loads: list[Path] = []

    def load(path: Path, **kwargs: Any) -> Any:
        loads.append(path)
        return load_policy(path, **kwargs)

    monkeypatch.setattr(llm, "load_policy", load)
    models = _llms()
    models.apply_config(LLMConfig(**STRICT))
    models.refresh_selection()
    policy = _policy_file(tmp_path, '"openai/gpt-5-mini" = false')
    models.apply_config(LLMConfig(**STRICT, policy_path=policy))
    models.refresh_selection()

    assert loads == [DEFAULT_POLICY_PATH, policy]
    assert "openai/gpt-5-mini" not in models.model_info


def test_a_changed_policy_variable_takes_effect_on_the_next_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the first policy stays in force after $EMMYKIT_LLM_POLICY names another."""
    models = _llms()
    models.apply_config(LLMConfig(**STRICT))
    assert models.model == "openai/gpt-5-mini"

    monkeypatch.setenv("EMMYKIT_LLM_POLICY", str(_policy_file(tmp_path, '"openai/gpt-5-mini" = false')))
    models.apply_config(LLMConfig(**STRICT))
    assert "openai/gpt-5-mini" not in _considered(models)
    assert models.model == "openai/gpt-6-luna"


def test_a_corrected_policy_file_works_on_the_same_instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a conflict is remembered after the file that caused it is fixed."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    config = LLMConfig(**STRICT, policy_path=_policy_file(tmp_path, '"mistral/zai-glm-5-4" = true'))
    models = _llms()
    with pytest.raises(PolicyConflictError):
        models.apply_config(config)

    _policy_file(tmp_path, "")
    models.apply_config(config)
    assert models.model == "mistral/mistral-small-2603"


@pytest.mark.parametrize("same", ["size", "mtime"])
def test_an_edited_policy_file_is_read_again(tmp_path: Path, same: str) -> None:
    """Fails if an edit that keeps the file's size, or its modification time, goes unnoticed."""
    policy = _policy_file(tmp_path, '"openai/gpt-5-mini" = true ')
    before = policy.stat()
    config = LLMConfig(**STRICT, policy_path=policy)
    models = _llms()
    models.apply_config(config)
    assert models.model == "openai/gpt-5-mini"

    _policy_file(tmp_path, '"openai/gpt-5-mini" = false' + (" " if same == "mtime" else ""))
    mtime = before.st_mtime_ns if same == "mtime" else before.st_mtime_ns + 1
    os.utime(policy, ns=(mtime, mtime))
    assert (policy.stat().st_size == before.st_size) is (same == "size")
    models.apply_config(config)
    assert "openai/gpt-5-mini" not in _considered(models)


@pytest.mark.parametrize("fault", ["conflict", "malformed", "missing", "blank-variable"])
def test_a_failed_load_leaves_no_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    """Fails if a later check could judge a model by the previous config's policy."""
    models = _llms()
    models.apply_config(LLMConfig(**STRICT))
    assert models._policy is not None

    policy: Path | None = _policy_file(tmp_path, '"Openai/x" = true' if fault == "conflict" else "not toml")
    if fault == "missing":
        policy = tmp_path / "absent.toml"
    if fault == "blank-variable":
        policy = None
        monkeypatch.setenv("EMMYKIT_LLM_POLICY", "")
    with pytest.raises(PolicyError):
        models.apply_config(LLMConfig(**STRICT, policy_path=policy))

    assert models._policy is None
    assert models._policy_cache is None


def test_an_override_for_a_local_endpoint_of_another_program_is_accepted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a shared policy stops a program that doesn't configure that endpoint."""
    policy = _policy_file(tmp_path, '"local:llamacpp/x" = false')
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, policy_path=policy))
    assert models.model == "openai/gpt-5-mini"
    models.apply_config(LLMConfig(**LENIENT, policy_path=policy))
    assert "local:llamacpp/x" not in caplog.text


# --- local endpoints -----------------------------------------------------------

def test_a_local_model_is_cleared_only_when_declared(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if an undeclared served model is admitted, or the declared one is lost."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local", "other"))
    models.apply_config(LLMConfig(**STRICT, hosts=[], local_endpoints=[LLAMACPP]))

    assert set(models.model_info) == {"local:llamacpp/llama-local"}
    entry = models.model_info["local:llamacpp/llama-local"]
    assert (entry["local"], entry["runtime"], entry["provider"]) == (True, "openai-compatible", "llamacpp")
    assert dict(entry["rate_limit"]) == {"scope": "model", "rpm": 0, "tpm_in": 0, "tpm_out": 0}
    chosen = models.selected
    assert chosen is not None
    assert (chosen.host, chosen.lab, chosen.context_window) == ("local:llamacpp", "meta", 0)
    assert (chosen.input_cost_per_token, chosen.output_cost_per_token) == (0.0, 0.0)
    assert chosen.meta["source"] == "local:llamacpp" and chosen.meta["lab_source"] == "declared"
    assert "price_unknown" not in chosen.meta


def test_a_declared_lab_on_a_denied_name_stops_strict_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the policy is applied before the local rows are added."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("qwen-local"))
    endpoint = LocalEndpoint(name="llamacpp", base_url="http://localhost:8080", models={"qwen-local": "meta"})
    with pytest.raises(PolicyConflictError, match="local:llamacpp/qwen-local"):
        models.apply_config(LLMConfig(**STRICT, local_endpoints=[endpoint]))


def test_a_local_server_is_asked_again_only_after_the_probe_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if every `apply_config` asks the server, or its first answer is kept for good."""
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    asked: list[str] = []
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("a", "b", asked=asked))
    config = LLMConfig(**LENIENT, local_endpoints=[LLAMACPP], availability_probe_ttl_sec=30.0)
    models.apply_config(config)
    now[0] += 29
    models.refresh_selection()
    assert asked == ["http://localhost:8080/v1/models"]

    now[0] += 2
    models.refresh_selection()
    assert len(asked) == 2


def test_a_changed_declaration_is_not_hidden_by_the_cached_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if withdrawing a model's lab leaves it cleared until the window ends."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, local_endpoints=[LLAMACPP]))
    assert "local:llamacpp/llama-local" in models.model_info

    models.apply_config(LLMConfig(**STRICT, local_endpoints=[replace(LLAMACPP, models={})]))
    assert "local:llamacpp/llama-local" not in models.model_info


@pytest.mark.parametrize(("setting", "variable", "asked_url"), [
    (None, "http://env:8000", "http://env:8000/v1/models"),
    ("http://set:8000/v1", "http://env:8000", "http://set:8000/v1/models"),
    (None, None, None),
])
def test_vllm_base_url_is_shorthand_for_one_endpoint(
    monkeypatch: pytest.MonkeyPatch, setting: str | None, variable: str | None, asked_url: str | None
) -> None:
    """Fails if the variable isn't read when applied, beats the setting, or a server is assumed."""
    config = LLMConfig(**LENIENT, vllm_base_url=setting)
    if variable is not None:
        monkeypatch.setenv("VLLM_BASE_URL", variable)
    asked: list[str] = []
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("m", "n", asked=asked))
    models.apply_config(config)

    assert asked == ([] if asked_url is None else [asked_url])
    assert ("local:vllm/m" in models.model_info) is (asked_url is not None)


def test_two_endpoints_with_one_name_are_refused() -> None:
    """Fails if two servers share a host id, so a request could go to the wrong one."""
    other = replace(LLAMACPP, base_url="http://localhost:9090")
    with pytest.raises(ValueError, match="llamacpp"):
        _llms().apply_config(LLMConfig(**LENIENT, local_endpoints=[LLAMACPP, other]))


@pytest.mark.parametrize("shorthand", ["variable", "setting"])
def test_an_explicit_vllm_endpoint_wins_over_the_shorthand(
    monkeypatch: pytest.MonkeyPatch, shorthand: str
) -> None:
    """Fails if the two clash, or the shorthand's address or missing labs are used."""
    if shorthand == "variable":
        monkeypatch.setenv("VLLM_BASE_URL", "http://short:8000")
    asked: list[str] = []
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("m", "n", asked=asked))
    models.apply_config(LLMConfig(
        **STRICT, vllm_base_url="http://short:8000" if shorthand == "setting" else None,
        local_endpoints=[LocalEndpoint(name="vllm", base_url="http://explicit:8000", models={"m": "meta"})]))

    assert asked == ["http://explicit:8000/v1/models"]
    assert "local:vllm/m" in models.model_info


def test_disallowing_local_models_contacts_no_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a server is asked anyway; its denied name would then stop strict mode."""
    monkeypatch.setenv("VLLM_BASE_URL", "http://env:8000")
    asked: list[str] = []
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("qwen-local", asked=asked))
    endpoint = replace(LLAMACPP, models={"qwen-local": "meta"})
    models.apply_config(LLMConfig(**STRICT, allow_local_models=False, local_endpoints=[endpoint]))

    assert asked == []
    assert {entry["host"] for entry in models.model_info.values()} == {"openai"}


def test_local_json_goes_through_the_proxy_free_fetcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if `_http_get_json` fetches by itself, or drops the headers."""
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(llm, "http_get_json", lambda *args: calls.append(args) or {"ok": True})
    assert _llms()._http_get_json("http://x", headers={"A": "b"}) == {"ok": True}
    assert calls == [("http://x", 2.0, {"A": "b"})]


def test_the_free_availability_check_never_loads_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a present key isn't enough without the paid probe."""
    monkeypatch.setitem(sys.modules, "litellm", None)
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG | {"availability_probe": True}))
    assert models.model == "openai/gpt-5-mini"


# --- reply text extraction ----------------------------------------------------

def _chat(content: object) -> dict[str, object]:
    """A dict-shaped chat completion whose first choice holds `content`."""
    return {"choices": [{"message": {"content": content}}]}


@pytest.mark.parametrize(
    ("resp", "text"),
    [
        (_chat("hello"), "hello"),
        (_chat([{"type": "text", "text": "hel"}, {"type": "output_text", "content": "lo"}]), "hello"),
        (_chat(None), ""),
        (types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=None))]), ""),
        ({"choices": [{"text": "completion"}]}, "completion"),
    ],
    ids=["string", "segments", "none-dict", "none-object", "completion-style"],
)
def test_reply_text_is_always_a_string(resp: object, text: str) -> None:
    """Segment lists are joined and a missing text is "", so send_prompt returns str.

    Fails if the content is returned as found, a list or None.
    """
    assert LLMs._extract_text_from_openai_like(resp) == text
