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
from emmykit.llm import (
    LLMConfig,
    LLMs,
    LocalEndpoint,
    NotClearedError,
    PolicyConflictError,
)
from emmykit.llm.catalogue import (
    AmbiguousModelError,
    Catalogue,
    CatalogueEntry,
    HostInfo,
)
from emmykit.llm.policy import DEFAULT_POLICY_PATH, PolicyError, Verdict, load_policy
from emmykit.llm import scores as scores_module
from emmykit.llm.scores_data import MetricId, ScoresData
from tests._llm_samples import FETCHED, sample_catalogue, sample_rule, sample_scores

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
                "EMMYKIT_LLM_REFRESH", "EMMYKIT_LLM_POLICY", "LLM_MODEL_SCORES_JSON", "USE_LITELLM_PROXY"):
        monkeypatch.delenv(var, raising=False)
    for var in list(os.environ):
        if var.endswith(("BASE_URL", "API_BASE")):
            monkeypatch.delenv(var)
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
    """The paid probe reports a host as unavailable without litellm; it must not call sys.exit."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))
    models._config = LLMConfig(**CONFIG | {"availability_probe": True, "availability_probe_allow_costly": True})
    monkeypatch.setattr(models, "_litellm_ready", False)
    monkeypatch.setitem(sys.modules, "litellm", None)

    assert models._probe_provider_available("openai") is False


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

    assert models._probe_provider_available("openai") is False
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


@pytest.mark.parametrize(("context", "minimum", "reason"), [
    (512, 0, "context_too_small(512<2500)"),
    (2499, 0, "context_too_small(2499<2500)"),
    (2500, 0, None),
    (None, 0, None),                                  # unknown is not too small for the assumed request
    (512, 1000, "context_too_small(512<2500)"),       # one reason, not two
    (2600, 3000, "context_too_small(2600<3000)"),
])
def test_a_candidate_must_be_able_to_hold_the_assumed_request(
    context: int | None, minimum: int, reason: str | None
) -> None:
    """Fails if a tiny classifier wins by its price, or an unknown context rules a model out."""
    cat = sample_catalogue()
    row = replace(cat.entries["openai/gpt-5-mini"], model_id="tiny", context=context, price_input=1e-9, price_output=1e-9)
    models = LLMs(catalogue=cat.extended([], [row]))
    config = LLMConfig(**CONFIG, assumed_prompt_tokens=1500, assumed_output_tokens=1000, min_context_tokens=minimum)
    models.apply_config(config)
    _, reasons = models.alternative_model(strategy="cheapest", return_reasons=True)
    assert reasons["openai/tiny"] == ([] if reason is None else [reason])
    assert models.model == ("openai/tiny" if reason is None else "openai/gpt-5-mini")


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


def test_a_host_outside_the_main_six_is_used_only_when_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if AWS_REGION, which is no key, makes a cloud's models candidates, or naming the host doesn't."""
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    host = HostInfo(id="amazon-bedrock", name="Amazon Bedrock", env=("AWS_ACCESS_KEY_ID", "AWS_REGION"))
    row = CatalogueEntry(host="amazon-bedrock", model_id="nova", display_name="Nova",
                         context=100_000, price_input=1e-9, price_output=1e-9)
    models = LLMs(catalogue=sample_catalogue().extended([host], [row]))
    config = LLMConfig(**LENIENT)
    models.apply_config(config)
    assert models.model == "openai/gpt-5-mini"
    assert "amazon-bedrock/nova" not in models.model_info

    models.apply_config(replace(config, hosts=["amazon-bedrock"]))
    assert models.model == "amazon-bedrock/nova"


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
                     "code_skill": None, "general_skill": None, "code_skill_source": "none", "code_skill_metric": None,
                     "general_skill_source": "none", "TTFT": None, "speed": None,
                     "local": False, "runtime": None, "cleared": True}


def test_describe_selection_reports_where_the_catalogue_came_from() -> None:
    """Fails if the layer or the fetch time is missing or not plain data."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))
    assert models.describe_selection()["catalogue"] == {"layer": "memory", "fetched_at": "2026-12-24T12:00:00+00:00"}


def _recorded_loads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, dict[str, Any]]]:
    """
    Replace `load_catalogue` with one that returns the sample; return the calls it gets.

    `load_scores` returns the sample too: the real one would try to download.
    """
    calls: list[tuple[Path, dict[str, Any]]] = []

    def load(cache_dir: Path, **kwargs: Any) -> Catalogue:
        calls.append((cache_dir, kwargs))
        return replace(sample_catalogue(), layer="cache")

    monkeypatch.setattr(llm, "load_catalogue", load)
    monkeypatch.setattr(llm, "load_scores", lambda *args, **kwargs: sample_scores())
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


@pytest.mark.parametrize(("setting", "online", "refresh", "checks"), [
    ({}, True, "auto", 1),
    ({}, False, "never", 1),
    ({"only_local_models": True}, True, "never", 0),
])
def test_the_catalogue_is_not_refreshed_when_offline_or_only_local(
    monkeypatch: pytest.MonkeyPatch, setting: dict[str, Any], online: bool, refresh: str, checks: int
) -> None:
    """Fails if a download is tried with no internet or no use for it, or the connection is checked twice."""
    calls = _recorded_loads(monkeypatch)
    checked: list[object] = []
    monkeypatch.setattr(llm, "is_internet_available", lambda *args, **kwargs: checked.append(args) or online)
    models = LLMs()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**LENIENT, local_endpoints=[LLAMACPP], catalogue_refresh="auto", **setting))
    assert [kwargs["refresh"] for _, kwargs in calls] == [refresh]
    assert len(checked) == checks


@pytest.mark.parametrize("held_back_by", ["only_local_models", "no internet"])
def test_a_catalogue_first_loaded_offline_is_loaded_again_online(
    monkeypatch: pytest.MonkeyPatch, held_back_by: str
) -> None:
    """Fails if a long process keeps the catalogue it began with offline, or loads one at every config."""
    calls = _recorded_loads(monkeypatch)
    online = held_back_by != "no internet"
    monkeypatch.setattr(llm, "is_internet_available", lambda *args, **kwargs: online)
    models = LLMs()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    remote = LLMConfig(**LENIENT, local_endpoints=[LLAMACPP])
    first = replace(remote, only_local_models=online)
    models.apply_config(first)
    models.apply_config(first)
    assert [kwargs["refresh"] for _, kwargs in calls] == ["never"]

    online = True
    models.apply_config(remote)
    assert [kwargs["refresh"] for _, kwargs in calls] == ["never", "auto"]
    models.apply_config(remote)
    assert len(calls) == 2


@pytest.mark.parametrize("asked_by", ["config", "environment"])
def test_a_catalogue_that_may_not_be_refreshed_is_loaded_once(
    monkeypatch: pytest.MonkeyPatch, asked_by: str
) -> None:
    """Fails if going online loads the catalogue again although the user turned refreshing off."""
    calls = _recorded_loads(monkeypatch)
    if asked_by == "environment":
        monkeypatch.setenv("EMMYKIT_LLM_REFRESH", "never")
    models = LLMs()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    config = LLMConfig(**LENIENT, local_endpoints=[LLAMACPP],
                       catalogue_refresh="never" if asked_by == "config" else None)
    models.apply_config(replace(config, only_local_models=True))
    models.apply_config(config)
    assert [kwargs["refresh"] for _, kwargs in calls] == ["never"]


def test_an_injected_catalogue_is_kept_when_coming_online(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the caller's own catalogue is replaced by the cached one."""
    calls = _recorded_loads(monkeypatch)
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    config = LLMConfig(**LENIENT, local_endpoints=[LLAMACPP])
    models.apply_config(replace(config, only_local_models=True))
    models.apply_config(config)
    assert calls == []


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


REFRESH_COMMAND = "python -m emmykit.llm refresh"


@pytest.mark.parametrize(("layer", "advised"), [("snapshot", True), ("cache", False), ("stale-cache", False)])
def test_the_unknown_host_error_says_when_a_refresh_would_help(tmp_path: Path, layer: str, advised: bool) -> None:
    """Fails if a user with only the snapshot is told of a misspelling, or others to refresh in vain."""
    policy = _policy_file(tmp_path, '"togetherai/x" = true')
    models = LLMs(catalogue=replace(sample_catalogue(), layer=layer))
    with pytest.raises(PolicyConflictError, match="unknown hosts: togetherai/x") as excinfo:
        models.apply_config(LLMConfig(**STRICT, policy_path=policy))
    assert f"catalogue layer: {layer}" in str(excinfo.value)
    assert (REFRESH_COMMAND in str(excinfo.value)) is advised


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


def test_a_policy_file_moved_into_place_is_read_again(tmp_path: Path) -> None:
    """Fails if a replacement with the old file's size and modification time goes unnoticed."""
    policy = _policy_file(tmp_path, '"openai/gpt-5-mini" = true ')
    before = policy.stat()
    config = LLMConfig(**STRICT, policy_path=policy)
    models = _llms()
    models.apply_config(config)
    assert models.model == "openai/gpt-5-mini"

    (tmp_path / "new").mkdir()
    replacement = _policy_file(tmp_path / "new", '"openai/gpt-5-mini" = false')
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(policy)
    after = policy.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)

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


# --- the paid availability probe ------------------------------------------------

PAID = {"availability_probe": True, "availability_probe_allow_costly": True}


def _fake_litellm(monkeypatch: pytest.MonkeyPatch, *, down: bool = False) -> list[str]:
    """Install a stand-in litellm; return the list of models it is asked to complete."""
    asked: list[str] = []

    def completion(**kwargs: Any) -> dict[str, object]:
        asked.append(kwargs["model"])
        if down:
            raise _Down("no such key")
        return _chat("pong")

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))
    return asked


def test_the_paid_probe_is_billed_once_per_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if each of the host's candidates is probed, or a dearer or unpriced one is used."""
    asked = _fake_litellm(monkeypatch)
    models = _llms()
    models.apply_config(LLMConfig(**PAID))
    assert len(models.list_candidates()) == 3
    assert asked == ["openai/gpt-5-mini"]


def test_the_paid_probe_costs_models_for_the_assumed_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the cheapest model is judged by its input price alone."""
    asked = _fake_litellm(monkeypatch)
    cat = sample_catalogue()
    row = replace(cat.entries["openai/gpt-5-mini"], model_id="wordy", price_input=1e-9, price_output=1e-3)
    LLMs(catalogue=cat.extended([], [row])).apply_config(LLMConfig(**PAID))
    assert asked == ["openai/gpt-5-mini"]


def test_a_failed_paid_probe_rules_out_the_whole_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the result is applied only to the probed model, or other hosts are ruled out too."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    asked = _fake_litellm(monkeypatch, down=True)
    models = _llms()
    with pytest.raises(RuntimeError, match="No candidates"):
        models.apply_config(LLMConfig(**PAID))
    assert sorted(asked) == ["mistral/mistral-small-2603", "openai/gpt-5-mini"]


def test_the_paid_probe_is_repeated_only_after_its_window(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    """Fails if every selection is billed, or the first answer is kept for good."""
    asked = _fake_litellm(monkeypatch)
    models = _llms()
    models.apply_config(LLMConfig(**PAID, availability_probe_ttl_sec=30.0))
    time.sleep(29)
    models.refresh_selection()
    assert len(asked) == 1
    time.sleep(2)
    models.refresh_selection()
    assert len(asked) == 2


def test_a_host_with_no_known_price_is_available_without_a_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a model of unknown price is billed, or its host is ruled out."""
    asked = _fake_litellm(monkeypatch, down=True)
    cat = sample_catalogue()
    only = Catalogue(hosts=cat.hosts, entries={"openai/gpt-free": cat.entries["openai/gpt-free"]}, family_labs={})
    models = LLMs(catalogue=only)
    with pytest.raises(RuntimeError, match=r"'openai/gpt-free': \['unknown_price'\]"):
        models.apply_config(LLMConfig(**PAID))
    assert asked == []


def test_a_lenient_look_from_strict_mode_probes_no_uncleared_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if `alternative_model` can bill an uncleared model while strict mode is applied."""
    asked = _fake_litellm(monkeypatch)
    models = _llms()
    models.apply_config(LLMConfig(**PAID, only_cleared_models=True))
    asked.clear()
    monkeypatch.setenv("MIRROR_API_KEY", "k")

    found = models.alternative_model(strategy="cheapest", only_cleared_models=False, candidate_models=[],
                                     hosts="mirror")
    assert found.host == "mirror"
    assert asked == []


def test_a_laxer_temporary_policy_gets_no_uncleared_model_probed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the probe is judged by the temporary config's verdicts, not the applied one's."""
    monkeypatch.setenv("MIRROR_API_KEY", "k")
    asked = _fake_litellm(monkeypatch)
    models = _llms()
    models.apply_config(LLMConfig(**PAID, only_cleared_models=True))
    assert asked == ["openai/gpt-5-mini"]
    text = DEFAULT_POLICY_PATH.read_text(encoding="utf-8")
    laxer = tmp_path / "laxer.toml"
    laxer.write_text(re.sub(r"(?m)^cleared_hosts\s*=\s*\[", 'cleared_hosts = ["mirror", ', text), encoding="utf-8")

    found = models.alternative_model(strategy="cheapest", policy_path=laxer, candidate_models=[],
                                     hosts="mirror")
    assert (found.host, found.cleared) == ("mirror", True)
    assert asked == ["openai/gpt-5-mini"]


def test_nothing_is_probed_on_the_strength_of_a_config_that_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if models cleared under an earlier config may still be billed after a strict one fails."""
    asked = _fake_litellm(monkeypatch)
    models = _llms()
    models.apply_config(LLMConfig(**STRICT))
    with pytest.raises(PolicyError):
        models.apply_config(LLMConfig(**PAID, only_cleared_models=True, policy_path=tmp_path / "absent.toml"))
    models.alternative_model(strategy="cheapest", policy_path=None)
    assert asked == []


# --- names and sending ------------------------------------------------------------

@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> tuple[LLMs, list[dict[str, Any]]]:
    """An applied, lenient `LLMs` whose send step is faked, and the arguments it is given."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, only_cleared_models=False, rate_throttle=False))
    return models, _capture(monkeypatch, models)


def _capture(monkeypatch: pytest.MonkeyPatch, models: LLMs, failures: int = 0) -> list[dict[str, Any]]:
    """Replace the send step, which fails the first `failures` times; return the arguments it gets."""
    calls: list[dict[str, Any]] = []

    def send(litellm: object, **kwargs: Any) -> dict[str, object]:
        calls.append(kwargs)
        if len(calls) <= failures:
            raise _Down("down")
        return _chat("ok")

    monkeypatch.setattr(models, "_litellm_ready", True)
    monkeypatch.setattr(models, "_litellm_mod", _routing(lambda model: model.removeprefix("openai/")))
    monkeypatch.setattr(models, "_call_with_backoff", send)
    return calls


def _routing(requested: Callable[[str], str]) -> types.SimpleNamespace:
    """Return a stand-in litellm that would request `requested(model)` from a server."""
    return types.SimpleNamespace(get_llm_provider=lambda model, **kwargs: (requested(model), "openai", None, None))


def _forbid_sending(monkeypatch: pytest.MonkeyPatch, models: LLMs) -> None:
    """Make any use of the send step fail the test (`pytest.fail` is no `Exception`)."""
    monkeypatch.setattr(models, "_litellm_ready", True)
    monkeypatch.setattr(models, "_call_with_backoff", lambda *args, **kwargs: pytest.fail("must not send"))


def test_a_bare_id_and_a_canonical_name_send_the_same_request(sent: tuple[LLMs, list[dict[str, Any]]]) -> None:
    """Fails if a bare id is sent as given, or loses the row's limits."""
    models, calls = sent
    for name in ("gpt-5-mini", "openai/gpt-5-mini"):
        assert models.send_prompt("hi", "sys", model=name, temperature=0.0, max_tokens=10**6) == "ok"
    assert calls[0] == calls[1]
    assert calls[0]["model"] == "openai/gpt-5-mini"
    assert 0 < calls[0]["max_tokens"] < 200_000  # clamped to the row's context window


def _with_temperature(accepts: bool | None) -> LLMs:
    """Return an `LLMs` whose gpt-5-mini row says `accepts` about a temperature."""
    cat = sample_catalogue()
    return LLMs(catalogue=cat.extended([], [replace(cat.entries["openai/gpt-5-mini"], accepts_temperature=accepts)]))


def _temperature_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the logged messages about a temperature."""
    return [r.getMessage() for r in caplog.records if "temperature" in r.getMessage()]


def test_a_temperature_the_model_does_not_accept_is_left_out(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if it is sent, sent as None, or dropped silently or with a warning at every call."""
    models = _with_temperature(False)
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    calls = _capture(monkeypatch, models)
    for _ in range(2):
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0, max_tokens=7)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert calls == [{"model": "openai/gpt-5-mini", "messages": messages, "max_tokens": 7}] * 2
    [warning] = _temperature_warnings(caplog)
    assert "openai/gpt-5-mini" in warning


@pytest.mark.parametrize("accepts", [True, None])
def test_a_temperature_is_sent_unless_known_to_be_refused(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, accepts: bool | None
) -> None:
    """Fails if an unknown is read as a no, or a temperature of 0.0 as none given."""
    models = _with_temperature(accepts)
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    calls = _capture(monkeypatch, models)
    models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert [call["temperature"] for call in calls] == [0.0]
    assert _temperature_warnings(caplog) == []


def _like_current_litellm(calls: list[dict[str, Any]]) -> Callable[..., Any]:
    """Return a completion that refuses gpt-5-mini a temperature unless told to drop it, as LiteLLM 1.114 does."""
    def completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if kwargs["model"] == "openai/gpt-5-mini" and "temperature" in kwargs and not kwargs.get("drop_params"):
            raise ValueError("UnsupportedParamsError: Only temperature=1 is supported")
        return {"choices": [{"message": {"content": kwargs["model"]}}]}
    return completion


def test_a_model_litellm_refuses_a_temperature_still_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if LiteLLM's own refusal hands the prompt to another model.

    models.dev says ten current OpenAI models accept a temperature; LiteLLM 1.114 refuses to send them one.
    """
    calls: list[dict[str, Any]] = []
    models = _with_temperature(True)
    models.apply_config(LLMConfig(**CONFIG))
    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=_like_current_litellm(calls)))
    assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "openai/gpt-5-mini"
    assert len(calls) == 1


def test_failover_reaches_a_model_litellm_refuses_a_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if only the first request lets LiteLLM drop the temperature."""
    calls: list[dict[str, Any]] = []
    models = _with_temperature(True)
    models.apply_config(LLMConfig(**CONFIG))
    answer = _like_current_litellm(calls)

    def completion(**kwargs: Any) -> Any:
        if kwargs["model"] == "openai/gpt-6-luna":
            raise ValueError("down")
        return answer(**kwargs)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))
    assert models.send_prompt("hi", "sys", model="gpt-6-luna", temperature=0.0) == "openai/gpt-5-mini"
    assert len(calls) == 1


def test_failover_decides_about_the_temperature_for_each_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the second attempt follows the first model's row, or sends one regardless."""
    models = _with_temperature(False)
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    calls = _capture(monkeypatch, models, failures=1)
    models.send_prompt("hi", "sys", model="gpt-6-luna", temperature=0.5)
    assert [(call["model"], call.get("temperature")) for call in calls] == [
        ("openai/gpt-6-luna", 0.5), ("openai/gpt-5-mini", None)]
    assert "temperature" not in calls[1]


@pytest.mark.parametrize(("accepts", "expected"), [(False, {}), (True, {"temperature": 0})])
def test_the_paid_probe_leaves_out_a_refused_temperature(
    monkeypatch: pytest.MonkeyPatch, accepts: bool, expected: dict[str, int]
) -> None:
    """Fails if a host is ruled out because its probe was sent a parameter the model rejects."""
    sent: list[dict[str, Any]] = []
    fake = types.SimpleNamespace(completion=lambda **kwargs: sent.append(kwargs))
    monkeypatch.setitem(sys.modules, "litellm", fake)
    _with_temperature(accepts).apply_config(LLMConfig(**PAID))
    assert [{key: value for key, value in call.items() if key == "temperature"} for call in sent] == [expected]


def test_a_bare_id_on_two_active_hosts_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if one of the two hosts is picked silently, when sending or in the config."""
    for var in ("ANTHROPIC_API_KEY", "MIRROR_API_KEY"):
        monkeypatch.setenv(var, "k")
    both = "anthropic/claude-sonnet-5-6, mirror/claude-sonnet-5-6"
    models = _llms()
    hosts = ["anthropic", "mirror"]
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False, hosts=hosts))
    _forbid_sending(monkeypatch, models)
    with pytest.raises(ValueError, match=both):
        models.send_prompt("hi", "sys", model="claude-sonnet-5-6", temperature=0.0)

    settings: list[dict[str, Any]] = [{"candidate_models": ["claude-sonnet-5-6"]},
                                      {"model_filter": "claude-sonnet-5-6"},
                                      {"model_scores": {"claude-sonnet-5-6": 0.5}}]
    for setting in settings:
        with pytest.raises(ValueError, match=both):
            _llms().apply_config(LLMConfig(**LENIENT, hosts=hosts, **setting))


def test_filters_and_score_overrides_accept_bare_ids() -> None:
    """Fails if a bare id in either setting matches nothing."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, model_filter=["gpt-6-sol", "openai/gpt-6-luna"],
                                  model_scores={"gpt-6-sol": {"code": 0.9}, "openai/gpt-6-luna": 0.4}))
    assert {mi.name: mi.code_skill for mi in models.list_candidates()} == {
        "openai/gpt-6-sol": 0.9, "openai/gpt-6-luna": 0.4}


def test_candidate_models_accept_either_form_once() -> None:
    """Fails if a bare candidate is unknown, or a model named both ways is listed twice."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, candidate_models=["gpt-6-sol", "openai/gpt-6-sol", "gpt-6-luna"]))
    assert [mi.name for mi in models.list_candidates()] == ["openai/gpt-6-sol", "openai/gpt-6-luna"]


def test_scores_from_the_environment_replace_the_config_for_the_same_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the two spellings of one model are kept as two scores."""
    path = tmp_path / "scores.json"
    path.write_text('{"gpt-6-sol": 0.3}')
    monkeypatch.setenv("LLM_MODEL_SCORES_JSON", str(path))
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, model_filter="gpt-6-sol", model_scores={"openai/gpt-6-sol": 0.9}))
    assert [mi.code_skill for mi in models.list_candidates()] == [0.3]


@pytest.mark.parametrize("setting", [{"model_filter": "gpt-4o"}, {"candidate_models": ["gpt-4o"]}])
def test_a_deprecated_model_can_be_named_by_its_bare_id(setting: dict[str, Any]) -> None:
    """Fails if only the canonical name admits a deprecated model."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, **setting))
    assert models.model == "openai/gpt-4o"


def test_a_canonical_name_does_not_admit_another_hosts_deprecated_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a name that is one row's canonical name is also read as another row's bare id."""
    monkeypatch.setenv("MIRROR_API_KEY", "k")
    cat = sample_catalogue()
    row = replace(cat.entries["openai/gpt-4o"], host="mirror", model_id="openai/gpt-4o")
    models = LLMs(catalogue=cat.extended([], [row]))
    models.apply_config(LLMConfig(**LENIENT, hosts=["openai", "mirror"], model_filter="openai/gpt-4o"))
    assert models.model == "openai/gpt-4o"
    assert "mirror/openai/gpt-4o" not in models.model_info


@pytest.mark.parametrize(("key", "sent_key"), [(None, "not-needed"), ("s3cret", "s3cret")])
def test_a_local_model_goes_through_the_openai_compatible_route(
    monkeypatch: pytest.MonkeyPatch, key: str | None, sent_key: str
) -> None:
    """Fails if the request would go to OpenAI, or lack the server's address or key."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, local_endpoints=[replace(LLAMACPP, api_key=key)]))
    calls = _capture(monkeypatch, models)
    models.send_prompt("hi", "sys", model="local:llamacpp/llama-local", temperature=0.5, max_tokens=7)
    assert calls == [{
        "model": "openai/llama-local", "custom_llm_provider": "openai",
        "api_base": "http://localhost:8080/v1", "api_key": sent_key,
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        "temperature": 0.5, "drop_params": True, "max_tokens": 7}]


@pytest.mark.parametrize("served", ["openai/gpt-oss-20b", "m", "meta-llama/Llama-3.1-8B"])
def test_litellm_asks_a_local_server_for_exactly_the_served_id(monkeypatch: pytest.MonkeyPatch, served: str) -> None:
    """Fails if the real LiteLLM would strip or change part of the id a local server lists."""
    litellm = pytest.importorskip("litellm")
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving(served))
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False, local_endpoints=[LLAMACPP]))
    calls = _capture(monkeypatch, models)
    monkeypatch.setattr(models, "_litellm_mod", litellm)
    # For a Llama 3 name, LiteLLM's counter would try to download a tokenizer.
    monkeypatch.setattr(models, "_count_chat_tokens", lambda messages, model: 5)
    models.send_prompt("hi", "sys", model=f"local:llamacpp/{served}", temperature=0.0)

    [call] = calls
    route = {key: call[key] for key in ("model", "custom_llm_provider", "api_base")}
    assert litellm.get_llm_provider(**route)[:2] == (served, "openai")


def _local_only(monkeypatch: pytest.MonkeyPatch, *served: str, strict: bool = True, **labs: str) -> LLMs:
    """Return an `LLMs` whose only host is a vLLM server listing `served`, with some labs declared."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving(*served))
    endpoint = LocalEndpoint(name="vllm", base_url="http://localhost:8000", models=labs or dict.fromkeys(served, "meta"))
    models.apply_config(LLMConfig(**(STRICT if strict else LENIENT), rate_throttle=False, hosts=[],
                                  local_endpoints=[endpoint]))
    return models


def test_a_cleared_local_model_is_not_swapped_for_its_uncleared_namesake(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a request checked as `openai/m` reaches the server as its undeclared model `m`."""
    litellm = pytest.importorskip("litellm")
    models = _local_only(monkeypatch, "openai/m", "m", **{"openai/m": "openai"})
    assert set(models.model_info) == {"local:vllm/openai/m"}
    calls = _capture(monkeypatch, models)
    monkeypatch.setattr(models, "_litellm_mod", litellm)
    models.send_prompt("hi", "sys", model="local:vllm/openai/m", temperature=0.0)
    assert [call["model"] for call in calls] == ["openai/openai/m"]


@pytest.mark.parametrize("strict", [True, False])
def test_a_responses_prefix_is_refused_because_litellm_drops_it(
    monkeypatch: pytest.MonkeyPatch, strict: bool
) -> None:
    """Fails if `responses/x` is sent: `completion` would ask the server's Responses API for `x`.

    `get_llm_provider` does not show this: it returns `responses/x` unchanged.
    """
    litellm = pytest.importorskip("litellm")
    models = _local_only(monkeypatch, "responses/x", "x", strict=strict, **{"responses/x": "meta"})
    _forbid_sending(monkeypatch, models)
    monkeypatch.setattr(models, "_litellm_mod", litellm)
    monkeypatch.setattr(models, "alternative_model", lambda **kwargs: pytest.fail("no other model here is wanted"))
    monkeypatch.setattr(models, "apply_config", lambda config: _raise(_Down("stop after the first attempt")))
    with pytest.raises(RuntimeError, match="'local:vllm/responses/x'.*'x'.*cannot be addressed safely"):
        models.send_prompt("hi", "sys", model="local:vllm/responses/x", temperature=0.0)


def _raise(error: Exception) -> None:
    """Raise `error`, for use in a lambda."""
    raise error


@pytest.mark.parametrize("strict", [True, False])
def test_a_local_model_litellm_would_rename_is_never_sent(monkeypatch: pytest.MonkeyPatch, strict: bool) -> None:
    """Fails if a LiteLLM version that asks for another id gets the request, in either mode."""
    models = _local_only(monkeypatch, "llama-local", strict=strict)
    _forbid_sending(monkeypatch, models)
    monkeypatch.setattr(models, "_litellm_mod", _routing(lambda model: "other-id"))
    with pytest.raises(RuntimeError, match="'local:vllm/llama-local'.*'other-id'.*cannot be addressed safely"):
        models.send_prompt("hi", "sys", model="llama-local", temperature=0.0)


def test_a_local_model_that_cannot_be_addressed_fails_over(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the refusal ends the call, or a failover to such a model skips the guard."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("a", "b"))
    endpoint = replace(LLAMACPP, models={"a": "meta", "b": "meta"})
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, local_endpoints=[endpoint]))
    calls = _capture(monkeypatch, models)
    monkeypatch.setattr(models, "_litellm_mod", _routing(lambda model: "other-id"))
    assert models.send_prompt("hi", "sys", model="a", temperature=0.0) == "ok"
    assert [call["model"] for call in calls] == ["openai/gpt-5-mini"]  # "b", also free, was refused on the way


@pytest.mark.parametrize("missing", [True, False])
def test_an_unverifiable_local_route_is_refused_only_in_strict_mode(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, missing: bool
) -> None:
    """Fails if strict mode sends unchecked, or lenient mode stops working or stays silent."""
    fake = types.SimpleNamespace()
    if not missing:
        fake.get_llm_provider = lambda **kwargs: _raise(KeyError("changed"))

    models = _local_only(monkeypatch, "llama-local")
    _forbid_sending(monkeypatch, models)
    monkeypatch.setattr(models, "_litellm_mod", fake)
    with pytest.raises(RuntimeError, match="'local:vllm/llama-local'.*cannot be addressed safely"):
        models.send_prompt("hi", "sys", model="llama-local", temperature=0.0)

    models = _local_only(monkeypatch, "llama-local", strict=False)
    calls = _capture(monkeypatch, models)
    monkeypatch.setattr(models, "_litellm_mod", fake)
    caplog.clear()
    assert models.send_prompt("hi", "sys", model="llama-local", temperature=0.0) == "ok"
    assert [call["model"] for call in calls] == ["openai/llama-local"]
    assert "local:vllm/llama-local" in caplog.text


def test_a_mapped_host_uses_its_litellm_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the host id is used where LiteLLM has another name for the host."""
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    host = HostInfo(id="google", name="Google", env=("GEMINI_API_KEY",))
    row = CatalogueEntry(host="google", model_id="gemini-x", display_name="Gemini X",
                         context=100_000, price_input=1e-6, price_output=1e-6)
    models = LLMs(catalogue=sample_catalogue().extended([host], [row]))
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False, hosts="google"))
    calls = _capture(monkeypatch, models)
    models.send_prompt("hi", "sys", model="google/gemini-x", temperature=0.0)
    assert [call["model"] for call in calls] == ["gemini/gemini-x"]


def test_an_off_catalogue_model_is_sent_as_given_with_a_warning(
    sent: tuple[LLMs, list[dict[str, Any]]], caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the name is changed or refused, or goes out silently."""
    models, calls = sent
    models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)
    assert "not in the catalogue" not in caplog.text
    models.send_prompt("hi", "sys", model="bedrock/some-model", temperature=0.0)
    assert calls[1]["model"] == "bedrock/some-model"
    assert "bedrock/some-model is not in the catalogue" in caplog.text


@pytest.mark.parametrize("name", [
    "bedrock/some-model",             # in no catalogue
    "openai/gpt-nope",                # an allowed host, but no such row
    "mistral/zai-glm-5-4",            # refused by the policy
    "zai-glm-5-4",                    # the same, by its bare id
    "mirror/claude-sonnet-5-6",       # a cleared lab on a host that is not
    "anthropic/claude-sonnet-5-6",    # would be cleared, but its host has no key
    "openai/gpt-4o",                  # deprecated and not named in the config
    "openai/text-embedding-3-small",  # not a chat model
    "OpenAI/gpt-5-mini",              # not the canonical spelling
    " openai/gpt-5-mini",
    "",
])
def test_strict_mode_sends_only_loaded_models(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Fails if a name that is not a loaded, cleared row gets out, or is replaced by one that is."""
    for var in ("MISTRAL_API_KEY", "MIRROR_API_KEY"):
        monkeypatch.setenv(var, "k")
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, hosts=["openai", "mistral", "anthropic", "mirror"]))
    _forbid_sending(monkeypatch, models)
    with pytest.raises(NotClearedError, match=re.escape(repr(name))):
        models.send_prompt("hi", "sys", model=name, temperature=0.0)


def _refusal(monkeypatch: pytest.MonkeyPatch, name: str, models: LLMs, **config: Any) -> str:
    """Return the message with which strict mode refuses to send to `name`."""
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, **config))
    _forbid_sending(monkeypatch, models)
    with pytest.raises(NotClearedError) as excinfo:
        models.send_prompt("hi", "sys", model=name, temperature=0.0)
    return str(excinfo.value)


@pytest.mark.parametrize("name", ["openai/gpt-4o", "gpt-4o"])
def test_the_refusal_of_a_deprecated_model_says_how_to_use_it(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Fails if the message leaves the user to think that the policy refused the model."""
    message = _refusal(monkeypatch, name, _llms())
    assert repr(name) in message
    for part in ("deprecated", "candidate_models", "model_filter"):
        assert part in message


@pytest.mark.parametrize("name", ["mistral/old", "openai/old-embedding", "anthropic/old", "openai/gpt-nope"])
def test_the_advice_is_given_only_where_it_would_work(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Fails if naming a model is advised although its lab, type or missing key would still rule it out."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    cat = sample_catalogue()
    old = replace(cat.entries["openai/gpt-4o"], model_id="old")
    rows = [replace(old, host="mistral", lab="zhipuai"),
            replace(old, model_id="old-embedding", type="embedding"),
            replace(old, host="anthropic", lab="anthropic")]
    message = _refusal(monkeypatch, name, LLMs(catalogue=cat.extended([], rows)))
    assert repr(name) in message
    assert "candidate_models" not in message


def test_strict_mode_refuses_before_loading_litellm_or_logging_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a refused prompt is counted, throttled or recorded first."""
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, rate_db_path=tmp_path / "rate.db"))
    monkeypatch.setitem(sys.modules, "litellm", None)
    with pytest.raises(NotClearedError):
        models.send_prompt("hi", "sys", model="bedrock/some-model", temperature=0.0)
    assert not (tmp_path / "rate.db").exists()


def test_strict_mode_rechecks_the_policy_before_sending(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if being loaded is enough: here an upstream bug kept a row that is not cleared."""
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    models._verdicts["openai/gpt-5-mini"] = Verdict(False, "test reason")
    _forbid_sending(monkeypatch, models)
    with pytest.raises(NotClearedError, match="openai/gpt-5-mini.*test reason"):
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)


def test_strict_mode_checks_again_after_the_wait_for_the_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the only check is made before the throttle, which can wait a minute."""
    models = _llms()
    models.apply_config(LLMConfig(**STRICT))

    def wait(**kwargs: object) -> None:
        models._verdicts["openai/gpt-5-mini"] = Verdict(False, "changed")

    monkeypatch.setattr(models, "_throttle_if_needed", wait)
    _forbid_sending(monkeypatch, models)
    with pytest.raises(NotClearedError, match="openai/gpt-5-mini"):
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)


def test_strict_mode_refuses_what_a_lenient_look_suggested(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if `alternative_model` under laxer settings opens the way to an uncleared model."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    other = models.alternative_model(strategy="cheapest", only_cleared_models=False, candidate_models=[],
                                     model_filter="zai-glm-5-4")
    assert other.name == "mistral/zai-glm-5-4"
    _forbid_sending(monkeypatch, models)
    with pytest.raises(NotClearedError, match="mistral/zai-glm-5-4"):
        models.send_prompt("hi", "sys", model=other.name, temperature=0.0)


def test_nothing_is_sent_after_a_strict_config_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fails if the earlier lenient config still decides what may be sent."""
    models = _llms()
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False))
    with pytest.raises(PolicyError):
        models.apply_config(LLMConfig(**STRICT, rate_throttle=False, policy_path=tmp_path / "absent.toml"))
    _forbid_sending(monkeypatch, models)
    with pytest.raises(NotClearedError):
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)


@pytest.mark.parametrize("strict", [True, False])
def test_before_any_config_the_default_strictness_applies(monkeypatch: pytest.MonkeyPatch, strict: bool) -> None:
    """Fails if a restricted machine can send by never applying a config."""
    real = LLMConfig
    monkeypatch.setattr(llm, "LLMConfig", lambda: real(only_cleared_models=strict, rate_throttle=False))
    models = _llms()
    calls = _capture(monkeypatch, models)
    if strict:
        with pytest.raises(NotClearedError):
            models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)
        assert calls == []
    else:
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)
        assert [call["model"] for call in calls] == ["openai/gpt-5-mini"]


# A password in the address, which must never reach the log.
ELSEWHERE = "http://user:hunter2@elsewhere:9/v1"


def test_strict_mode_leaves_out_a_host_that_a_variable_redirects(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if cleared rows are loaded although LiteLLM would send them elsewhere, or the URL is logged."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    monkeypatch.setenv("OPENAI_BASE_URL", ELSEWHERE)
    monkeypatch.setenv("OPENAI_API_BASE", ELSEWHERE)
    models = _llms()
    models.apply_config(LLMConfig(**STRICT))
    assert {entry["host"] for entry in models.model_info.values()} == {"mistral"}
    assert {row.host for row in models._entries.values()} == {"mistral"}
    [warning] = [r.getMessage() for r in caplog.records if "OPENAI_BASE_URL" in r.getMessage()]
    assert "openai" in warning and "OPENAI_API_BASE" in warning
    assert "hunter2" not in caplog.text


def test_outside_strict_mode_a_redirected_host_is_used_with_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the host is refused, the caller is not told, or is told at every config."""
    monkeypatch.setenv("OPENAI_BASE_URL", ELSEWHERE)
    models = _llms()
    config = LLMConfig(**LENIENT, rate_throttle=False)
    models.apply_config(config)
    models.apply_config(config)
    calls = _capture(monkeypatch, models)
    models._litellm_mod.api_base = ELSEWHERE
    assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "ok"
    assert len(calls) == 1
    [warning] = [r.getMessage() for r in caplog.records if "OPENAI_BASE_URL" in r.getMessage()]
    assert "openai" in warning
    assert "hunter2" not in caplog.text


def test_a_mapped_host_is_redirected_by_its_litellm_name(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if only GOOGLE_... is looked at, when LiteLLM reads GEMINI_... for the host."""
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_BASE", ELSEWHERE)
    host = HostInfo(id="google", name="Google", env=("GEMINI_API_KEY",))
    row = CatalogueEntry(host="google", model_id="gemini-x", display_name="Gemini X",
                         context=100_000, price_input=1e-6, price_output=1e-6)
    models = LLMs(catalogue=sample_catalogue().extended([host], [row]))
    models.apply_config(LLMConfig(**LENIENT, hosts="google"))
    assert "GEMINI_API_BASE" in caplog.text


@pytest.mark.parametrize("when", ["before", "during the wait"])
def test_strict_mode_refuses_a_host_redirected_after_loading(monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    """Fails if the variables are read only when the models are loaded, or only before the throttle."""
    models = _llms()
    models.apply_config(LLMConfig(**STRICT))

    def redirect(**kwargs: object) -> None:
        monkeypatch.setenv("OPENAI_BASE_URL", ELSEWHERE)

    if when == "before":
        redirect()
        monkeypatch.setattr(models, "_throttle_if_needed", lambda **kwargs: pytest.fail("refused too late"))
    else:
        monkeypatch.setattr(models, "_throttle_if_needed", redirect)
    _forbid_sending(monkeypatch, models)
    with pytest.raises(NotClearedError, match="OPENAI_BASE_URL") as excinfo:
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert "hunter2" not in str(excinfo.value)


def test_failover_in_strict_mode_avoids_a_host_redirected_meanwhile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the second attempt goes to the redirected host."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    calls: list[str] = []

    def send(litellm: object, **kwargs: Any) -> object:
        calls.append(kwargs["model"])
        if len(calls) == 1:
            monkeypatch.setenv("OPENAI_BASE_URL", ELSEWHERE)
            raise _Down("down")
        return _chat("ok")

    monkeypatch.setattr(models, "_litellm_ready", True)
    monkeypatch.setattr(models, "_call_with_backoff", send)
    models.send_prompt("hi", "sys", model="mistral-small-2603", temperature=0.0)
    assert calls == ["mistral/mistral-small-2603", "mistral/mistral-large-4"]  # not the cheaper openai/gpt-5-mini


def test_strict_mode_refuses_remote_models_while_litellm_has_a_global_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if `litellm.api_base` is ignored for a remote model, or blocks a local one."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, local_endpoints=[LLAMACPP]))
    calls = _capture(monkeypatch, models)
    models._litellm_mod.api_base = ELSEWHERE
    with pytest.raises(NotClearedError, match=r"litellm\.api_base") as excinfo:
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)
    assert "hunter2" not in str(excinfo.value)
    assert calls == []
    assert models.send_prompt("hi", "sys", model="llama-local", temperature=0.0) == "ok"
    assert [call["api_base"] for call in calls] == ["http://localhost:8080/v1"]


@pytest.mark.parametrize(("attribute", "value"), [("api_base", ELSEWHERE), ("use_litellm_proxy", True)])
def test_strict_mode_sends_no_probe_while_litellm_has_a_global_address(
    monkeypatch: pytest.MonkeyPatch, attribute: str, value: object
) -> None:
    """Fails if the paid probe, which is a request too, goes to the global address with the host's key."""
    asked = _fake_litellm(monkeypatch)
    setattr(sys.modules["litellm"], attribute, value)
    models = _llms()
    with pytest.raises(RuntimeError, match="No candidates"):
        models.apply_config(LLMConfig(**PAID, only_cleared_models=True))
    assert asked == []

    setattr(sys.modules["litellm"], attribute, None)
    models.apply_config(LLMConfig(**PAID, only_cleared_models=True))
    assert asked == ["openai/gpt-5-mini"]


@pytest.mark.parametrize("probe", [True, False], ids=["probe", "no-probe"])
def test_the_redirect_warning_is_logged_once_per_host(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, probe: bool
) -> None:
    """Fails if the warning comes once per model or per selection, or if one host's silences another's."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    asked = _fake_litellm(monkeypatch)
    if probe:  # a variable would keep the host from being loaded, so the probe would not see it
        monkeypatch.setattr(sys.modules["litellm"], "api_base", ELSEWHERE, raising=False)
    else:
        monkeypatch.setenv("USE_LITELLM_PROXY", "True")
    models = _llms()
    config = LLMConfig(availability_probe=probe, availability_probe_allow_costly=probe, only_cleared_models=True)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="No candidates"):
            models.apply_config(config)
    if probe:
        assert len(_openai_models(models)) == 4
    warned = [r.getMessage().split()[1] for r in caplog.records if "would not go to the cleared host" in r.getMessage()]
    assert sorted(warned) == ["mistral", "openai"]
    assert asked == []


def test_strict_mode_loads_no_remote_row_behind_the_proxy_switch(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the switch is tied to one host, takes out a local server, or has its value logged."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    monkeypatch.setenv("USE_LITELLM_PROXY", "hunter2")
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, local_endpoints=[LLAMACPP]))
    assert set(models.model_info) == {"local:llamacpp/llama-local"}
    warnings = [r.getMessage() for r in caplog.records if "USE_LITELLM_PROXY" in r.getMessage()]
    assert [next(host for host in ("mistral", "openai") if host in w) for w in warnings] == ["mistral", "openai"]
    assert "hunter2" not in caplog.text


def test_a_send_is_refused_when_the_switch_is_set_after_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the switch is read only when the models are loaded."""
    asked = _fake_litellm(monkeypatch)
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    monkeypatch.setenv("USE_LITELLM_PROXY", "True")
    with pytest.raises(NotClearedError, match="because USE_LITELLM_PROXY is set"):
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert asked == []


def test_the_module_switch_is_refused_in_strict_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if `litellm.use_litellm_proxy` is ignored, or refused merely for existing."""
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    calls = _capture(monkeypatch, models)
    models._litellm_mod.use_litellm_proxy = False
    assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "ok"
    models._litellm_mod.use_litellm_proxy = True
    with pytest.raises(NotClearedError, match=r"because litellm\.use_litellm_proxy is set"):
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert len(calls) == 1


@pytest.mark.parametrize(("attribute", "value"), [("api_base", ELSEWHERE), ("use_litellm_proxy", True)])
def test_outside_strict_mode_a_module_setting_causes_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, attribute: str, value: object
) -> None:
    """Fails if the request is refused, the caller is not told, or is told at every send."""
    models = _llms()
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False))
    calls = _capture(monkeypatch, models)
    setattr(models._litellm_mod, attribute, value)
    for _ in range(2):
        assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "ok"
    assert [call["model"] for call in calls] == ["openai/gpt-5-mini"] * 2
    [warning] = [r.getMessage() for r in caplog.records if f"litellm.{attribute}" in r.getMessage()]
    assert "openai" in warning
    assert "hunter2" not in caplog.text


@pytest.mark.parametrize("failures", [1, 2])
def test_strict_mode_checks_every_failover_attempt(monkeypatch: pytest.MonkeyPatch, failures: int) -> None:
    """Fails if a model that selection wrongly offers is sent, retried or reported as a RuntimeError.

    A custom strategy stands in for the bug: once `failures` requests have
    failed, it returns a model that strict mode never loaded.
    """
    models = _llms()
    config = LLMConfig(**STRICT, rate_throttle=False, selection_strategy="buggy")
    calls: list[dict[str, Any]] = []

    def buggy(cands: Any, ctx: Any) -> Any:
        good = min(cands, key=lambda m: m.estimate_cost(1, 1))
        return replace(good, name="mistral/zai-glm-5-4") if len(calls) >= failures else good

    models.register_strategy("buggy", buggy)
    models.apply_config(config)
    calls = _capture(monkeypatch, models, failures=10)
    with pytest.raises(NotClearedError, match="mistral/zai-glm-5-4"):
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert [call["model"] for call in calls] == ["openai/gpt-5-mini", "openai/gpt-6-luna"][:failures]


@pytest.mark.parametrize(("fault", "error"), [
    ('"mistral/zai-glm-5-4" = true', PolicyConflictError),   # allows a model the policy denies
    ('"openai/gpt-6-soll" = false', PolicyConflictError),    # matches no model
    ("not toml", PolicyError),
    (None, PolicyError),                                     # the file is gone
], ids=["denied", "unmatched", "malformed", "missing"])
def test_a_policy_broken_while_running_reaches_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None, error: type[PolicyError]
) -> None:
    """Fails if the policy error met by failover is retried, blamed on a model or wrapped."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    policy = _policy_file(tmp_path, "")
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, policy_path=policy))
    calls: list[str] = []

    def send(litellm: object, **kwargs: Any) -> object:
        calls.append(kwargs["model"])
        if fault is None:
            policy.unlink()
        else:
            _policy_file(tmp_path, fault)
        raise _Down("down")

    applied: list[LLMConfig] = []
    apply = models.apply_config
    monkeypatch.setattr(models, "apply_config", lambda config: (applied.append(config), apply(config)))
    monkeypatch.setattr(models, "_litellm_ready", True)
    monkeypatch.setattr(models, "_call_with_backoff", send)
    with pytest.raises(PolicyError) as excinfo:
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert type(excinfo.value) is error
    assert calls == ["openai/gpt-5-mini"]
    assert len(applied) == 1
    assert models._temp_unavailable_models == {"openai/gpt-5-mini"}  # only the request that did fail
    assert models._temp_unavailable_providers == set()


@pytest.mark.parametrize("error", [PolicyError, PolicyConflictError, NotClearedError, AmbiguousModelError])
def test_a_policy_or_name_error_on_the_first_attempt_starts_no_failover(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    """Fails if the first attempt's error is blamed on the model, or another model is tried."""
    models = _llms()
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    calls: list[str] = []

    def send(litellm: object, **kwargs: Any) -> object:
        calls.append(kwargs["model"])
        raise error("stop")

    monkeypatch.setattr(models, "_litellm_ready", True)
    monkeypatch.setattr(models, "_call_with_backoff", send)
    with pytest.raises(error, match="^stop$"):
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert calls == ["openai/gpt-5-mini"]
    assert models._temp_unavailable_models == set()


def _attempts_logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the warnings about failed requests."""
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "failed" in r.getMessage()]


def test_every_failed_attempt_is_logged(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Fails if a call that another model answered leaves no trace of the failures, or the prompt is logged."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    calls = _capture(monkeypatch, models, failures=2)
    assert models.send_prompt("a private question", "a private role", model="gpt-5-mini", temperature=0.0) == "ok"
    assert [call["model"] for call in calls] == ["openai/gpt-5-mini", "openai/gpt-6-luna", "openai/gpt-6-sol"]
    logged = _attempts_logged(caplog)
    assert len(logged) == 2
    for message, name in zip(logged, ["openai/gpt-5-mini", "openai/gpt-6-luna"]):
        assert name in message and "_Down: down" in message
    assert "private" not in caplog.text


def test_running_out_of_models_is_not_logged_as_a_models_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if an attempt that found no model blames the last one tried, or raises while logging."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False, model_filter="gpt-5-mini"))
    _capture(monkeypatch, models, failures=10)
    with pytest.raises(RuntimeError, match="iterative failover also failed"):
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    first, *others = _attempts_logged(caplog)
    assert "openai/gpt-5-mini" in first
    assert len(others) == 5
    for message in others:
        assert "no model" in message and "RuntimeError: No candidates" in message


def test_an_ambiguous_name_met_during_failover_reaches_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if it is retried and reported as a failed request."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False, hosts=["anthropic", "mirror"],
                                  model_filter="claude-sonnet-5-6"))
    calls: list[str] = []

    def send(litellm: object, **kwargs: Any) -> object:
        calls.append(kwargs["model"])
        monkeypatch.setenv("MIRROR_API_KEY", "k")  # a second host now offers the filtered id
        raise _Down("down")

    monkeypatch.setattr(models, "_litellm_ready", True)
    monkeypatch.setattr(models, "_call_with_backoff", send)
    with pytest.raises(AmbiguousModelError, match="mirror/claude-sonnet-5-6"):
        models.send_prompt("hi", "sys", model="claude-sonnet-5-6", temperature=0.0)
    assert calls == ["anthropic/claude-sonnet-5-6"]


def test_failover_sends_a_local_model_with_its_own_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the second attempt tries the first model again, or lacks the local server's address."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, local_endpoints=[LLAMACPP]))
    calls = _capture(monkeypatch, models, failures=1)
    assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "ok"
    assert calls[0]["model"] == "openai/gpt-5-mini" and "api_base" not in calls[0]
    assert (calls[1]["model"], calls[1]["api_base"]) == ("openai/llama-local", "http://localhost:8080/v1")


@pytest.mark.parametrize("name", ["google/gemini-x", "gemini-x"])
def test_token_counting_uses_the_litellm_model_string(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Fails if LiteLLM is asked to count for a canonical name, which it does not know, or not at all."""
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    counted: list[str] = []

    def count(*, model: str, **kwargs: object) -> int:
        counted.append(model)
        return 5

    fake = types.SimpleNamespace(token_counter=count)
    monkeypatch.setitem(sys.modules, "litellm", fake)
    host = HostInfo(id="google", name="Google", env=("GEMINI_API_KEY",))
    row = CatalogueEntry(host="google", model_id="gemini-x", display_name="Gemini X",
                         price_input=1e-6, price_output=1e-6)
    models = LLMs(catalogue=sample_catalogue().extended([host], [row]))
    models.apply_config(LLMConfig(**LENIENT, hosts="google"))

    assert models._count_chat_tokens([{"role": "user", "content": "hi"}], name) == 5
    assert models.tokenize("hi", name) == 5
    fake.get_num_tokens = count
    assert models.tokenize("hi", name) == 5
    assert counted == ["gemini/gemini-x"] * 3


def test_counting_for_a_local_model_uses_no_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a tokenizer that may be downloaded is used: offline, that stalls the local fallback."""
    def refuse(*args: object, **kwargs: object) -> None:
        pytest.fail("a local count must not use a library")  # no `Exception`, so nothing swallows it

    models = _local_only(monkeypatch, "Meta-Llama-3-8B")
    calls = _capture(monkeypatch, models)
    models._litellm_mod.token_counter = models._litellm_mod.get_num_tokens = refuse
    monkeypatch.setitem(sys.modules, "litellm", models._litellm_mod)
    monkeypatch.setitem(sys.modules, "tiktoken", types.SimpleNamespace(get_encoding=refuse, encoding_for_model=refuse))
    counted: list[int] = []
    monkeypatch.setattr(models, "_throttle_if_needed", lambda **kwargs: counted.append(kwargs["tokens_in"]))

    # Each word and each punctuation mark counts as one.
    assert models.tokenize("some text", model="local:vllm/Meta-Llama-3-8B") == 2
    assert models.tokenize("some text") == 2  # the selected model, which is the local one
    models.send_prompt("Hello, world!", "Be brief.", model="Meta-Llama-3-8B", temperature=0.0)
    assert counted == [7]
    assert len(calls) == 1


# --- skills and where they came from ------------------------------------------

THREE_HOSTS = ["openai", "anthropic", "mistral"]


@pytest.fixture
def three_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake the keys of Anthropic and Mistral too."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("MISTRAL_API_KEY", "k")


def _scored(**config: Any) -> LLMs:
    """Apply a config to an `LLMs` that has the sample catalogue and the sample scores."""
    models = LLMs(catalogue=sample_catalogue(), scores=sample_scores())
    models.apply_config(LLMConfig(**{**LENIENT, "hosts": THREE_HOSTS, **config}))
    return models


def _skills(facts: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return the general skill, its source, the coding skill and its source."""
    return (facts["general_skill"], facts["general_skill_source"], facts["code_skill"], facts["code_skill_source"])


@pytest.mark.usefixtures("three_keys")
def test_model_info_carries_skills_and_sources() -> None:
    """Fails if a skill or its source is lost, swapped or not passed on to `ModelInfo`."""
    models = _scored()
    listed = {mi.name: vars(mi) for mi in models.list_candidates()}
    haiku  = "inherited:anthropic/claude-haiku-5"
    for facts in (models.model_info, listed):
        assert _skills(facts["openai/gpt-6-sol"]) == (0.75, "measured", 0.875, "measured")
        assert _skills(facts["anthropic/claude-haiku-5-5"]) == (0.25, haiku, 0.0, haiku)
        assert _skills(facts["mistral/mistral-large-4"]) == (None, "none", 0.5, "measured")


@pytest.mark.usefixtures("three_keys")
def test_the_metric_of_a_code_skill_is_reported_everywhere() -> None:
    """Fails if `model_info`, `ModelInfo.meta` or `describe_selection()` lacks it, or an override keeps it."""
    models  = _scored(model_scores={"openai/gpt-6-luna": {"code": 0.99}, "openai/gpt-6-sol": {"general": 0.5}})
    metrics = {
        "openai/gpt-6-sol"           : "Terminal-Bench / 4.1 / max effort",
        "anthropic/claude-haiku-5-5" : "DeepSWE / 1.1 / no variant",
        "openai/gpt-5-mini"          : None,
        "openai/gpt-6-luna"          : None,
    }
    listed     = {mi.name: mi.meta["code_skill_metric"] for mi in models.list_candidates()}
    considered = {row["name"]: row["code_skill_metric"] for row in models.describe_selection()["considered"]}
    for name, metric in metrics.items():
        assert (listed[name], considered[name]) == (metric, metric)
    loaded = {name: facts["code_skill_metric"] for name, facts in models.model_info.items()}
    assert {name: loaded[name] for name in metrics} == {
        **metrics, "openai/gpt-6-luna": "Terminal-Bench / 4.1 / max effort"}


@pytest.mark.usefixtures("three_keys")
@pytest.mark.parametrize(("strategy", "config", "chosen"), [
    ("code_skill_then_price", {"hosts": ["openai"]}, "openai/gpt-6-sol"),
    # It ties openai/gpt-6-sol at 0.875 and costs less.
    ("code_skill_then_price", {}, "anthropic/claude-sonnet-5-6"),
    # Its general skill is 0.0; that of mistral-large-4 is unknown.
    ("general_skill_then_price", {"hosts": ["mistral"], "only_cleared_models": True}, "mistral/mistral-small-2603"),
    ("code_skill_then_price", {"hosts": ["mistral"], "only_cleared_models": True}, "mistral/mistral-large-4"),
], ids=["best measured", "tie goes to the cheaper", "zero beats unknown", "known beats unknown"])
def test_skill_strategies_rank_by_the_scores(strategy: str, config: dict[str, Any], chosen: str) -> None:
    """Fails if a skill doesn't reach selection, a tie ignores the price, or 0.0 counts as unknown."""
    assert _scored(**config, selection_strategy=strategy).model == chosen


@pytest.mark.parametrize("given_by", ["config", "environment"])
def test_an_override_wins_and_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, given_by: str) -> None:
    """Fails if the measured value wins, or the override also changes the other skill or its source."""
    config: dict[str, Any] = {}
    if given_by == "config":
        config["model_scores"] = {"openai/gpt-6-luna": {"code": 0.99}}
    else:
        path = tmp_path / "scores.json"
        path.write_text('{"gpt-6-luna": {"code": 0.99}}', encoding="utf-8")
        monkeypatch.setenv("LLM_MODEL_SCORES_JSON", str(path))
    listed = {mi.name: vars(mi) for mi in _scored(**config).list_candidates()}
    assert _skills(listed["openai/gpt-6-luna"]) == (0.5, "measured", 0.99, "override")
    assert _skills(listed["openai/gpt-6-sol"]) == (0.75, "measured", 0.875, "measured")


def test_an_override_of_zero_is_an_override() -> None:
    """Fails if an override is tested for truth, so that 0.0 lets the measured value through."""
    models = _scored(model_scores={"openai/gpt-6-sol": {"general": 0.0}})
    listed = {mi.name: vars(mi) for mi in models.list_candidates()}
    assert _skills(listed["openai/gpt-6-sol"]) == (0.0, "override", 0.875, "measured")


@pytest.mark.usefixtures("three_keys")
@pytest.mark.parametrize("scores", [{}, {"scores": ScoresData()}], ids=["not given", "both absent"])
def test_a_catalogue_without_scores_leaves_skills_unknown(
    monkeypatch: pytest.MonkeyPatch, scores: dict[str, ScoresData]
) -> None:
    """Fails if scores are loaded for the caller's own catalogue, or absent ones break or invent something."""
    monkeypatch.setattr(llm, "load_scores", lambda *args, **kwargs: pytest.fail("scores were loaded"))
    models = LLMs(catalogue=sample_catalogue(), **scores)
    models.apply_config(LLMConfig(**LENIENT, hosts=THREE_HOSTS))
    assert "openai/gpt-6-sol" in models.model_info
    assert {_skills(facts) for facts in models.model_info.values()} == {(None, "none", None, "none")}
    absent = {"layer": None, "fetched_at": None}
    assert models.describe_selection()["scores"] == {"epoch": absent, "benchmarks": absent}


@pytest.mark.usefixtures("three_keys")
def test_strict_mode_keeps_no_scores_for_refused_models() -> None:
    """Fails if the scores bring back a model the policy refused; lenient mode shows it is scored."""
    refused = "mistral/zai-glm-5-4"
    assert _scored().model_info[refused]["code_skill"] == 0.5
    models = _scored(only_cleared_models=True)
    assert refused not in models.model_info
    assert refused not in str(models.describe_selection())


def test_describe_selection_reports_sources_and_the_scores_layers() -> None:
    """Fails if a source is missing, or the two scores documents are mixed up."""
    data = sample_scores()
    assert data.epoch is not None and data.benchmarks is not None
    data   = replace(data, epoch=replace(data.epoch, layer="cache", fetched_at=FETCHED - timedelta(days=1)))
    models = LLMs(catalogue=sample_catalogue(), scores=data)
    models.apply_config(LLMConfig(**LENIENT))
    described  = models.describe_selection()
    considered = {row["name"]: row for row in described["considered"]}
    assert _skills(considered["openai/gpt-6-sol"]) == (0.75, "measured", 0.875, "measured")
    assert {(row["source"], row["lab_source"]) for name, row in considered.items()
            if name == "openai/gpt-6-sol"} == {("models.dev", "canonical")}
    assert described["scores"] == {
        "epoch"      : {"layer": "cache",  "fetched_at": "2026-12-23T12:00:00+00:00"},
        "benchmarks" : {"layer": "memory", "fetched_at": "2026-12-24T12:00:00+00:00"},
    }


def test_a_local_model_names_its_host_as_the_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a declared local model is said to come from models.dev."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**LENIENT, local_endpoints=[LLAMACPP], only_local_models=True))
    [row] = models.describe_selection()["considered"]
    assert (row["source"], row["lab_source"]) == ("local:llamacpp", "declared")


def _recorded_scores(monkeypatch: pytest.MonkeyPatch, data: ScoresData) -> list[tuple[Path, dict[str, Any]]]:
    """Replace `load_scores` with one that returns `data`; return the calls it gets."""
    calls: list[tuple[Path, dict[str, Any]]] = []

    def load(cache_dir: Path, **kwargs: Any) -> ScoresData:
        calls.append((cache_dir, kwargs))
        return data

    monkeypatch.setattr(llm, "load_scores", load)
    return calls


@pytest.mark.parametrize(("catalogue_age", "scores_age"), [(timedelta(hours=3), timedelta(days=7)),
                                                         (timedelta(days=9), timedelta(days=9))])
def test_scores_are_refreshed_at_most_weekly(
    monkeypatch: pytest.MonkeyPatch, catalogue_age: timedelta, scores_age: timedelta
) -> None:
    """Fails if the scores are downloaded as often as the catalogue, or more often than the user asked."""
    catalogues = _recorded_loads(monkeypatch)
    calls = _recorded_scores(monkeypatch, sample_scores())
    LLMs().apply_config(LLMConfig(**CONFIG, catalogue_max_age=catalogue_age))
    assert catalogues[0][1]["max_age"] == catalogue_age
    assert calls[0][1]["max_age"] == scores_age


def test_scores_load_with_the_catalogue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a setting isn't passed on, the result is unused, or each config loads again."""
    catalogues = _recorded_loads(monkeypatch)
    calls  = _recorded_scores(monkeypatch, sample_scores())
    models = LLMs()
    config = LLMConfig(**CONFIG, cache_dir=tmp_path, catalogue_refresh="never", catalogue_max_age=timedelta(hours=3))
    models.apply_config(config)
    models.apply_config(config)
    [(cache_dir, kwargs)] = calls
    assert (cache_dir, kwargs["refresh"]) == (tmp_path, "never")
    assert kwargs["code_metrics"] == sample_rule().code_metrics
    assert kwargs["now"] == catalogues[0][1]["now"]
    assert models.model_info["openai/gpt-6-sol"]["code_skill"] == 0.875


def test_scores_are_loaded_again_whenever_the_catalogue_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if scores are downloaded while offline, or kept from then when the catalogue is replaced."""
    catalogues = _recorded_loads(monkeypatch)
    before = _recorded_scores(monkeypatch, ScoresData())
    online = False
    monkeypatch.setattr(llm, "is_internet_available", lambda *args, **kwargs: online)
    models = LLMs()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    config = LLMConfig(**LENIENT, local_endpoints=[LLAMACPP])
    models.apply_config(config)
    assert [kwargs["refresh"] for _, kwargs in before] == ["never"]
    online = True
    after  = _recorded_scores(monkeypatch, sample_scores())
    models.apply_config(config)
    models.apply_config(config)
    assert [kwargs["refresh"] for _, kwargs in after] == ["auto"]
    assert (len(before), len(catalogues)) == (1, 2)
    assert models.model_info["openai/gpt-6-sol"]["code_skill"] == 0.875


@pytest.mark.parametrize(("setting", "layer", "expected"), [
    ("auto", "cache", "auto"), ("auto", "stale-cache", "never"), ("auto", "snapshot", "never"),
    ("never", "stale-cache", "never"),
])
def test_scores_are_not_downloaded_after_the_catalogue_could_not_be(
    monkeypatch: pytest.MonkeyPatch, setting: str, layer: str, expected: str
) -> None:
    """Fails if one source that does not answer is waited for three times, or a good one stops the scores."""
    monkeypatch.setattr(llm, "load_catalogue", lambda *args, **kwargs: replace(sample_catalogue(), layer=layer))
    calls = _recorded_scores(monkeypatch, sample_scores())
    LLMs().apply_config(LLMConfig(**CONFIG, catalogue_refresh=setting))
    assert [kwargs["refresh"] for _, kwargs in calls] == [expected]


def test_a_failed_scores_load_does_not_replace_the_catalogue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a new catalogue is kept without its scores when loading those raises."""
    _recorded_loads(monkeypatch)

    def fail(*args: object, **kwargs: object) -> ScoresData:
        raise ValueError("broken rule")

    monkeypatch.setattr(llm, "load_scores", fail)
    models = LLMs()
    with pytest.raises(ValueError, match="broken rule"):
        models.apply_config(LLMConfig(**CONFIG))
    assert (models._catalogue, models._scores) == (None, None)


@pytest.mark.usefixtures("three_keys")
@pytest.mark.parametrize("given", [{}, {"scores": sample_scores()}], ids=["loaded", "given"])
def test_a_broken_rule_file_costs_only_the_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, given: dict[str, ScoresData]
) -> None:
    """Fails if a rule file that can't be read stops the caller, changes the models or is not named once."""
    _recorded_loads(monkeypatch)
    calls  = _recorded_scores(monkeypatch, sample_scores())
    config = LLMConfig(**{**LENIENT, "hosts": THREE_HOSTS, "model_scores": {"openai/gpt-6-luna": 0.9}})
    intact = LLMs(**given)
    intact.apply_config(config)
    calls.clear()
    path = tmp_path / "rule.toml"
    path.write_text("[code\n", encoding="utf-8")
    monkeypatch.setattr(scores_module, "RULE_PATH", path)
    caplog.clear()

    models = LLMs(**given)
    models.apply_config(config)
    models.apply_config(config)

    assert calls == []  # which benchmark scores to keep is not known
    assert (list(models.model_info), models.model) == (list(intact.model_info), intact.model)
    assert {_skills(facts) for facts in models.model_info.values()} == {(None, "none", None, "none")}
    listed = {mi.name: vars(mi) for mi in models.list_candidates()}
    assert _skills(listed["openai/gpt-6-luna"]) == (None, "none", 0.9, "override")
    [record] = [r for r in caplog.records if str(path) in r.getMessage()]
    assert record.levelname == "WARNING"
    assert "Cannot read the rule file" in record.getMessage()


def test_given_scores_are_used_with_a_loaded_catalogue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the caller's own scores are ignored or replaced when the catalogue is loaded."""
    _recorded_loads(monkeypatch)
    calls  = _recorded_scores(monkeypatch, ScoresData())
    models = LLMs(scores=sample_scores())
    models.apply_config(LLMConfig(**CONFIG))
    assert calls == []
    assert models.model_info["openai/gpt-6-sol"]["code_skill"] == 0.875


def test_alternative_model_restores_the_skills() -> None:
    """Fails if a look at another host leaves its models or loses the skills of the loaded ones."""
    models = _scored(hosts=["openai"])
    before = dict(models.model_info)
    found  = models.alternative_model(strategy="code_skill_then_price", model_filter="openai/gpt-6-luna")
    assert (found.name, found.code_skill, found.code_skill_source) == ("openai/gpt-6-luna", 0.25, "measured")
    assert dict(models.model_info) == before


def _with_metrics(data: ScoresData, metrics: Mapping[MetricId, Mapping[str, float]]) -> ScoresData:
    """Return scores whose benchmarks have only the given metrics."""
    assert data.benchmarks is not None
    return replace(data, benchmarks=replace(data.benchmarks, metrics=metrics))


@pytest.mark.parametrize("left", [None, 0, 7], ids=["not in the file", "no scores", "too few"])
def test_a_rule_metric_without_enough_scores_causes_one_warning(
    caplog: pytest.LogCaptureFixture, left: int | None
) -> None:
    """Fails if the coding skills lose their source unnoticed, or that is said at every config."""
    data = sample_scores()
    assert data.benchmarks is not None
    terminal_bench, deep_swe = sample_rule().code_metrics
    metrics = {terminal_bench: data.benchmarks.metrics[terminal_bench]}
    if left is not None:
        metrics[deep_swe] = {f"lab/{n}": float(n) for n in range(left)}
    models = LLMs(catalogue=sample_catalogue(), scores=_with_metrics(data, metrics))
    models.apply_config(LLMConfig(**CONFIG))
    models.apply_config(LLMConfig(**CONFIG))
    [record] = [r for r in caplog.records if "python -m emmykit.llm check" in r.getMessage()]
    assert record.levelname == "WARNING"
    assert "DeepSWE / 1.1 / no variant" in record.getMessage()
    assert "Terminal-Bench" not in record.getMessage()


def test_each_rule_metric_without_scores_is_warned_about(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if the first missing metric hides the second."""
    models = LLMs(catalogue=sample_catalogue(), scores=_with_metrics(sample_scores(), {}))
    models.apply_config(LLMConfig(**CONFIG))
    assert len([r for r in caplog.records if "python -m emmykit.llm check" in r.getMessage()]) == 2


def test_rule_metrics_with_scores_cause_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if healthy data is complained about."""
    LLMs(catalogue=sample_catalogue(), scores=sample_scores()).apply_config(LLMConfig(**CONFIG))
    assert "python -m emmykit.llm check" not in caplog.text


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
