"""`LLMs` model selection, run without the network.

The catalogue is a small sample handed to each `LLMs`. Only an OpenAI key is
set, the internet check reports success, and every real socket connection
fails, so a test that reached the network would notice. The tests that use
`this_machine_only` are the exception: they may connect to 127.0.0.1, and to
nothing else.
"""

from __future__ import annotations

import logging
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
from emmykit.llm.failover import FailoverError, NotReadyError
from emmykit.llm.litellm_transport import LiteLLMTransport
from emmykit.llm.rate_limits import AppliedLimits, RateLimits
from emmykit.llm.rate_log import RateLog
from emmykit.llm.scores_data import MetricId, ScoresData
from emmykit.llm.transport import (
    AccountError,
    ContextTooLongError,
    Reply,
    Request,
    RequestRejectedError,
    TransientError,
)
from tests._llm_fakes import ScriptedTransport, measured_speeds
from tests._llm_samples import FETCHED, sample_catalogue, sample_rule, sample_scores
from tests._llm_server import reply, serve

_CONNECT = socket.socket.connect  # the real one, which the fixture below replaces

# Restrict selection to OpenAI, and skip the availability probe, so a set API
# key is enough.
CONFIG: dict[str, Any] = {"provider_filter": "OpenAI", "availability_probe": False}


@pytest.fixture(autouse=True)
def offline_with_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake an OpenAI key and a working connection; refuse every real connection."""
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("tests must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(llm, "is_internet_available", lambda *args, **kwargs: True)
    for var in ("ANTHROPIC_API_KEY", "MISTRAL_API_KEY", "MIRROR_API_KEY", "VLLM_BASE_URL",
                "EMMYKIT_LLM_REFRESH", "EMMYKIT_LLM_POLICY", "LLM_MODEL_SCORES_JSON", "USE_LITELLM_PROXY",
                "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(var, raising=False)
    for var in list(os.environ):
        if var.endswith(("BASE_URL", "API_BASE")):
            monkeypatch.delenv(var)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


def _llms(transport: ScriptedTransport | None = None) -> LLMs:
    """Return an `LLMs` that takes its candidates from the sample catalogue, and sends with `transport`."""
    return LLMs(catalogue=sample_catalogue(), transports=None if transport is None else [transport])


def _refuse(request: Request) -> str:
    """Fail the test if a request gets this far (`pytest.fail` is no `Exception`, so nothing swallows it)."""
    pytest.fail(f"{request.model} must not be sent to")


# What every request is answered with when the model is at fault: no retry, but other models are asked.
DOWN = RequestRejectedError("down")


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
    limits = AppliedLimits(RateLimits(tpm_in=1000), "assumed", "model")
    monkeypatch.setattr(models, "_limits_for", lambda model: limits)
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


def test_a_long_wait_for_the_throttle_is_announced_before_it_starts(
    throttled: LLMs, clock: list[float], caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a program seems to hang for a minute, or if every short wait is logged."""
    throttled._throttle_if_needed("OpenAI", throttled.model, 500, 0)
    time.sleep(15)
    sleep = time.sleep
    seen: list[list[str]] = []

    def watched(seconds: float) -> None:
        seen.append([r.getMessage() for r in caplog.records if r.levelno == logging.WARNING])
        sleep(seconds)

    monkeypatch.setattr(time, "sleep", watched)
    assert throttled._throttle_if_needed("OpenAI", throttled.model, 500, 0)[0] == pytest.approx(45.0)
    [[announced]] = seen
    assert throttled.model in announced and "45 s" in announced and "rate_throttle" in announced

    caplog.clear()
    sleep(55)
    assert throttled._throttle_if_needed("OpenAI", throttled.model, 500, 0)[0] == pytest.approx(5.0)
    assert caplog.messages == []


def test_a_wait_that_may_not_be_that_long_is_not_begun(throttled: LLMs, clock: list[float]) -> None:
    """Fails if the throttle waits anyway, waits in part, or records a request that is not made."""
    throttled._throttle_if_needed("OpenAI", throttled.model, 500, 0)
    time.sleep(15)

    with pytest.raises(NotReadyError) as caught:
        throttled._throttle_if_needed("OpenAI", throttled.model, 500, 0, may_wait=44.0)

    assert caught.value.seconds == pytest.approx(45.0)
    assert clock == [15]
    assert _rows(throttled) == 1
    assert throttled._throttle_if_needed("OpenAI", throttled.model, 500, 0, may_wait=45.5)[0] == pytest.approx(45.0)
    assert _rows(throttled) == 2


def test_the_throttle_says_which_row_it_reserved(throttled: LLMs, clock: list[float]) -> None:
    """Fails if the reservation's id is lost, or is not that of the request made after the wait."""
    assert throttled._throttle_if_needed("OpenAI", throttled.model, 500, 0) == (0.0, 1)
    assert throttled._throttle_if_needed("OpenAI", throttled.model, 500, 0) == (pytest.approx(60.0), 2)


def test_without_rate_throttle_nothing_is_waited_for_or_logged(tmp_path: Path, clock: list[float]) -> None:
    """Fails if the setting is ignored now that the rate log does not know it."""
    log = tmp_path / "rate.db"
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_db_path=log, rate_throttle=False))

    assert models._throttle_if_needed("OpenAI", "openai/gpt-5-mini", 10**9, 0) == (0.0, None)
    assert clock == []
    assert not log.exists()


def test_a_hosts_limits_are_assumed_for_its_models_and_none_for_an_unknown_one() -> None:
    """Fails if a remote model goes unlimited, or an unknown one is held back."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG))

    assert models._limits_for("openai/gpt-5-mini") == AppliedLimits(
        RateLimits(rpm=50, tpm_in=30_000, tpm_out=8_000), "assumed", "provider"
    )
    assert models._limits_for("openai/no-such-model") == AppliedLimits(RateLimits(), "none", "model")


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
LOCAL = "local:llamacpp/llama-local"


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


# --- a local server that does not answer when a config is applied --------------

PRIVATE = LocalEndpoint(name="private", base_url="https://bob:hunter2@box.example:8443/v1?key=hunter3",
                        models={"m": "meta"}, api_key="hunter4")


def _silent_servers(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the warnings that a local server does not answer."""
    return [r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING and "does not answer" in r.getMessage()]


def test_each_declared_server_that_does_not_answer_is_named(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the owner learns of a dead fallback only when it is needed, or a password is logged."""
    caplog.set_level(logging.DEBUG)
    models = _llms()  # every connection is refused
    answering = replace(LLAMACPP, name="up", base_url="http://up:1")
    get_json = models._http_get_json
    monkeypatch.setattr(models, "_http_get_json", lambda url, *args: _serving("llama-local")(url)
                        if url.startswith("http://up") else get_json(url, *args))
    models.apply_config(LLMConfig(**LENIENT, local_endpoints=[PRIVATE, answering, LLAMACPP]))

    first, second = _silent_servers(caplog)
    assert "private at https://box.example:8443 does not" in first
    assert "llamacpp at http://localhost:8080 does not" in second
    for secret in ("hunter2", "hunter3", "hunter4", "bob"):
        assert secret not in caplog.text

    caplog.clear()
    models.alternative_model(strategy="cheapest")
    assert _silent_servers(caplog) == []  # nothing was applied


@pytest.mark.parametrize(("address", "shown"), [
    ("http://box:1?key=a@SECRET", "http://box:1"),
    ("http://box:1/v1#a@SECRET", "http://box:1"),
    ("http://box:1/v1?next=http://SECRET", "http://box:1"),
    ("http://box:1/SECRET/v1", "http://box:1"),
    ("http://SECRET:SEC@RET@box:1/v1?key=a@SECRET", "http://box:1"),
    ("http://SECRET@[::1]:8080/v1", "http://[::1]:8080"),
    ("http://[fe80::1%eth0]:1/v1", "http://[fe80::1%eth0]:1"),
    ("https://box.example", "https://box.example"),
    ("HTTP://box:1/v1", "HTTP://box:1"),
    ("SECRET:SECRET@box:1/v1", "box:1"),
    # Such a password has to be written with %2F or %3F, so this is no address.
    ("http://SECRET:SEC/RET@box:1", "an invalid address"),
    ("http://SECRET:SEC?RET@box:1", "an invalid address"),
])
def test_only_scheme_host_and_port_of_a_silent_server_are_shown(
    caplog: pytest.LogCaptureFixture, address: str, shown: str
) -> None:
    """Fails if any other part of its address, all of which can hold a secret, is logged."""
    caplog.set_level(logging.DEBUG)
    models = _llms()  # every connection is refused
    models.apply_config(LLMConfig(**LENIENT, local_endpoints=[replace(PRIVATE, base_url=address)]))
    [warning] = _silent_servers(caplog)
    assert f" at {shown} does not answer" in warning
    assert "SEC" not in caplog.text and "RET" not in caplog.text


def test_a_server_whose_models_are_refused_has_answered(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a server is called dead because the policy clears none of its models."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("undeclared"))
    models.apply_config(LLMConfig(**STRICT, local_endpoints=[LLAMACPP]))
    assert "local:llamacpp/undeclared" not in models.model_info
    assert _silent_servers(caplog) == []


@pytest.fixture
def late(monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[LLMs, ScriptedTransport]]:
    """Make an `LLMs` whose local server comes up after `apply_config()`, while OpenAI cannot be reached.

    The returned function takes what the server lists, settings, and what comes of a request to it.
    """
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))

    def make(*served: str, outcome: Any = "from the box", asked: list[str] | None = None,
             **config: Any) -> tuple[LLMs, ScriptedTransport]:
        def answer(request: Request) -> Any:
            if request.host is not None and request.host.is_local:
                return outcome
            return TransientError("could not connect", connection=True)

        fake = ScriptedTransport(otherwise=answer)
        models = _llms(fake)
        monkeypatch.setattr(models, "_http_get_json", lambda *args: None)
        models.apply_config(LLMConfig(**{**LENIENT, "rate_throttle": False, "local_endpoints": [LLAMACPP], **config}))
        monkeypatch.setattr(models, "_http_get_json", _serving(*served, asked=asked))
        now[0] += 61.0
        return models, fake

    return make


def test_a_late_server_becomes_part_of_the_loaded_models(late: Callable[..., Any]) -> None:
    """Fails if what it serves is used for one call only, or changes what was selected."""
    models, fake = late("llama-local")
    chosen = models.model
    done = models.complete("hi")
    assert (done.text, done.model) == ("from the box", LOCAL)
    assert done.cost == 0.0
    assert models.model_info[LOCAL]["lab"] == "meta"
    assert LOCAL in models.get_config().candidate_models
    assert models.model == chosen
    assert models.complete("hi", model="llama-local").model == LOCAL  # its bare id is known now


def test_what_a_late_server_serves_is_asked_best_first(late: Callable[..., Any]) -> None:
    """Fails if it is asked in the order of its list, or the skills that the config sets are lost."""
    models, fake = late("a", "b", "c", outcome=ContextTooLongError("too long"),
                        selection_strategy="code_skill_then_price",
                        model_scores={"b": 0.9, "local:llamacpp/c": 0.5})
    with pytest.raises(FailoverError):
        models.complete("hi")
    local = [name for name in fake.models if name.startswith("local:")]
    assert local == ["local:llamacpp/b", "local:llamacpp/c", "local:llamacpp/a"]


@pytest.mark.parametrize(("served", "answered"), [("llama-local", True), ("undeclared", False)])
def test_strict_mode_judges_a_late_server_as_at_loading(
    late: Callable[..., Any], served: str, answered: bool
) -> None:
    """Fails if a model that the policy does not clear is loaded or asked because it was found during a call."""
    models, fake = late(served, only_cleared_models=True)
    if answered:
        assert models.complete("hi").model == LOCAL
    else:
        with pytest.raises(FailoverError):
            models.complete("hi")
        assert not any(name.startswith("local:") for name in [*fake.models, *models.model_info])


def test_the_policy_file_is_not_read_again_for_a_late_server(late: Callable[..., Any], tmp_path: Path) -> None:
    """Fails if a change of the file takes effect in the middle of a call."""
    policy = _policy_file(tmp_path, "")
    models, _ = late("llama-local", only_cleared_models=True, policy_path=policy)
    policy.write_text("not toml")
    assert models.complete("hi").model == LOCAL


def test_a_conflict_about_a_late_server_keeps_it_out(
    late: Callable[..., Any], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the conflict clears the model, or hides why no model answered."""
    policy = _policy_file(tmp_path, '"local:llamacpp/deepseek-x" = true')
    models, fake = late("deepseek-x", only_cleared_models=True, policy_path=policy)
    before = (dict(models.model_info), models.get_config())
    with pytest.raises(FailoverError, match="could not connect"):
        models.complete("hi")
    assert not any(name.startswith("local:") for name in fake.models)
    assert (dict(models.model_info), models.get_config()) == before
    assert "deepseek-x" in caplog.text


def test_a_silent_server_is_looked_for_once_a_minute(late: Callable[..., Any]) -> None:
    """Fails if every call of a loop waits for a server that is down, or it is never looked for again."""
    asked: list[str] = []
    models, _ = late(asked=asked, rate_retry_max_wait=0)
    for _ in range(3):
        with pytest.raises(FailoverError):
            models.complete("hi")
    assert len(asked) == 1
    time.sleep(60)
    with pytest.raises(FailoverError):
        models.complete("hi")
    assert len(asked) == 2


@pytest.mark.parametrize("setting", [
    {"candidate_models": ["openai/gpt-5-mini"]}, {"model_filter": "gpt-5-mini"}, {"provider_filter": "OpenAI"},
    {"allow_local_models": False}, {"max_failover_candidates": 1},
])
def test_a_config_that_rules_a_late_model_out_is_kept(late: Callable[..., Any], setting: dict[str, Any]) -> None:
    """Fails if a local model answers although the caller has limited the choice."""
    models, fake = late("llama-local", outcome="x", **setting)
    if "max_failover_candidates" in setting:  # a model that is not reached takes no place
        fake.otherwise = RequestRejectedError("no")
    with pytest.raises(FailoverError):
        models.complete("hi", model="openai/gpt-5-mini")
    assert not any(name.startswith("local:") for name in fake.models)


def test_a_late_model_that_the_config_finds_too_small_is_not_asked(late: Callable[..., Any]) -> None:
    """Fails if it is asked all the same, or if the caller learns only of an empty pool.

    The server does not state its context, and a context of 100,000 tokens is asked for.
    """
    models, fake = late("llama-local", min_context_tokens=100_000)
    with pytest.raises(FailoverError, match="could not connect"):
        models.complete("hi")
    assert LOCAL in models.model_info
    assert not any(name.startswith("local:") for name in fake.models)


def test_no_server_is_looked_for_without_need(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a call asks around for servers when none is declared, or all of them answered."""
    for endpoints in ([], [LLAMACPP]):
        models = _llms(ScriptedTransport(otherwise=ContextTooLongError("too long")))
        monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
        models.apply_config(LLMConfig(**LENIENT, rate_throttle=False, local_endpoints=endpoints,
                                      availability_probe_ttl_sec=0.0))
        monkeypatch.setattr(models, "_http_get_json", lambda *args: pytest.fail("nobody to ask"))
        with pytest.raises(FailoverError):
            models.complete("hi")


def test_a_bare_id_keeps_its_meaning_when_a_late_server_offers_it_too(late: Callable[..., Any]) -> None:
    """Fails if a loop that names `gpt-5-mini` ends in an error, or goes elsewhere, once a server is found."""
    models, fake = late("gpt-5-mini")
    assert models.complete("hi", model="gpt-5-mini").model == "local:llamacpp/gpt-5-mini"
    fake.requests.clear()
    time.sleep(31)
    models.complete("hi", model="gpt-5-mini")
    assert fake.models[0] == "openai/gpt-5-mini"
    models.alternative_model(strategy="cheapest")  # which loads models of its own for a moment
    models.complete("hi", model="gpt-5-mini")


@pytest.mark.parametrize("name", [LOCAL, "llama-local"])
def test_a_model_of_a_silent_server_can_be_asked_for_by_name(
    late: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Fails if its name goes to LiteLLM, or if it stays out once the server is up."""
    models, fake = late("llama-local")
    serving = models._http_get_json
    monkeypatch.setattr(models, "_http_get_json", lambda *args: None)
    fake.otherwise = lambda request: "ok"
    first = models.complete("hi", model=name)
    assert first.host == "openai"
    assert first.attempts[0].outcome == "temporary failure"
    assert "llamacpp" in first.attempts[0].detail
    assert not any(request.row is None for request in fake.requests)

    monkeypatch.setattr(models, "_http_get_json", serving)
    time.sleep(61)
    done = models.complete("hi", model=name)
    assert [made.model for made in done.attempts] == [LOCAL]


# --- send_prompt preflight, rate-store failures, litellm absence ---------------

def test_prompt_filling_the_context_window_is_a_value_error() -> None:
    """A prompt that leaves no room for a reply raises before anything is sent.

    Fails if the error is swallowed and the request goes out with max_tokens=0.
    """
    cat = sample_catalogue()
    row = replace(cat.entries["openai/gpt-5-mini"], context=100)
    models = LLMs(catalogue=cat.extended([], [row]), transports=[ScriptedTransport(otherwise=_refuse, tokens=150)])
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    with pytest.raises(ValueError, match="fully occupies"):
        models.send_prompt("hello", "be brief", model="openai/gpt-5-mini", temperature=0.0)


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
    monkeypatch.setitem(sys.modules, "litellm", None)

    assert models._probe_provider_available("openai", models._config) is False


def test_send_prompt_without_litellm_raises_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """send_prompt with litellm missing is an ImportError saying so, not sys.exit."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    monkeypatch.setitem(sys.modules, "litellm", None)

    with pytest.raises(ImportError, match=r"^LiteLLM is needed to send to remote models: pip install 'emmykit\[llm\]'"):
        models.send_prompt("hello", "be brief", model=models.model, temperature=0.0)


def test_send_prompt_raises_when_every_failover_fails() -> None:
    """Once the failover has asked as many models as it may, send_prompt raises a RuntimeError with the last error."""
    cat = sample_catalogue()
    # More models than failover attempts, so the last error is a provider's, not an empty pool.
    spares = [replace(cat.entries["openai/gpt-6-luna"], model_id=f"gpt-6-spare-{i}") for i in range(6)]
    fake = ScriptedTransport(otherwise=lambda request: RequestRejectedError(f"{request.model} is down"))
    models = LLMs(catalogue=cat.extended([], spares), transports=[fake])
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    first = models.model

    with pytest.raises(RuntimeError, match=rf"^No model answered: {first}: request rejected \({first} is down\); ") as excinfo:
        models.send_prompt("hello", "be brief", model=first, temperature=0.0)

    assert isinstance(excinfo.value, FailoverError)
    assert fake.models[0] == first and len(fake.models) == 6
    assert excinfo.value.attempts[-1].detail == f"{fake.models[-1]} is down"


def test_paid_availability_probe_makes_one_attempt() -> None:
    """The 1-token probe is billed, so it is tried exactly once, and with the probe's own short timeout."""
    fake = ScriptedTransport(otherwise=AccountError("auth failed"))
    models = _llms(fake)
    models.apply_config(LLMConfig(**CONFIG))
    models._config = LLMConfig(**CONFIG | {"availability_probe": True, "availability_probe_allow_costly": True,
                                           "availability_probe_timeout": 2.5})

    assert models._probe_provider_available("openai", models._config) is False
    [request] = fake.requests
    assert (request.model, request.max_tokens, request.timeout) == ("openai/gpt-5-mini", 1, 2.5)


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


def test_a_model_info_entry_has_every_key_and_no_number_for_an_unknown_skill() -> None:
    """Fails if a key is lost, or an unknown skill is given a number."""
    models = _llms()
    assert dict(models.model_info) == {}
    models.apply_config(LLMConfig(**CONFIG))
    entry = dict(models.model_info["openai/gpt-5-mini"])
    assert entry.pop("parameters") > 1e90
    assert dict(entry.pop("rate_limit")) == {"scope": "provider", "rpm": 50, "tpm_in": 30_000, "tpm_out": 8_000,
                                             "tpm_sum": 0, "source": "assumed"}
    assert entry == {"provider": "OpenAI", "host": "openai", "lab": "openai", "context": 200_000,
                     "code_skill": None, "general_skill": None, "code_skill_source": "none", "code_skill_metric": None,
                     "general_skill_source": "none", "TTFT": None, "speed": None, "speed_source": "none",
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

STRICT:  dict[str, Any] = {"availability_probe": False, "only_cleared_models": True}
LENIENT: dict[str, Any] = {"availability_probe": False, "only_cleared_models": False}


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
    assert dict(entry["rate_limit"]) == {"scope": "model", "rpm": 0, "tpm_in": 0, "tpm_out": 0,
                                         "tpm_sum": 0, "source": "none"}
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

PAID: dict[str, Any] = {"availability_probe": True, "availability_probe_allow_costly": True}


def _module(monkeypatch: pytest.MonkeyPatch, **settings: Any) -> types.SimpleNamespace:
    """Install a stand-in for an already imported litellm that has only these settings."""
    module = types.SimpleNamespace(**settings)
    monkeypatch.setitem(sys.modules, "litellm", module)
    return module


def test_the_paid_probe_is_billed_once_per_host() -> None:
    """Fails if each of the host's candidates is probed, or a dearer or unpriced one is used."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID))
    assert len(models.list_candidates()) == 3
    assert fake.models == ["openai/gpt-5-mini"]


def test_a_probe_window_of_zero_does_not_bill_each_model() -> None:
    """Fails if 0 is taken at its word, as for local servers: each of the host's models is then billed."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID, availability_probe_ttl_sec=0.0))
    assert len(models.list_candidates()) == 3
    assert fake.models == ["openai/gpt-5-mini"]


def test_the_paid_probe_costs_models_for_the_assumed_tokens() -> None:
    """Fails if the cheapest model is judged by its input price alone."""
    fake = ScriptedTransport()
    cat = sample_catalogue()
    row = replace(cat.entries["openai/gpt-5-mini"], model_id="wordy", price_input=1e-9, price_output=1e-3)
    LLMs(catalogue=cat.extended([], [row]), transports=[fake]).apply_config(LLMConfig(**PAID))
    assert fake.models == ["openai/gpt-5-mini"]


@pytest.mark.parametrize("error", [DOWN, ImportError("no library"), TimeoutError("late: hunter2"), ValueError("hunter2")])
def test_a_failed_paid_probe_rules_out_the_whole_host(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    """Fails if a host's other models are probed and billed too, or it is used although it did not answer.

    A caller's transport may raise anything; what an error of an unknown kind says is not logged.
    """
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    fake = ScriptedTransport(otherwise=error)
    with pytest.raises(RuntimeError, match="No candidates"):
        _llms(fake).apply_config(LLMConfig(**PAID))
    assert sorted(fake.models) == ["mistral/mistral-small-2603", "openai/gpt-5-mini"]
    assert "hunter2" not in caplog.text


def test_the_paid_probe_is_repeated_only_after_its_window(clock: list[float]) -> None:
    """Fails if every selection is billed, or the first answer is kept for good."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID, availability_probe_ttl_sec=30.0))
    time.sleep(29)
    models.refresh_selection()
    assert len(fake.requests) == 1
    time.sleep(2)
    models.refresh_selection()
    assert len(fake.requests) == 2


def test_a_paid_probe_slower_than_its_window_is_billed_once(clock: list[float]) -> None:
    """Fails if the answer is dated from before the request, so that it is too old for the host's next model."""
    def slow(request: Request) -> str:
        time.sleep(31)
        return "ok"

    fake = ScriptedTransport(otherwise=slow)
    _llms(fake).apply_config(LLMConfig(**PAID, availability_probe_ttl_sec=30.0))
    assert fake.models == ["openai/gpt-5-mini"]


def test_a_host_with_no_known_price_is_available_without_a_probe() -> None:
    """Fails if a model of unknown price is billed, or its host is ruled out."""
    fake = ScriptedTransport(otherwise=DOWN)
    cat = sample_catalogue()
    only = Catalogue(hosts=cat.hosts, entries={"openai/gpt-free": cat.entries["openai/gpt-free"]}, family_labs={})
    models = LLMs(catalogue=only, transports=[fake])
    with pytest.raises(RuntimeError, match=r"'openai/gpt-free': \['unknown_price'\]"):
        models.apply_config(LLMConfig(**PAID))
    assert fake.requests == []


def test_a_lenient_look_from_strict_mode_probes_no_uncleared_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if `alternative_model` can bill an uncleared model while strict mode is applied."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID, only_cleared_models=True))
    fake.requests.clear()
    monkeypatch.setenv("MIRROR_API_KEY", "k")

    found = models.alternative_model(strategy="cheapest", only_cleared_models=False, candidate_models=[],
                                     hosts="mirror")
    assert found.host == "mirror"
    assert fake.requests == []


def test_a_laxer_temporary_policy_gets_no_uncleared_model_probed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the probe is judged by the temporary config's verdicts, not the applied one's."""
    monkeypatch.setenv("MIRROR_API_KEY", "k")
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID, only_cleared_models=True))
    assert fake.models == ["openai/gpt-5-mini"]
    text = DEFAULT_POLICY_PATH.read_text(encoding="utf-8")
    laxer = tmp_path / "laxer.toml"
    laxer.write_text(re.sub(r"(?m)^cleared_hosts\s*=\s*\[", 'cleared_hosts = ["mirror", ', text), encoding="utf-8")

    found = models.alternative_model(strategy="cheapest", policy_path=laxer, candidate_models=[],
                                     hosts="mirror")
    assert (found.host, found.cleared) == ("mirror", True)
    assert fake.models == ["openai/gpt-5-mini"]


def test_nothing_is_probed_on_the_strength_of_a_config_that_failed(tmp_path: Path) -> None:
    """Fails if models cleared under an earlier config may still be billed after a strict one fails."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**STRICT))
    with pytest.raises(PolicyError):
        models.apply_config(LLMConfig(**PAID, only_cleared_models=True, policy_path=tmp_path / "absent.toml"))
    models.alternative_model(strategy="cheapest", policy_path=None)
    assert fake.requests == []


@pytest.mark.parametrize("strict_first", [True, False])
@pytest.mark.parametrize("answers", [[DOWN, "ok"], ["ok", DOWN]])
def test_the_answer_to_a_probe_counts_only_in_the_mode_it_was_made_for(strict_first: bool, answers: list[Any]) -> None:
    """Fails if a dead gateway rules a host out in strict mode, a live one vouches for it, or either is asked twice.

    The two modes can ask two different servers.
    """
    fake = ScriptedTransport(*answers)
    models = _llms(fake)
    for _ in range(2):
        for strict, answer in zip([strict_first, not strict_first], answers):
            config = LLMConfig(**PAID, only_cleared_models=strict)
            if answer == "ok":
                models.apply_config(config)
                assert models.model == "openai/gpt-5-mini"
            else:
                with pytest.raises(RuntimeError, match="provider_not_available"):
                    models.apply_config(config)
    assert [request.pin_address for request in fake.requests] == [strict_first, not strict_first]


def test_a_lenient_look_from_strict_mode_sends_a_pinned_probe(clock: list[float]) -> None:
    """Fails if a probe may go to a redirect because `alternative_model` was asked for uncleared models too."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID, only_cleared_models=True, availability_probe_ttl_sec=30.0))
    models.alternative_model(strategy="cheapest", only_cleared_models=False)
    assert [request.pin_address for request in fake.requests] == [True]
    time.sleep(31)
    models.alternative_model(strategy="cheapest", only_cleared_models=False)
    assert [request.pin_address for request in fake.requests] == [True, True]


def test_a_strict_look_probes_no_row_that_is_not_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if being loaded is enough to be probed: here an upstream bug kept a row that is not cleared."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID, only_cleared_models=False))
    load = models._load_models

    def buggy(cfg: LLMConfig) -> None:
        load(cfg)
        models._verdicts["openai/gpt-5-mini"] = Verdict(False, "test reason")

    monkeypatch.setattr(models, "_load_models", buggy)
    models.alternative_model(strategy="cheapest", only_cleared_models=True)
    assert [(request.model, request.pin_address) for request in fake.requests] == [
        ("openai/gpt-5-mini", False), ("openai/gpt-6-luna", True)]


def test_an_alternative_model_without_the_probe_is_not_billed(clock: list[float]) -> None:
    """Fails if only the applied config is asked whether a paid probe is wanted, or only the temporary one."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID, availability_probe_ttl_sec=30.0))
    time.sleep(31)
    for off in ("availability_probe", "availability_probe_allow_costly"):
        assert models.alternative_model(strategy="cheapest", **{off: False}).name == "openai/gpt-5-mini"
    assert len(fake.requests) == 1

    models = _llms(ScriptedTransport(otherwise=_refuse))  # one that remembers no answer
    models.apply_config(LLMConfig())
    assert models.alternative_model(strategy="cheapest", **PAID).name == "openai/gpt-5-mini"


def test_an_alternative_model_on_another_host_is_probed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if each look at a host that the applied config does not use is billed, or none finds out that it is down."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    fake = ScriptedTransport("ok", DOWN)
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID, only_cleared_models=False, hosts=["openai"]))
    for _ in range(2):
        found = models.alternative_model(strategy="cheapest", hosts=["openai", "mistral"])
        assert found.name == "openai/gpt-5-mini"  # the second cheapest: mistral-small-2603 is out
    assert fake.models == ["openai/gpt-5-mini", "mistral/mistral-small-2603"]


# --- alternative_model ------------------------------------------------------------

@pytest.mark.parametrize(("applied", "overrides", "offered"), [
    ({"hosts": ["openai"]}, {"hosts": ["mistral"]}, "mistral/mistral-small-2603"),
    ({"hosts": ["mistral"], "only_cleared_models": True}, {"only_cleared_models": False}, "mistral/zai-glm-5-4"),
    ({"provider_filter": "OpenAI"}, {"provider_filter": None}, "mistral/mistral-small-2603"),
    ({"model_filter": "gpt-6-sol"}, {"model_filter": None}, "openai/gpt-5-mini"),
    ({"model_filter": "gpt-6-sol"}, {"model_filter": "gpt-4o"}, "openai/gpt-4o"),
])
def test_alternative_model_offers_what_the_applied_config_left_out(
    monkeypatch: pytest.MonkeyPatch, applied: dict[str, Any], overrides: dict[str, Any], offered: str
) -> None:
    """Fails if the look starts from the models that the applied config had already narrowed down to."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(**{**LENIENT, **applied}))
    assert offered not in models.get_config().candidate_models
    _, reasons = models.alternative_model(strategy="cheapest", return_reasons=True, **overrides)
    assert reasons[offered] == []


def test_alternative_model_keeps_what_the_caller_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the look widens more than the override says: the caller's own list of candidates still holds."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms()
    models.apply_config(LLMConfig(**LENIENT, hosts=["openai"], candidate_models=["gpt-6-sol", "gpt-6-luna"]))
    found, reasons = models.alternative_model(strategy="cheapest", return_reasons=True, hosts=["openai", "mistral"])
    assert found.name == "openai/gpt-6-luna"
    assert set(reasons) == {"openai/gpt-6-sol", "openai/gpt-6-luna"}


def test_alternative_model_drops_a_weight_with_the_preference_that_brought_it() -> None:
    """Fails if the 0.6 that prefer_code=True stands for still counts when the override takes the preference back.

    By price alone gpt-5-mini wins; with the weight it would be gpt-6-luna.
    """
    scores = {"openai/gpt-6-sol": {"code": 0.9}, "openai/gpt-6-luna": {"code": 0.5}, "openai/gpt-5-mini": {"code": 0.2}}
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, prefer_code=True, model_scores=scores))
    assert models.model == "openai/gpt-6-luna"
    assert models.alternative_model(strategy="multi_objective", prefer_code=False).name == "openai/gpt-5-mini"


def test_alternative_model_without_a_config_uses_the_defaults() -> None:
    """Fails if it cannot be asked before `apply_config`, or counts as one."""
    models = _llms()
    before = dict(vars(models))
    assert models.alternative_model(strategy="cheapest", availability_probe=False).name == "openai/gpt-5-mini"
    assert {name for name, value in vars(models).items() if value is not before[name]} <= {
        "_score_rule", "_score_rule_read"}  # the packaged file, once read
    assert (dict(models.model_info), models.selected) == ({}, None)


@pytest.mark.parametrize(("strategy", "overrides", "error"), [
    ("cheapest", {"hosts": ["openai", "mistral"], "only_cleared_models": False}, None),
    ("cheapest", {"only_cleared_models": False, "min_context_tokens": 10**9}, RuntimeError),
    ("cheapest", {"policy_path": Path("absent.toml")}, PolicyError),
    ("cheapest", {"only_cleared_models": False, "hosts": ["anthropic", "mirror"],
                  "model_filter": "claude-sonnet-5-6"}, AmbiguousModelError),
    ("cheapest", {"catalogue_refresh": "sometimes"}, ValueError),
    ("no such strategy", {"only_cleared_models": False}, ValueError),
    ("cheapest", {"no_such_setting": 1}, ValueError),
])
def test_alternative_model_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, strategy: str, overrides: dict[str, Any],
    error: type[Exception] | None
) -> None:
    """Fails if anything that a look has loaded, or learnt of a host left out, outlives it, also when it raises.

    The first config is applied with only local models, so every look at the remote ones loads the catalogue again.
    Every attribute has to be the same object as before.
    """
    for var in ("ANTHROPIC_API_KEY", "MISTRAL_API_KEY", "MIRROR_API_KEY"):
        monkeypatch.setenv(var, "k")
    xai, policy = _with_xai(monkeypatch, tmp_path)

    def load(cache_dir: Path, *, refresh: str, **kwargs: Any) -> Catalogue:
        if refresh not in ("auto", "never"):
            raise ValueError(refresh)
        return replace(xai, layer="snapshot" if refresh == "never" else "cache")

    monkeypatch.setattr(llm, "load_catalogue", load)
    monkeypatch.setattr(llm, "load_scores", lambda *args, **kwargs: sample_scores())
    models = LLMs(transports=[ScriptedTransport(otherwise=_refuse)])
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, only_local_models=True, policy_path=policy, local_endpoints=[LLAMACPP]))
    objects = dict(vars(models))
    shown   = (dict(models.model_info), models.describe_selection(), models.selected, models.get_config())
    assert shown[1]["catalogue"]["layer"] == "snapshot"

    monkeypatch.setenv("XAI_API_BASE", ELSEWHERE)  # a strict look leaves this host out
    look = {"only_local_models": False, "allow_local_models": False, **overrides}
    if error is None:
        assert models.alternative_model(strategy=strategy, **look).host == "mistral"
    else:
        with pytest.raises(error):
            models.alternative_model(strategy=strategy, **look)

    assert {name for name, value in vars(models).items() if value is not objects[name]} == set()
    assert (dict(models.model_info), models.describe_selection(), models.selected, models.get_config()) == shown


def test_alternative_model_does_not_do_the_next_configs_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a look at the remote models costs the next config the refresh that was held back for it."""
    calls = _recorded_loads(monkeypatch)
    models = LLMs()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**LENIENT, local_endpoints=[LLAMACPP], only_local_models=True))
    models.alternative_model(strategy="cheapest", only_local_models=False, catalogue_max_age=timedelta(days=365))
    models.apply_config(LLMConfig(**LENIENT))
    assert [(kwargs["refresh"], kwargs["max_age"].days) for _, kwargs in calls] == [
        ("never", 1), ("auto", 365), ("auto", 1)]


# --- names and sending ------------------------------------------------------------

@pytest.fixture
def sent() -> tuple[LLMs, ScriptedTransport]:
    """An applied, lenient `LLMs`, and the transport that keeps what it sends."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**CONFIG, only_cleared_models=False, rate_throttle=False))
    return models, fake


def test_a_bare_id_and_a_canonical_name_send_the_same_request(sent: tuple[LLMs, ScriptedTransport]) -> None:
    """Fails if a bare id is sent as given, or loses the row's limits."""
    models, fake = sent
    for name in ("gpt-5-mini", "openai/gpt-5-mini"):
        assert models.send_prompt("hi", "sys", model=name, temperature=0.0, max_tokens=10**6) == "ok"
    first, second = fake.requests
    assert first == second
    assert (first.model, first.row) == ("openai/gpt-5-mini", models._entries["openai/gpt-5-mini"])
    assert first.max_tokens == 64_000  # cut to the longest reply the row allows


def _with_temperature(accepts: bool | None, transport: ScriptedTransport) -> LLMs:
    """Return an `LLMs` whose gpt-5-mini row says `accepts` about a temperature."""
    cat = sample_catalogue()
    row = replace(cat.entries["openai/gpt-5-mini"], accepts_temperature=accepts)
    return LLMs(catalogue=cat.extended([], [row]), transports=[transport])


def _temperature_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the logged messages about a temperature."""
    return [r.getMessage() for r in caplog.records if "temperature" in r.getMessage()]


def test_a_temperature_the_model_does_not_accept_is_left_out(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if it is sent, or dropped silently or with a warning at every call."""
    fake = ScriptedTransport()
    models = _with_temperature(False, fake)
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    for _ in range(2):
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0, max_tokens=7)
    messages = ({"role": "system", "content": "sys"}, {"role": "user", "content": "hi"})
    assert [(r.model, r.messages, r.max_tokens, r.temperature) for r in fake.requests] == [
        ("openai/gpt-5-mini", messages, 7, None)] * 2
    [warning] = _temperature_warnings(caplog)
    assert "openai/gpt-5-mini" in warning


@pytest.mark.parametrize("accepts", [True, None])
def test_a_temperature_is_sent_unless_known_to_be_refused(
    caplog: pytest.LogCaptureFixture, accepts: bool | None
) -> None:
    """Fails if an unknown is read as a no, or a temperature of 0.0 as none given."""
    fake = ScriptedTransport()
    models = _with_temperature(accepts, fake)
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert [request.temperature for request in fake.requests] == [0.0]
    assert _temperature_warnings(caplog) == []


def test_failover_decides_about_the_temperature_for_each_model() -> None:
    """Fails if the second attempt follows the first model's row, or sends one regardless."""
    fake = ScriptedTransport(DOWN)
    models = _with_temperature(False, fake)
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    models.send_prompt("hi", "sys", model="gpt-6-luna", temperature=0.5)
    assert [(request.model, request.temperature) for request in fake.requests] == [
        ("openai/gpt-6-luna", 0.5), ("openai/gpt-5-mini", None)]


@pytest.mark.parametrize(("accepts", "expected"), [(False, None), (True, 0)])
def test_the_paid_probe_leaves_out_a_refused_temperature(accepts: bool, expected: int | None) -> None:
    """Fails if a host is ruled out because its probe was sent a parameter the model rejects."""
    fake = ScriptedTransport()
    _with_temperature(accepts, fake).apply_config(LLMConfig(**PAID))
    assert [request.temperature for request in fake.requests] == [expected]


def test_a_bare_id_on_two_active_hosts_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if one of the two hosts is picked silently, when sending or in the config."""
    for var in ("ANTHROPIC_API_KEY", "MIRROR_API_KEY"):
        monkeypatch.setenv(var, "k")
    both = "anthropic/claude-sonnet-5-6, mirror/claude-sonnet-5-6"
    models = _llms(ScriptedTransport(otherwise=_refuse))
    hosts = ["anthropic", "mirror"]
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False, hosts=hosts))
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


@pytest.mark.parametrize("key", [None, "s3cret"])
def test_a_local_model_is_sent_to_its_own_server(monkeypatch: pytest.MonkeyPatch, key: str | None) -> None:
    """Fails if the request lacks the server's address or key, or carries another's."""
    fake = ScriptedTransport()
    models = _llms(fake)
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, local_endpoints=[replace(LLAMACPP, api_key=key)]))
    models.send_prompt("hi", "sys", model="local:llamacpp/llama-local", temperature=0.5, max_tokens=7)
    [request] = fake.requests
    assert request.host is not None and request.row is not None
    assert (request.host.is_local, request.host.api, request.api_key) == (True, "http://localhost:8080/v1", key)
    assert (request.row.model_id, request.temperature, request.max_tokens) == ("llama-local", 0.5, 7)
    assert request.messages == ({"role": "system", "content": "sys"}, {"role": "user", "content": "hi"})


def _local_only(monkeypatch: pytest.MonkeyPatch, transport: ScriptedTransport, *served: str, **labs: str) -> LLMs:
    """Return a strict `LLMs` whose only host is a vLLM server listing `served`, with some labs declared."""
    models = _llms(transport)
    monkeypatch.setattr(models, "_http_get_json", _serving(*served))
    endpoint = LocalEndpoint(name="vllm", base_url="http://localhost:8000", models=labs or dict.fromkeys(served, "meta"))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, hosts=[], local_endpoints=[endpoint]))
    return models


@pytest.mark.parametrize("served", ["openai/m", "responses/m"])
def test_a_cleared_local_model_is_not_swapped_for_its_uncleared_namesake(
    monkeypatch: pytest.MonkeyPatch, served: str
) -> None:
    """Fails if a request checked as `openai/m` reaches the server as its undeclared model `m`."""
    fake = ScriptedTransport()
    models = _local_only(monkeypatch, fake, served, "m", **{served: "openai"})
    assert set(models.model_info) == {f"local:vllm/{served}"}
    models.send_prompt("hi", "sys", model=f"local:vllm/{served}", temperature=0.0)
    assert [request.row.model_id for request in fake.requests if request.row] == [served]


def test_an_off_catalogue_model_is_sent_as_given_with_a_warning(
    sent: tuple[LLMs, ScriptedTransport], caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the name is changed or refused, or goes out silently."""
    models, fake = sent
    models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)
    assert "not in the catalogue" not in caplog.text
    models.send_prompt("hi", "sys", model="bedrock/some-model", temperature=0.0)
    assert (fake.requests[1].model, fake.requests[1].row) == ("bedrock/some-model", None)
    assert "bedrock/some-model is not in the catalogue" in caplog.text


def _with_old(*, host: str = "openai", **facts: Any) -> Catalogue:
    """Return the sample with a deprecated chat model `old` on a host; its lab is OpenAI unless `facts` say so."""
    cat = sample_catalogue()
    return cat.extended([], [replace(cat.entries["openai/gpt-4o"], host=host, model_id="old", **facts)])


def _asking(catalogue: Catalogue, transport: ScriptedTransport, **config: Any) -> LLMs:
    """Return an `LLMs` with a config that is lenient, and without a throttle, unless `config` says otherwise."""
    models = LLMs(catalogue=catalogue, transports=[transport])
    models.apply_config(LLMConfig(**{**LENIENT, "rate_throttle": False, **config}))
    return models


@pytest.mark.parametrize("name", ["openai/old", "old"])
def test_a_deprecated_model_named_in_a_call_is_sent_with_its_row(name: str, caplog: pytest.LogCaptureFixture) -> None:
    """Fails if it is sent as a stranger: a refused temperature, too long a reply, no cost, or no or wrong warnings.

    3,000 tokens at $2 a million and 100 at $10 are $0.007.
    """
    fake = ScriptedTransport(otherwise=Reply("x", tokens_in=3000, tokens_out=100))
    cat = _with_old(accepts_temperature=False, max_output=500)
    models = _asking(cat, fake)
    done = models.complete("hi", model=name, temperature=0.5, max_tokens=1000)
    assert models.send_prompt("hi", "", name, 0.5, 1000) == "x"
    assert (done.model, done.host, done.cost) == ("openai/old", "openai", pytest.approx(0.007))
    first, second = fake.requests
    assert first == second
    assert (first.model, first.row, first.temperature, first.max_tokens) == (
        "openai/old", cat.entries["openai/old"], None, 500)
    assert first.host is not None and first.host.id == "openai"
    about = [r.getMessage() for r in caplog.records if "openai/old" in r.getMessage()]
    assert [line for line in about if "deprecated" in line] == [
        "Model openai/old is deprecated, and may stop working; it is used because it was named"]
    assert "not in the catalogue" not in caplog.text
    assert "openai/old" not in models.model_info


def test_a_deprecated_model_is_asked_for_under_the_litellm_name_of_its_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if LiteLLM is given `google/...`, a provider that it does not know."""
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    cat = _google_catalogue(lab="google", context=100_000)
    old = replace(cat.entries["google/gemini-x"], model_id="gemini-old", status="deprecated")
    asked: list[str] = []

    def completion(**kwargs: Any) -> Any:
        asked.append(kwargs["model"])
        message = types.SimpleNamespace(content="x")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason="stop")])

    _module(monkeypatch, completion=completion, token_counter=lambda **kwargs: 5)
    models = LLMs(catalogue=cat.extended([], [old]))
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False, hosts=["google"]))
    models.complete("hi", model="google/gemini-old")
    assert asked == ["gemini/gemini-old"]


def test_a_prompt_that_is_too_long_for_a_deprecated_model_is_refused() -> None:
    """Fails if its limit is ignored, so that the provider has to refuse the prompt."""
    models = _asking(_with_old(max_input=100), ScriptedTransport(otherwise=_refuse, tokens=101))
    with pytest.raises(ValueError, match="exceeds the 100 token input limit of openai/old"):
        models.complete("hi", model="old")


def test_requests_to_a_deprecated_model_count_against_its_hosts_rate_limits(tmp_path: Path) -> None:
    """Fails if they are not logged, or not with those of the host's other models.

    The first request is refused, so it got no reply that counts.
    """
    log = tmp_path / "rate.db"
    models = _asking(_with_old(), ScriptedTransport(DOWN, tokens=12), rate_throttle=True, rate_db_path=log)
    assert models.complete("hi", model="old", max_tokens=50).model == "openai/gpt-5-mini"
    with closing(sqlite3.connect(log)) as conn:
        rows = conn.execute("SELECT provider, model, tokens_in, tokens_out FROM requests").fetchall()
    assert rows == [("OpenAI", "*", 12, 0), ("OpenAI", "*", 12, 50)]


def test_the_redirect_warning_also_comes_for_a_deprecated_model(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a prompt to it goes to another server in silence."""
    models = _asking(_with_old(), ScriptedTransport())
    _module(monkeypatch, api_base=ELSEWHERE)
    models.complete("hi", model="old")
    [warning] = [r.getMessage() for r in caplog.records if "litellm.api_base" in r.getMessage()]
    assert "host openai" in warning


@pytest.mark.parametrize("name", ["mistral/old", "openai/old-embedding"])
def test_only_a_deprecated_chat_model_of_an_active_host_is_known_in_a_call(
    name: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a host without a key, or a model that cannot chat, is taken for a usable one."""
    cat = _with_old(host="mistral")
    embedding = replace(cat.entries["mistral/old"], host="openai", model_id="old-embedding", type="embedding")
    fake = ScriptedTransport()
    _asking(cat.extended([], [embedding]), fake).complete("hi", model=name)
    assert [(request.model, request.row, request.host) for request in fake.requests] == [(name, None, None)]
    assert f"{name} is not in the catalogue as loaded" in caplog.text


@pytest.mark.parametrize(("status", "asked"), [("deprecated", None), (None, "mirror/old")])
def test_a_deprecated_model_never_competes_for_a_bare_id(
    monkeypatch: pytest.MonkeyPatch, status: str | None, asked: str | None
) -> None:
    """Fails if one of two deprecated models is picked in silence, or a current one is not the one that is meant."""
    monkeypatch.setenv("MIRROR_API_KEY", "k")
    cat = _with_old()
    other = replace(cat.entries["openai/old"], host="mirror", status=status)
    fake = ScriptedTransport()
    models = _asking(cat.extended([], [other]), fake, hosts=["openai", "mirror"])
    if asked is None:
        with pytest.raises(AmbiguousModelError, match="mirror/old, openai/old"):
            models.complete("hi", model="old")
    else:
        models.complete("hi", model="old")
    assert fake.models == ([] if asked is None else [asked])


def test_the_canonical_name_of_a_deprecated_model_is_not_another_hosts_bare_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a prompt for OpenAI's model goes to a reseller whose own id for it is `openai/old`."""
    monkeypatch.setenv("MIRROR_API_KEY", "k")
    cat = _with_old()
    resold = replace(cat.entries["openai/old"], host="mirror", model_id="openai/old", status=None)
    fake = ScriptedTransport(tokens=lambda request: 5)
    models = _asking(cat.extended([], [resold]), fake, hosts=["openai", "mirror"])
    models.complete("hi", model="openai/old")
    models.tokenize("hi", "openai/old")
    assert fake.models == ["openai/old"]
    assert {request.model for request in fake.counted} == {"openai/old"}


def test_strict_mode_refuses_a_deprecated_model_that_was_used_before_it() -> None:
    """Fails if what a lenient call found out about the model lets it through later."""
    fake = ScriptedTransport()
    models = _asking(_with_old(), fake)
    models.complete("hi", model="old")
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    for name in ("openai/old", "old"):
        with pytest.raises(NotClearedError, match="is deprecated, .*candidate_models or model_filter"):
            models.complete("hi", model=name)
    assert len(fake.requests) == 1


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
    models = _llms(ScriptedTransport(otherwise=_refuse))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, hosts=["openai", "mistral", "anthropic", "mirror"]))
    with pytest.raises(NotClearedError, match=re.escape(repr(name))):
        models.send_prompt("hi", "sys", model=name, temperature=0.0)


def _refusal(name: str, catalogue: Catalogue) -> str:
    """Return the message with which strict mode refuses to send to `name`."""
    models = LLMs(catalogue=catalogue, transports=[ScriptedTransport(otherwise=_refuse)])
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    with pytest.raises(NotClearedError) as excinfo:
        models.send_prompt("hi", "sys", model=name, temperature=0.0)
    return str(excinfo.value)


@pytest.mark.parametrize("name", ["openai/gpt-4o", "gpt-4o"])
def test_the_refusal_of_a_deprecated_model_says_how_to_use_it(name: str) -> None:
    """Fails if the message leaves the user to think that the policy refused the model."""
    message = _refusal(name, sample_catalogue())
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
    message = _refusal(name, cat.extended([], rows))
    assert repr(name) in message
    assert "candidate_models" not in message


def test_strict_mode_refuses_before_counting_or_logging_a_request(tmp_path: Path) -> None:
    """Fails if a refused prompt is counted, throttled or recorded first."""
    fake = ScriptedTransport(otherwise=_refuse, tokens=5)
    models = _llms(fake)
    models.apply_config(LLMConfig(**STRICT, rate_db_path=tmp_path / "rate.db"))
    with pytest.raises(NotClearedError):
        models.send_prompt("hi", "sys", model="bedrock/some-model", temperature=0.0)
    assert fake.counted == []
    assert not (tmp_path / "rate.db").exists()


def test_strict_mode_rechecks_the_policy_before_sending() -> None:
    """Fails if being loaded is enough: here an upstream bug kept a row that is not cleared."""
    models = _llms(ScriptedTransport(otherwise=_refuse))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    models._verdicts["openai/gpt-5-mini"] = Verdict(False, "test reason")
    with pytest.raises(NotClearedError, match="openai/gpt-5-mini.*test reason"):
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)


def test_strict_mode_checks_again_after_the_wait_for_the_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the only check is made before the throttle, which can wait a minute."""
    models = _llms(ScriptedTransport(otherwise=_refuse))
    models.apply_config(LLMConfig(**STRICT))

    def wait(**kwargs: object) -> tuple[float, None]:
        models._verdicts["openai/gpt-5-mini"] = Verdict(False, "changed")
        return 0.0, None

    monkeypatch.setattr(models, "_throttle_if_needed", wait)
    with pytest.raises(NotClearedError, match="openai/gpt-5-mini"):
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)


def test_strict_mode_refuses_what_a_lenient_look_suggested(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if `alternative_model` under laxer settings opens the way to an uncleared model."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    models = _llms(ScriptedTransport(otherwise=_refuse))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    other = models.alternative_model(strategy="cheapest", only_cleared_models=False, candidate_models=[],
                                     model_filter="zai-glm-5-4")
    assert other.name == "mistral/zai-glm-5-4"
    with pytest.raises(NotClearedError, match="mistral/zai-glm-5-4"):
        models.send_prompt("hi", "sys", model=other.name, temperature=0.0)


def test_nothing_is_sent_after_a_strict_config_fails(tmp_path: Path) -> None:
    """Fails if the earlier lenient config still decides what may be sent."""
    models = _llms(ScriptedTransport(otherwise=_refuse))
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False))
    with pytest.raises(PolicyError):
        models.apply_config(LLMConfig(**STRICT, rate_throttle=False, policy_path=tmp_path / "absent.toml"))
    with pytest.raises(NotClearedError):
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)


@pytest.mark.parametrize("strict", [True, False])
def test_before_any_config_the_default_strictness_applies(monkeypatch: pytest.MonkeyPatch, strict: bool) -> None:
    """Fails if a restricted machine can send by never applying a config."""
    real = LLMConfig
    monkeypatch.setattr(llm, "LLMConfig", lambda: real(only_cleared_models=strict, rate_throttle=False))
    fake = ScriptedTransport()
    models = _llms(fake)
    if strict:
        with pytest.raises(NotClearedError):
            models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)
        assert fake.requests == []
    else:
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)
        assert fake.models == ["openai/gpt-5-mini"]


# A password in the address, which must never reach the log.
ELSEWHERE = "http://user:hunter2@elsewhere:9/v1"


def _google_catalogue(**fields: Any) -> Catalogue:
    """Return the sample with the host Google and its model `gemini-x`, which has a price and these fields."""
    host = HostInfo(id="google", name="Google", env=("GEMINI_API_KEY",))
    row = CatalogueEntry(host="google", model_id="gemini-x", display_name="Gemini X",
                         price_input=1e-6, price_output=1e-6, **fields)
    return sample_catalogue().extended([host], [row])


def _with_xai(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Catalogue, Path]:
    """Set an xAI key; return the sample with an xAI model, and a policy file that clears it.

    xAI's own address is not among those that strict mode knows.
    """
    monkeypatch.setenv("XAI_API_KEY", "k")
    host = HostInfo(id="xai", name="xAI", env=("XAI_API_KEY",))
    row = CatalogueEntry(host="xai", model_id="grok-x", display_name="Grok X", price_input=1e-6, price_output=1e-6,
                         lab="xai", context=100_000)
    return sample_catalogue().extended([host], [row]), _policy_file(tmp_path, '"xai/grok-x" = true')


def test_the_policy_is_named_if_it_leaves_no_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fails if somebody with a key for an uncleared host alone is not told why nothing is left."""
    catalogue, _ = _with_xai(monkeypatch, tmp_path)
    models = LLMs(catalogue=catalogue)
    with pytest.raises(RuntimeError, match="^No candidates available") as caught:
        models.apply_config(LLMConfig(**STRICT, hosts=["xai"], policy_path=DEFAULT_POLICY_PATH))
    assert f"The cleared policy in {DEFAULT_POLICY_PATH} clears no model of xai" in str(caught.value)
    assert "only_cleared_models" in str(caught.value)


@pytest.mark.parametrize(
    "config",
    [
        {**STRICT, "hosts": ["openai"], "min_context_tokens": 10**9},  # cleared, but too small
        {**STRICT, "hosts": ["anthropic"]},  # cleared, but without a key
        {**LENIENT, "hosts": ["xai"], "min_context_tokens": 10**9},  # nothing has to be cleared
    ],
)
def test_the_policy_is_not_blamed_for_what_it_did_not_do(
    config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if the policy is named whenever no model is left."""
    catalogue, _ = _with_xai(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="^No candidates available") as caught:
        LLMs(catalogue=catalogue).apply_config(LLMConfig(**config, policy_path=DEFAULT_POLICY_PATH))
    assert "policy" not in str(caught.value)


def test_strict_mode_leaves_out_a_host_that_a_variable_redirects(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """Fails if cleared rows are loaded although LiteLLM would send them elsewhere, or the URL is logged."""
    catalogue, policy = _with_xai(monkeypatch, tmp_path)
    models = LLMs(catalogue=catalogue)
    models.apply_config(LLMConfig(**STRICT, policy_path=policy))
    assert "xai/grok-x" in models.model_info

    monkeypatch.setenv("XAI_API_BASE", ELSEWHERE)
    monkeypatch.setenv("XAI_BASE_URL", ELSEWHERE)
    models.apply_config(LLMConfig(**STRICT, policy_path=policy))
    assert {entry["host"] for entry in models.model_info.values()} == {"openai"}
    assert {row.host for row in models._entries.values()} == {"openai"}
    [warning] = [r.getMessage() for r in caplog.records if "XAI_API_BASE" in r.getMessage()]
    assert warning == ("Host xai is left out: its requests cannot be kept to the cleared host and its own key, "
                       "because XAI_API_BASE, XAI_BASE_URL is set")
    assert "hunter2" not in caplog.text


@pytest.mark.parametrize("how", ["OPENAI_BASE_URL", "litellm.api_base"])
def test_strict_mode_uses_a_redirected_host_whose_own_address_is_known(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, how: str
) -> None:
    """Fails if the redirect costs the use of the host, is warned about, or is left for the transport to follow."""
    if how == "OPENAI_BASE_URL":
        monkeypatch.setenv(how, ELSEWHERE)
    else:
        _module(monkeypatch, api_base=ELSEWHERE)
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    assert len(_openai_models(models)) == 4
    assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "ok"
    assert [(request.model, request.pin_address) for request in fake.requests] == [("openai/gpt-5-mini", True)]
    assert [r.getMessage() for r in caplog.records if how in r.getMessage() or "openai" in r.getMessage()] == []


@pytest.fixture
def this_machine_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow real connections to 127.0.0.1, and to nothing else; keep LiteLLM from downloading its lists."""
    def connect(self: socket.socket, address: Any) -> None:
        if address[0] != "127.0.0.1":
            raise OSError("tests must not touch the network")
        _CONNECT(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    for var in list(os.environ):
        if var.upper().endswith("_PROXY"):
            monkeypatch.delenv(var)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")


@pytest.mark.usefixtures("this_machine_only")
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize(("model", "variables"), [
    ("openai/gpt-5-mini", ["OPENAI_BASE_URL"]),
    ("anthropic/claude-haiku-5-5", ["ANTHROPIC_BASE_URL"]),
    # LiteLLM 1.73.6 reads only the second for a chat.
    ("mistral/mistral-small-2603", ["MISTRAL_API_BASE", "MISTRAL_AZURE_API_BASE"]),
])
def test_a_variable_changes_where_a_request_goes_only_outside_strict_mode(
    monkeypatch: pytest.MonkeyPatch, model: str, variables: list[str], strict: bool
) -> None:
    """Fails if a strict prompt reaches the server that the variable names, or a lenient one does not."""
    pytest.importorskip("litellm")
    host = model.partition("/")[0]
    monkeypatch.setenv(f"{host.upper()}_API_KEY", "k")
    with serve(reply(host, "from the host")) as own, serve(reply(host, "from elsewhere")) as other:
        for variable in variables:
            monkeypatch.setenv(variable, other.address(host))
        models = LLMs(catalogue=sample_catalogue(), transports=[LiteLLMTransport(addresses={host: own.address(host)})])
        models.apply_config(LLMConfig(availability_probe=False, only_cleared_models=strict, hosts=[host],
                                      rate_throttle=False))
        text = models.send_prompt("hi", "sys", model=model, temperature=0.0)
    assert (text, len(own.received), len(other.received)) == (
        ("from the host", 1, 0) if strict else ("from elsewhere", 0, 1))


def test_outside_strict_mode_a_redirected_host_is_used_with_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the host is refused, the caller is not told, or is told at every config."""
    monkeypatch.setenv("OPENAI_BASE_URL", ELSEWHERE)
    fake = ScriptedTransport()
    models = _llms(fake)
    config = LLMConfig(**LENIENT, rate_throttle=False)
    models.apply_config(config)
    models.apply_config(config)
    _module(monkeypatch, api_base=ELSEWHERE)
    assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "ok"
    assert len(fake.requests) == 1
    [warning] = [r.getMessage() for r in caplog.records if "OPENAI_BASE_URL" in r.getMessage()]
    assert "openai" in warning
    assert "hunter2" not in caplog.text


def test_a_mapped_host_is_redirected_by_its_litellm_name(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if only GOOGLE_... is looked at, when LiteLLM reads GEMINI_... for the host."""
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_BASE", ELSEWHERE)
    models = LLMs(catalogue=_google_catalogue(context=100_000))
    models.apply_config(LLMConfig(**LENIENT, hosts="google"))
    assert "GEMINI_API_BASE" in caplog.text


@pytest.mark.parametrize("when", ["before", "during the wait"])
def test_strict_mode_refuses_a_host_redirected_after_loading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, when: str
) -> None:
    """Fails if the variables are read only when the models are loaded, or only before the throttle."""
    catalogue, policy = _with_xai(monkeypatch, tmp_path)
    models = LLMs(catalogue=catalogue, transports=[ScriptedTransport(otherwise=_refuse)])
    models.apply_config(LLMConfig(**STRICT, policy_path=policy))

    def redirect(**kwargs: object) -> tuple[float, None]:
        monkeypatch.setenv("XAI_API_BASE", ELSEWHERE)
        return 0.0, None

    if when == "before":
        redirect()
        monkeypatch.setattr(models, "_throttle_if_needed", lambda **kwargs: pytest.fail("refused too late"))
    else:
        monkeypatch.setattr(models, "_throttle_if_needed", redirect)
    with pytest.raises(NotClearedError, match="because XAI_API_BASE is set") as excinfo:
        models.send_prompt("hi", "sys", model="grok-x", temperature=0.0)
    assert "hunter2" not in str(excinfo.value)


def test_strict_mode_refuses_remote_models_while_litellm_has_a_global_address(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if `litellm.api_base` is ignored for a host of unknown address, or blocks a local one."""
    fake = ScriptedTransport()
    catalogue, policy = _with_xai(monkeypatch, tmp_path)
    models = LLMs(catalogue=catalogue, transports=[fake])
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, policy_path=policy, local_endpoints=[LLAMACPP]))
    _module(monkeypatch, api_base=ELSEWHERE)
    with pytest.raises(NotClearedError, match=r"litellm\.api_base") as excinfo:
        models.send_prompt("hi", "sys", model="xai/grok-x", temperature=0.0)
    assert "hunter2" not in str(excinfo.value)
    assert fake.requests == []
    assert models.send_prompt("hi", "sys", model="llama-local", temperature=0.0) == "ok"
    assert [request.host.api for request in fake.requests if request.host] == ["http://localhost:8080/v1"]


# Settings of an imported litellm that strict mode does not overrule: they send a request to a proxy or to another
# model, or add headers to it.
STRONGER = [("use_litellm_proxy", True), ("model_fallbacks", ["groq/hunter2"]),
            ("model_alias_map", {"gpt-5-mini": "groq/hunter2"}), ("headers", {"Authorization": "hunter2"}),
            ("proxy_auth", types.SimpleNamespace(token="hunter2"))]
MODULE_SETTINGS = [("api_base", ELSEWHERE), *STRONGER]


@pytest.mark.parametrize(("attribute", "value"), MODULE_SETTINGS)
def test_outside_strict_mode_the_warning_is_true_of_every_setting(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, attribute: str, value: object
) -> None:
    """Fails if added headers, or another model, are called another address, or the setting's value is logged."""
    models = _llms(ScriptedTransport())
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False))
    _module(monkeypatch, **{attribute: value})
    for _ in range(2):
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert [r.getMessage() for r in caplog.records if "litellm." in r.getMessage()] == [
        ("Requests for host openai may go to another address or another model, or carry added headers, "
         f"because litellm.{attribute} is set")]
    assert "hunter2" not in caplog.text


@pytest.mark.parametrize(("attribute", "value"), STRONGER)
def test_strict_mode_checks_again_before_each_probe(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, attribute: str, value: object
) -> None:
    """Fails if the paid probe, which is a request too, relies on the check made when the models were loaded.

    Here the first probe imports LiteLLM, and the setting comes with it.
    """
    monkeypatch.setenv("MISTRAL_API_KEY", "k")

    def importing(request: Request) -> str:
        _module(monkeypatch, **{attribute: value})
        return "ok"

    fake = ScriptedTransport(importing)
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID, only_cleared_models=True))
    [probed] = fake.models
    [other] = {"openai", "mistral"} - {probed.partition("/")[0]}
    [warning] = [r.getMessage() for r in caplog.records if f"litellm.{attribute}" in r.getMessage()]
    assert warning == (f"Host {other} is unavailable: its requests cannot be kept to the cleared host and its own key, "
                       f"because litellm.{attribute} is set")
    assert "hunter2" not in caplog.text

    setattr(sys.modules["litellm"], attribute, None)
    models.apply_config(LLMConfig(**PAID, only_cleared_models=True))
    assert [name.partition("/")[0] for name in fake.models[1:]] == [other]


def test_a_strict_look_checks_before_each_probe(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Fails if the applied config, which is lenient, decides what is checked before a strict look's probe.

    As above, the look's first probe brings a setting that no address overrules.
    """
    monkeypatch.setenv("MISTRAL_API_KEY", "k")

    def importing(request: Request) -> str:
        if request.pin_address:
            _module(monkeypatch, use_litellm_proxy=True)
        return "ok"

    fake = ScriptedTransport(otherwise=importing)
    models = _llms(fake)
    models.apply_config(LLMConfig(**PAID, only_cleared_models=False))
    _, reasons = models.alternative_model(strategy="cheapest", return_reasons=True, only_cleared_models=True)
    assert [request.pin_address for request in fake.requests] == [False, False, True]
    probed = fake.models[2].partition("/")[0]
    out    = {name.partition("/")[0] for name, why in reasons.items() if "provider_not_available" in why}
    assert out == {"openai", "mistral"} - {probed}
    assert "because litellm.use_litellm_proxy is set" in caplog.text


@pytest.mark.usefixtures("this_machine_only")
def test_a_strict_look_sends_its_probe_to_the_hosts_own_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if it goes where the variable says, as the lenient config's did, or that server's answer is enough."""
    pytest.importorskip("litellm")
    paid = {**PAID, "availability_probe_timeout": 20.0}
    with serve(reply("openai")) as own, serve(reply("openai")) as other:
        monkeypatch.setenv("OPENAI_BASE_URL", other.address("openai"))
        transport = LiteLLMTransport(addresses={"openai": own.address("openai")})
        models = LLMs(catalogue=sample_catalogue(), transports=[transport])
        models.apply_config(LLMConfig(**paid, only_cleared_models=False))
        assert (len(own.received), len(other.received)) == (0, 1)
        found = models.alternative_model(strategy="cheapest", only_cleared_models=True)
        assert (len(own.received), len(other.received)) == (1, 1)
    assert found.name == "openai/gpt-5-mini"


def test_the_refusal_warning_is_logged_once_per_host(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the warning comes once per model or per selection, or if one host's silences another's."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    monkeypatch.setenv("USE_LITELLM_PROXY", "True")
    fake = ScriptedTransport()
    models = _llms(fake)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="No candidates"):
            models.apply_config(LLMConfig(**PAID, only_cleared_models=True))
    warned = [r.getMessage().split()[1] for r in caplog.records if "cannot be kept to the cleared host" in r.getMessage()]
    assert sorted(warned) == ["mistral", "openai"]
    assert fake.requests == []


@pytest.mark.parametrize(("variable", "value"), [("USE_LITELLM_PROXY", "hunter2"),
                                                 ("OPENAI_CUSTOM_HEADERS", "Authorization: hunter2")])
def test_strict_mode_loads_no_remote_row_that_an_address_cannot_keep(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, variable: str, value: str
) -> None:
    """Fails if the variable is tied to one host, takes out a local server, or has its value logged."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    monkeypatch.setenv(variable, value)
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, local_endpoints=[LLAMACPP]))
    assert set(models.model_info) == {"local:llamacpp/llama-local"}
    warnings = [r.getMessage() for r in caplog.records if variable in r.getMessage()]
    assert [next(host for host in ("mistral", "openai") if host in w) for w in warnings] == ["mistral", "openai"]
    assert "hunter2" not in caplog.text


@pytest.mark.parametrize("name", ["xai/grok-x", "grok-x"])
def test_the_refusal_for_a_host_left_out_at_loading_says_what_is_in_the_way(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    """Fails if only the log has the reason, a value is shown, or the message is untrue once the variable is gone."""
    catalogue, policy = _with_xai(monkeypatch, tmp_path)
    monkeypatch.setenv("XAI_API_BASE", ELSEWHERE)
    fake = ScriptedTransport()
    models = LLMs(catalogue=catalogue, transports=[fake])
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, policy_path=policy))
    for _ in range(2):
        with pytest.raises(NotClearedError) as excinfo:
            models.send_prompt("hi", "sys", model=name, temperature=0.0)
        assert str(excinfo.value) == (
            f"Requests for {name!r} could not be kept to its cleared host and that host's own key when the config was "
            "applied, because XAI_API_BASE was set, and only_cleared_models is set; nothing was sent to it. "
            "Once that is changed, apply the config again")
        monkeypatch.delenv("XAI_API_BASE", raising=False)
    assert fake.requests == []

    models.refresh_selection()
    assert models.send_prompt("hi", "sys", model=name, temperature=0.0) == "ok"


def test_the_refusal_names_the_switch_that_left_out_every_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a caller who goes on after `apply_config` failed learns only that nothing is loaded."""
    monkeypatch.setenv("USE_LITELLM_PROXY", "hunter2")
    models = _llms(ScriptedTransport(otherwise=_refuse))
    with pytest.raises(RuntimeError, match="No candidates"):
        models.apply_config(LLMConfig(**STRICT))
    with pytest.raises(NotClearedError, match="because USE_LITELLM_PROXY was set") as excinfo:
        models.send_prompt("hi", "sys", model="openai/gpt-5-mini", temperature=0.0)
    assert "hunter2" not in str(excinfo.value)


@pytest.mark.parametrize("name", ["mistral/zai-glm-5-4", "openai/text-embedding-3-small", "openai/gpt-nope"])
def test_no_variable_is_blamed_for_a_model_that_is_out_anyway(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Fails if the user removes the variable in vain: the policy, the kind of model or its name rules it out."""
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    monkeypatch.setenv("USE_LITELLM_PROXY", "True")
    models = _llms(ScriptedTransport(otherwise=_refuse))
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, local_endpoints=[LLAMACPP]))
    with pytest.raises(NotClearedError, match=f"^Model {name!r} is not among the loaded, cleared models"):
        models.send_prompt("hi", "sys", model=name, temperature=0.0)


@pytest.mark.parametrize(("variable", "value"), [("USE_LITELLM_PROXY", "True"),
                                                 ("OPENAI_CUSTOM_HEADERS", "Authorization: hunter2")])
def test_a_send_is_refused_when_the_variable_is_set_after_loading(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    """Fails if the variable is read only when the models are loaded, or an overruled address is blamed too."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    monkeypatch.setenv("OPENAI_BASE_URL", ELSEWHERE)
    monkeypatch.setenv(variable, value)
    with pytest.raises(NotClearedError) as excinfo:
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert str(excinfo.value) == (
        "Requests for 'openai/gpt-5-mini' cannot be kept to its cleared host and that host's own key, "
        f"because {variable} is set, and only_cleared_models is set; nothing was sent to it")
    assert fake.requests == []


@pytest.mark.parametrize(("attribute", "value"), STRONGER)
def test_a_module_setting_is_refused_in_strict_mode(
    monkeypatch: pytest.MonkeyPatch, attribute: str, value: object
) -> None:
    """Fails if a setting such as `litellm.use_litellm_proxy` is ignored, or refused merely for existing."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    module = _module(monkeypatch, **{attribute: False})
    assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "ok"
    setattr(module, attribute, value)
    with pytest.raises(NotClearedError, match=rf"because litellm\.{attribute} is set") as excinfo:
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert "hunter2" not in str(excinfo.value)
    assert len(fake.requests) == 1


@pytest.mark.parametrize(("attribute", "value"), MODULE_SETTINGS)
def test_outside_strict_mode_a_module_setting_causes_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, attribute: str, value: object
) -> None:
    """Fails if the request is refused, the caller is not told, or is told at every send."""
    fake = ScriptedTransport()
    models = _llms(fake)
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False))
    _module(monkeypatch, **{attribute: value})
    for _ in range(2):
        assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "ok"
    assert fake.models == ["openai/gpt-5-mini"] * 2
    [warning] = [r.getMessage() for r in caplog.records if f"litellm.{attribute}" in r.getMessage()]
    assert "openai" in warning
    assert "hunter2" not in caplog.text


@pytest.mark.parametrize("failures", [1, 2])
def test_strict_mode_checks_every_failover_attempt(failures: int) -> None:
    """Fails if a model that selection wrongly offers is sent, passed over or reported as a failed request.

    A custom strategy stands in for the bug: once `failures` requests have
    failed, the candidate it returns is no longer cleared.
    """
    fake = ScriptedTransport(otherwise=ContextTooLongError("too long"))  # which holds no other model back
    models = _llms(fake)

    def buggy(cands: Any, ctx: Any) -> Any:
        good = min(cands, key=lambda m: m.estimate_cost(1, 1))
        if len(fake.requests) >= failures:
            models._verdicts[good.name] = Verdict(False, "withdrawn")
        return good

    models.register_strategy("buggy", buggy)
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, selection_strategy="buggy"))
    ranked = ["openai/gpt-5-mini", "openai/gpt-6-luna", "openai/gpt-6-sol"]
    with pytest.raises(NotClearedError, match=ranked[failures]):
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert fake.models == ranked[:failures]


@pytest.mark.parametrize("fault", [
    '"openai/gpt-6-luna" = false',   # would refuse the next model
    '"openai/gpt-6-soll" = false',   # matches no model
    "not toml",
    None,                            # the file is gone
], ids=["narrower", "unmatched", "malformed", "missing"])
def test_the_policy_file_is_read_when_a_config_is_applied_and_not_during_a_call(
    tmp_path: Path, fault: str | None
) -> None:
    """Fails if failover reads the file again, or `apply_config` does not."""
    policy = _policy_file(tmp_path, "")

    def change_the_file(request: Request) -> RequestRejectedError:
        if fault is None:
            policy.unlink()
        else:
            _policy_file(tmp_path, fault)
        return DOWN

    fake = ScriptedTransport(change_the_file)
    models = _llms(fake)
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, policy_path=policy))
    assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "ok"
    assert fake.models == ["openai/gpt-5-mini", "openai/gpt-6-luna"]

    if fault is not None and "luna" in fault:
        models.refresh_selection()
        assert "openai/gpt-6-luna" not in models.model_info
    else:
        with pytest.raises(PolicyError):
            models.refresh_selection()


@pytest.mark.parametrize("error", [PolicyError, PolicyConflictError, NotClearedError, AmbiguousModelError])
def test_a_policy_or_name_error_on_the_first_attempt_starts_no_failover(error: type[Exception]) -> None:
    """Fails if the first attempt's error is blamed on the model, or another model is tried."""
    fake = ScriptedTransport(error("stop"))
    models = _llms(fake)
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False))
    with pytest.raises(error, match="^stop$"):
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert fake.models == ["openai/gpt-5-mini"]
    models.refresh_selection()
    assert "openai/gpt-5-mini" in {mi.name for mi in models.list_candidates()}


def _attempts_logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the warnings about failed requests."""
    return [r.getMessage() for r in caplog.records if (r.name, r.levelname) == ("emmykit.llm.failover", "WARNING")]


def test_every_failed_attempt_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if a call that another model answered leaves no trace of the failures, or the prompt is logged."""
    fake = ScriptedTransport(DOWN, DOWN)
    models = _llms(fake)
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False))
    assert models.send_prompt("a private question", "a private role", model="gpt-5-mini", temperature=0.0) == "ok"
    assert fake.models == ["openai/gpt-5-mini", "openai/gpt-6-luna", "openai/gpt-6-sol"]
    logged = _attempts_logged(caplog)
    assert len(logged) == 2
    for message, name in zip(logged, ["openai/gpt-5-mini", "openai/gpt-6-luna"]):
        assert name in message and "request rejected (down)" in message
    assert "private" not in caplog.text


def test_running_out_of_models_is_not_logged_as_a_models_failure(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if finding no other model blames the last one tried, or raises something else."""
    fake = ScriptedTransport(otherwise=DOWN)
    models = _llms(fake)
    models.apply_config(LLMConfig(**CONFIG, rate_throttle=False, model_filter="gpt-5-mini"))
    with pytest.raises(FailoverError) as excinfo:
        models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0)
    assert str(excinfo.value) == "No model answered: openai/gpt-5-mini: request rejected (down)"
    assert _attempts_logged(caplog) == ["openai/gpt-5-mini: request rejected (down)"]


def test_a_host_that_becomes_usable_during_a_call_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a call resolves the config's names again: the filtered id would then be ambiguous."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")

    def add_a_key(request: Request) -> RequestRejectedError:
        monkeypatch.setenv("MIRROR_API_KEY", "k")  # a second host now offers the filtered id
        return DOWN

    fake = ScriptedTransport(add_a_key)
    models = _llms(fake)
    models.apply_config(LLMConfig(**LENIENT, rate_throttle=False, hosts=["anthropic", "mirror"],
                                  model_filter="claude-sonnet-5-6"))
    with pytest.raises(FailoverError):
        models.send_prompt("hi", "sys", model="claude-sonnet-5-6", temperature=0.0)
    assert fake.models == ["anthropic/claude-sonnet-5-6"]
    with pytest.raises(AmbiguousModelError, match="mirror/claude-sonnet-5-6"):
        models.refresh_selection()


def test_failover_sends_a_local_model_with_its_own_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the second attempt tries the first model again, or lacks the local server's address or key."""
    fake = ScriptedTransport(DOWN)
    models = _llms(fake)
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    models.apply_config(LLMConfig(**STRICT, rate_throttle=False, local_endpoints=[replace(LLAMACPP, api_key="s3cret")]))
    assert models.send_prompt("hi", "sys", model="gpt-5-mini", temperature=0.0) == "ok"
    first, second = fake.requests
    assert first.host is not None and second.host is not None
    assert (first.model, first.host.id, first.api_key) == ("openai/gpt-5-mini", "openai", None)
    assert (second.model, second.host.api, second.api_key) == (
        "local:llamacpp/llama-local", "http://localhost:8080/v1", "s3cret")


@pytest.mark.parametrize("name", ["google/gemini-x", "gemini-x"])
def test_token_counting_uses_the_litellm_model_string(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Fails if LiteLLM is asked to count for a canonical name, which it does not know, or not at all."""
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    counted: list[str] = []

    def count(*, model: str, messages: list[dict[str, str]]) -> int:
        counted.append(model)
        return 7 + sum(len(message["content"]) for message in messages)

    _module(monkeypatch, token_counter=count)
    models = LLMs(catalogue=_google_catalogue())
    models.apply_config(LLMConfig(**LENIENT, hosts="google"))

    assert models._count_chat_tokens([{"role": "user", "content": "hi"}], name) == 9
    assert models.tokenize("hi", name) == 2
    assert set(counted) == {"gemini/gemini-x"}


def test_counting_for_a_local_model_uses_no_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a tokenizer that may be downloaded is used: offline, that stalls the local fallback."""
    def refuse(*args: object, **kwargs: object) -> Any:
        pytest.fail("a local count must not use a library")  # no `Exception`, so nothing swallows it

    fake = ScriptedTransport(tokens=refuse)
    models = _local_only(monkeypatch, fake, "Meta-Llama-3-8B")
    _module(monkeypatch, token_counter=refuse, get_num_tokens=refuse)
    monkeypatch.setitem(sys.modules, "tiktoken", types.SimpleNamespace(get_encoding=refuse, encoding_for_model=refuse))
    counted: list[int] = []
    monkeypatch.setattr(models, "_throttle_if_needed", lambda **kwargs: counted.append(kwargs["tokens_in"]) or (0.0, None))

    # Each word and each punctuation mark counts as one.
    assert models.tokenize("some text", model="local:vllm/Meta-Llama-3-8B") == 2
    assert models.tokenize("some text") == 2  # the selected model, which is the local one
    models.send_prompt("Hello, world!", "Be brief.", model="Meta-Llama-3-8B", temperature=0.0)
    assert counted == [7]
    assert len(fake.requests) == 1


@pytest.mark.parametrize(("spaces", "tokens"), [(1, 1), (5, 2), (8, 2)])
def test_a_text_without_words_or_marks_counts_a_token_for_every_four_characters(
    monkeypatch: pytest.MonkeyPatch, spaces: int, tokens: int
) -> None:
    """Fails if blank text counts as nothing, or a started group of four is not counted."""
    models = _local_only(monkeypatch, ScriptedTransport(), "Meta-Llama-3-8B")
    assert models.tokenize(" " * spaces, model="local:vllm/Meta-Llama-3-8B") == tokens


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


# --- observed speed ----------------------------------------------------------

MINI  = "openai/gpt-5-mini"   # the cheapest of the sample's OpenAI models
LUNA  = "openai/gpt-6-luna"
SOL   = "openai/gpt-6-sol"    # the dearest


def _measured(path: Path, **tokens_per_second: int) -> Path:
    """Write a rate log in which each model has replied once, at so many tokens a second.

    The names of the arguments are `mini`, `luna`, `sol` and `local`. Each reply took 2 s.
    """
    names = {"mini": MINI, "luna": LUNA, "sol": SOL, "local": LOCAL}
    return measured_speeds(path, {names[model]: rate for model, rate in tokens_per_second.items()})


def _chosen(path: Path, **config: Any) -> tuple[str, list[str]]:
    """Apply a config that reads the rate log at `path`; return the choice and the candidates in order."""
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_db_path=path, **config))
    return models.model, [mi.name for mi in models.list_candidates()]


@pytest.mark.parametrize(("speeds", "fastest"), [({"mini": 50, "luna": 80}, LUNA), ({"sol": 50}, SOL)],
                         ids=["the faster of two", "the only measured one"])
def test_the_fastest_model_is_the_one_observed_to_be(tmp_path: Path, speeds: dict[str, int], fastest: str) -> None:
    """Fails if the rate log is not read, so that the cheapest model is taken for the fastest."""
    log = _measured(tmp_path / "rate.db", **speeds)
    assert _chosen(log, selection_strategy="fastest")[0] == fastest


@pytest.mark.parametrize("config", [{}, {"weight_code_skill": 1.0, "model_scores": {LUNA: 0.9, SOL: 0.5}}],
                         ids=["cheapest", "weighing skill"])
def test_speeds_do_not_matter_unless_asked_for(tmp_path: Path, config: dict[str, Any]) -> None:
    """Fails if what a program ran before changes the model, or the order of those that would stand in."""
    log = _measured(tmp_path / "rate.db", sol=900, luna=10)
    measured = _llms()
    measured.apply_config(LLMConfig(**CONFIG, rate_db_path=log, **config))
    assert measured.model_info[SOL]["speed"] == 900.0  # or the test would show nothing

    assert _chosen(log, **config) == _chosen(tmp_path / "none.db", **config)


@pytest.mark.parametrize("floor", [60.0, 80.0], ids=["below the speed", "exactly the speed"])
def test_a_floor_keeps_only_models_known_to_reach_it(tmp_path: Path, floor: float) -> None:
    """Fails if a slower model stays, one of unknown speed does, or one that just reaches the floor is left out."""
    log = _measured(tmp_path / "rate.db", mini=50, luna=80)
    assert _chosen(log, speed_floor=floor) == (LUNA, [LUNA])


def test_a_floor_of_zero_is_no_floor(tmp_path: Path) -> None:
    """Fails if it leaves out the models that have no speed yet, so that the one measured model is chosen."""
    log = _measured(tmp_path / "rate.db", sol=50)
    assert _chosen(log, speed_floor=0.0) == _chosen(log) == (MINI, [SOL, LUNA, MINI])  # in catalogue order
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_db_path=log, speed_floor=0.0))
    assert models.describe_selection()["strategy"] == "cheapest"


def test_a_floor_of_zero_does_not_count_against_an_unknown_speed(tmp_path: Path) -> None:
    """Fails if an unmeasured model is penalised a second time, as below a floor.

    With weight_speed=0.6 the cheapest scores its price share, 0.05, plus 0.6, and the dearest, which is the only
    measured one, 1.0. A second 0.6 for the cheapest would turn that round.
    """
    log = _measured(tmp_path / "rate.db", sol=50)
    assert _chosen(log, speed_floor=0.0, weight_speed=0.6)[0] == MINI


def test_a_floor_that_no_measured_model_reaches_leaves_every_candidate(tmp_path: Path) -> None:
    """Fails if nothing is left to choose, or only the models that were measured, or only those that were not."""
    log = _measured(tmp_path / "rate.db", mini=50, luna=80)
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_db_path=log, speed_floor=81.0))
    assert {mi.name: mi.speed for mi in models.list_candidates()} == {
        MINI: 50.0, LUNA: 80.0, SOL: None}


def test_a_speed_is_shown_with_its_source(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fails if one of the three views lacks it, an unknown one gets a number, or the file is read per model."""
    reads: list[Path] = []
    speeds = RateLog.speeds

    def counted(log: RateLog) -> dict[str, float]:
        reads.append(log.path)
        return speeds(log)

    monkeypatch.setattr(RateLog, "speeds", counted)
    log = _measured(tmp_path / "rate.db", mini=50)
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_db_path=log))
    expected = {MINI: (50.0, "observed"), LUNA: (None, "none")}

    info = {name: (models.model_info[name]["speed"], models.model_info[name]["speed_source"]) for name in expected}
    candidates = {mi.name: (mi.speed, mi.speed_source) for mi in models.list_candidates() if mi.name in expected}
    described = {entry["name"]: (entry["speed"], entry["speed_source"])
                 for entry in models.describe_selection()["considered"] if entry["name"] in expected}

    assert info == candidates == described == expected
    assert reads == [log]
    models.refresh_selection()
    assert reads == [log, log]


def test_no_speed_is_known_if_throttling_is_off(tmp_path: Path) -> None:
    """Fails if the file is read although the setting says to leave it alone."""
    log = _measured(tmp_path / "rate.db", luna=80)
    models = _llms()
    models.apply_config(LLMConfig(**CONFIG, rate_db_path=log, rate_throttle=False, selection_strategy="fastest"))
    assert models.model == MINI
    assert (models.model_info[LUNA]["speed"], models.model_info[LUNA]["speed_source"]) == (None, "none")


def test_a_local_servers_model_has_its_speed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fails if only the models of remote hosts are measured."""
    models = _llms()
    monkeypatch.setattr(models, "_http_get_json", _serving("llama-local"))
    log = _measured(tmp_path / "rate.db", local=30)
    models.apply_config(LLMConfig(**LENIENT, local_endpoints=[LLAMACPP], rate_db_path=log))
    assert (models.model_info[LOCAL]["speed"], models.model_info[LOCAL]["speed_source"]) == (30.0, "observed")


def test_a_late_server_has_its_speed_and_limits(late: Callable[..., Any], tmp_path: Path) -> None:
    """Fails if a model that is loaded during a call is taken for one that nothing is known of."""
    log = _measured(tmp_path / "rate.db", local=30)
    models, _ = late("llama-local", rate_throttle=True, rate_db_path=log,
                     rate_limits={"local:llamacpp": RateLimits(rpm=30)})
    assert LOCAL not in models.model_info
    assert models.complete("hi").model == LOCAL
    entry = models.model_info[LOCAL]
    assert (entry["speed"], entry["speed_source"]) == (30.0, "observed")
    assert (entry["rate_limit"]["rpm"], entry["rate_limit"]["source"]) == (30, "config")


def test_a_call_is_measured(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fails if a reply's time is not recorded, or includes the wait for the rate limits.

    The model takes one request a minute, so the second one waits 10 s and then takes 4 s.
    """
    now = [1_000_000.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    def answer(request: Request) -> Reply:
        now[0] += 4.0
        return Reply("x", "stop", 12, 200)

    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", sleep)
    models = _llms(ScriptedTransport("short", otherwise=answer))
    models.apply_config(LLMConfig(**CONFIG, rate_db_path=tmp_path / "rate.db", rate_limits={MINI: RateLimits(rpm=1)}))
    models.complete("hi", model=MINI)
    now[0] += 50.0
    models.complete("hi", model=MINI)
    assert slept == [pytest.approx(10.0)]

    models.refresh_selection()

    assert models.model_info[MINI]["speed"] == pytest.approx(50.0)
