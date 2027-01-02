"""`LLMs.complete()`: who is asked, with what, and what the caller learns of it.

Transports answer by script, and nothing but 127.0.0.1 can be reached. In the
sample catalogue the prices, in USD per million tokens in and out, are 0.25 and 1
for gpt-5-mini, 0.5 and 2 for gpt-6-luna, and 5 and 20 for gpt-6-sol.
"""

from __future__ import annotations

import logging
import re
import socket
import sqlite3
import sys
import time
import types
from collections.abc import Callable, Sequence
from contextlib import closing, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from emmykit import llm
from emmykit.llm import (
    Completion,
    LLMConfig,
    LLMs,
    LocalEndpoint,
    ModelInfo,
    NotClearedError,
    SelectionContext,
)
from emmykit.llm.catalogue import Catalogue, HostInfo, PriceTier
from emmykit.llm.failover import Cooldowns, FailoverError, NotReadyError
from emmykit.llm.litellm_transport import LiteLLMTransport
from emmykit.llm.local_transport import LocalTransport
from emmykit.llm.rate_limits import AppliedLimits, RateLimits
from emmykit.llm.rate_log import RateLog
from emmykit.llm.transport import (
    AccountError,
    ContextTooLongError,
    ModelUnavailableError,
    RateLimitedError,
    Reply,
    Request,
    RequestRejectedError,
    TransientError,
    TransportError,
)
from tests._helpers import clear_llm_settings, unconfigured_logging
from tests._llm_fakes import (
    OPENAI_LIMITS,
    Outcome,
    ScriptedTransport,
    measured_speeds,
)
from tests._llm_samples import sample_catalogue, sample_scores
from tests._llm_server import Answer, reply, serve

MINI = "openai/gpt-5-mini"
LUNA = "openai/gpt-6-luna"
SOL = "openai/gpt-6-sol"
SONNET = "anthropic/claude-sonnet-5-6"
HAIKU = "anthropic/claude-haiku-5-5"
SMALL = "mistral/mistral-small-2603"

KEY = "sk-live-4f9a7c2e81d3"
PROMPT = "Where did the lost mooring drift?"
SYSTEM = "You are a discreet oceanographer."


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake three keys and an internet connection; allow connections to 127.0.0.1."""
    connect = socket.socket.connect

    def local_only(self: socket.socket, address: Any) -> None:
        if address[0] != "127.0.0.1":
            raise OSError("tests must not touch the network")
        connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)
    monkeypatch.setattr(llm, "is_internet_available", lambda *a, **k: True)
    clear_llm_settings(monkeypatch)
    for host in ("OPENAI", "ANTHROPIC", "MISTRAL"):
        monkeypatch.setenv(f"{host}_API_KEY", KEY)
    # Without this, importing LiteLLM downloads a price list.
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")


@pytest.fixture
def naps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace every wait; return the list of their lengths."""
    waits: list[float] = []
    monkeypatch.setattr(time, "sleep", waits.append)
    return waits


def applied(
    transport: ScriptedTransport | None,
    *,
    catalogue: Catalogue | None = None,
    hosts: Sequence[str] = ("openai",),
    strategies: dict[str, Any] | None = None,
    **config: Any,
) -> LLMs:
    """Make an ``LLMs`` with a config applied.

    Args:
        transport: What to send with; ``None`` for the real transports.
        catalogue: The models; by default the sample's.
        hosts: The hosts to use.
        strategies: Strategies to register first.
        **config: More settings. Strict mode and the throttle are off by default.

    Returns:
        The object. Its scores are the sample's.
    """
    models = LLMs(
        catalogue=catalogue or sample_catalogue(),
        scores=sample_scores(),
        transports=None if transport is None else [transport],
    )
    for name, strategy in (strategies or {}).items():
        models.register_strategy(name, strategy)
    settings: dict[str, Any] = {
        "availability_probe": False,
        "only_cleared_models": False,
        "rate_throttle": False,
        "assumed_prompt_tokens": 10,
        "assumed_output_tokens": 10,
    }
    models.apply_config(LLMConfig(hosts=hosts, **{**settings, **config}))
    return models


def changed(**rows: dict[str, Any]) -> Catalogue:
    """Change rows of OpenAI's models in the sample.

    Args:
        **rows: ``mini``, ``luna`` or ``sol`` -> the fields to change.

    Returns:
        The new catalogue.
    """
    names = {"mini": MINI, "luna": LUNA, "sol": SOL}
    whole = sample_catalogue()
    new = [replace(whole.entries[names[key]], **facts) for key, facts in rows.items()]
    return whole.extended([], new)


def _throttled(log: Path) -> list[tuple[str, int, int]]:
    """Read the rate log.

    Args:
        log: The database file.

    Returns:
        The provider and the tokens in and out of each request, in order.
    """
    return _query(log, "SELECT provider, tokens_in, tokens_out FROM requests")


def _reserved(log: Path) -> list[tuple[str, int, int]]:
    """Read which models take up room in the rate log.

    Args:
        log: The database file.

    Returns:
        The model and the tokens in and out of each request, in order.
    """
    return _query(log, "SELECT name, tokens_in, tokens_out FROM requests")


def _query(log: Path, query: str) -> list[Any]:
    """Read from the rate log.

    Args:
        log: The database file.
        query: What to read, of one table.

    Returns:
        The rows, in the order they were written.
    """
    with closing(sqlite3.connect(log)) as connection:
        return connection.execute(f"{query} ORDER BY rowid").fetchall()


# ---- the result ----


def _mini_dear_when_long() -> Catalogue:
    """Return the sample with a gpt-5-mini that costs ten times as much beyond 1,000 tokens."""
    whole = sample_catalogue()
    tier = PriceTier(1_000, 2.5e-6, 10e-6)
    return whole.extended([], [replace(whole.entries[MINI], price_tiers=(tier,))])


@pytest.mark.parametrize(("tokens_in", "cost"), [(1000, 0.00075), (2000, 0.01)])
def test_the_cost_of_a_long_prompt_is_at_its_own_price(
    tokens_in: int, cost: float
) -> None:
    """Fails if a long prompt is reported at the price of a short one.

    2,000 tokens at $2.50 a million are $0.005, and 500 at $10 are $0.005.
    """
    fake = ScriptedTransport(Reply("x", "stop", tokens_in=tokens_in, tokens_out=500))
    models = applied(fake, catalogue=_mini_dear_when_long(), candidate_models=[MINI])
    assert models.complete(PROMPT).cost == pytest.approx(cost)


@pytest.mark.parametrize(("assumed", "chosen"), [(1000, MINI), (2000, LUNA)])
def test_the_cheapest_model_is_the_cheapest_for_that_length(
    assumed: int, chosen: str
) -> None:
    """Fails if a model is picked for a price that the expected prompt does not get.

    gpt-6-luna costs $0.50 and $2.00 a million at any length.
    """
    models = applied(
        ScriptedTransport(),
        catalogue=_mini_dear_when_long(),
        candidate_models=[MINI, LUNA],
        assumed_prompt_tokens=assumed,
    )
    assert models.alternative_model(strategy="cheapest").name == chosen


@pytest.mark.parametrize("unpriced", [[], ["openai/gpt-free"]])
def test_a_cost_limit_counts_the_price_of_a_long_prompt(unpriced: list[str]) -> None:
    """Fails if a model passes max_estimated_cost at a price it will not have.

    For 2,000 tokens in and 10 out it costs $0.0051, and $0.00051 at the base price.
    A model without a price is costed as the dearest one, so it does not pass either.
    """
    with pytest.raises(RuntimeError, match=r"Cheapest is .* at ~\$0\.0051 "):
        applied(
            ScriptedTransport(),
            catalogue=_mini_dear_when_long(),
            candidate_models=[MINI, *unpriced],
            allow_unknown_price=True,
            assumed_prompt_tokens=2000,
            max_estimated_cost=0.001,
        )


def test_complete_reports_who_answered_and_what_it_cost() -> None:
    """Fails if the tokens are priced per thousand or swapped, or a fact is lost.

    1,000 tokens at $0.25 a million are $0.00025, and 500 at $1.00 are $0.0005.
    """
    answer = Reply("In the gyre.", "stop", tokens_in=1000, tokens_out=500)
    done = applied(ScriptedTransport(answer)).complete(PROMPT)

    assert done.cost == pytest.approx(0.00075)
    assert (done.text, done.finish_reason) == ("In the gyre.", "stop")
    assert (done.model, done.host) == (MINI, "openai")
    assert (done.tokens_in, done.tokens_out) == (1000, 500)
    assert [(made.model, made.outcome) for made in done.attempts] == [(MINI, "ok")]


@pytest.mark.parametrize(
    ("facts", "tokens"),
    [
        ({"price_input": None}, (1000, 500)),
        ({"price_output": None}, (1000, 500)),
        ({"price_output": 0.0}, (1000, 500)),  # as everywhere: a zero is unknown
        ({}, (None, 500)),
        ({}, (1000, None)),
    ],
)
def test_an_unknown_price_or_count_gives_no_cost(
    facts: dict[str, Any], tokens: tuple[int | None, int | None]
) -> None:
    """Fails if what is not known is taken for nothing, so that the cost is too low."""
    answer = Reply("x", tokens_in=tokens[0], tokens_out=tokens[1])
    models = applied(ScriptedTransport(answer), catalogue=changed(mini=facts))
    assert models.complete(PROMPT, model=MINI).cost is None


def test_a_reply_without_tokens_costs_its_prompt() -> None:
    """Fails if a count of zero is taken for an unknown one."""
    answer = Reply("", "length", tokens_in=2000, tokens_out=0)
    done = applied(ScriptedTransport(answer)).complete(PROMPT)
    assert done.cost == pytest.approx(0.0005)


def test_a_local_model_costs_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a server that states no counts makes the cost unknown."""
    fake = ScriptedTransport("x")
    models = LLMs(catalogue=sample_catalogue(), transports=[fake])
    served = {"data": [{"id": "llama-local"}]}
    monkeypatch.setattr(models, "_http_get_json", lambda *a, **k: served)
    box = LocalEndpoint(name="box", base_url="http://localhost:1", models={})
    models.apply_config(
        LLMConfig(only_cleared_models=False, local_endpoints=[box], hosts=[])
    )
    done = models.complete(PROMPT)
    assert (done.model, done.host) == ("local:box/llama-local", "local:box")
    assert done.cost == 0.0


def test_an_empty_reply_is_returned_with_its_reason() -> None:
    """Fails if a reply without text is an error, or another model is asked."""
    fake = ScriptedTransport(Reply("", "length", 30, 1000))
    done = applied(fake).complete(PROMPT)
    assert (done.text, done.finish_reason) == ("", "length")
    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    ("text", "said", "unsaid"),
    [
        ("", "empty", "cut off"),
        (" \n", "empty", "cut off"),
        ("In the g", "cut off", "empty"),
    ],
)
def test_an_answer_that_hit_its_limit_says_so(
    caplog: pytest.LogCaptureFixture, text: str, said: str, unsaid: str
) -> None:
    """Fails if a loop writes empty or half answers without a word about the reason.

    The prompt leaves gpt-5-mini 100 of the 500 tokens that were asked for.
    """
    fake = ScriptedTransport(
        RequestRejectedError("no"), Reply(text, "length"), tokens=900
    )
    models = applied(fake, catalogue=changed(mini={"context": 1000}))
    assert models.send_prompt(PROMPT, SYSTEM, LUNA, 0.0, 500) == text
    [line] = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "max_tokens=100" in record.getMessage()
    ]
    assert MINI in line and said in line and unsaid not in line
    assert "raise max_tokens" in line
    assert "In the g" not in caplog.text


@pytest.mark.parametrize("reason", ["stop", None, "tool_calls"])
def test_an_answer_that_ended_by_itself_is_no_cause_for_a_warning(
    caplog: pytest.LogCaptureFixture, reason: str | None
) -> None:
    """Fails if every answer, or every empty one, is reported as cut off."""
    applied(ScriptedTransport(Reply("", reason))).complete(PROMPT)
    assert caplog.messages == []


def test_a_completion_does_not_show_its_text() -> None:
    """Fails if printing or logging the result shows what the model said."""
    done = applied(ScriptedTransport("In the gyre.")).complete(PROMPT)
    assert "gyre" not in repr(done)


def test_the_time_covers_the_whole_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a wait or a failed request is left out: 1 s, 7 s of waiting, 5 s."""
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda s: now.__setitem__(0, now[0] + s))

    def after(seconds: float, outcome: Outcome) -> Outcome:
        def answer(request: Request) -> Outcome:
            now[0] += seconds
            return outcome

        return answer

    busy = RateLimitedError("slow down", retry_after=7.0)
    models = applied(ScriptedTransport(after(1, busy), after(5, "x")))
    assert models.complete(PROMPT).seconds == pytest.approx(13.0)


# ---- what is sent ----


def test_send_prompt_returns_the_text_of_complete() -> None:
    """Fails if the two send different requests, or ``send_prompt`` drops an argument."""
    fake = ScriptedTransport(otherwise="In the gyre.")
    models = applied(fake)
    given = (PROMPT, SYSTEM, LUNA, 0.7, 55)
    assert models.send_prompt(*given) == "In the gyre."
    assert models.complete(*given).text == "In the gyre."
    assert fake.requests[0] == fake.requests[1]
    [request, _] = fake.requests
    assert (request.model, request.temperature, request.max_tokens) == (LUNA, 0.7, 55)
    assert request.messages == (
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": PROMPT},
    )


def test_what_is_not_given_comes_from_the_config() -> None:
    """Fails if a default is fixed in the code, or an empty system message is sent."""
    fake = ScriptedTransport()
    models = applied(fake, default_temperature=0.3, max_tokens=77, request_timeout=42.0)
    models.complete(PROMPT)
    [request] = fake.requests
    assert request.model == models.model == MINI
    assert (request.temperature, request.max_tokens) == (0.3, 77)
    assert request.timeout == 42.0
    assert request.messages == ({"role": "user", "content": PROMPT},)


@pytest.mark.parametrize(
    ("setting", "model", "max_tokens", "timeout"),
    [
        (None, MINI, 1000, 160.0),
        (None, MINI, 50, 65.0),
        (None, SOL, 5400, 600.0),
        (None, SOL, 50_000, 600.0),
        (None, "bedrock/some-model", 1000, 160.0),
        (None, "local:box/a", 50, 600.0),
        (7.5, MINI, 1000, 7.5),
        (7.5, "local:box/a", 1000, 7.5),
        (900.0, MINI, 50, 900.0),
    ],
)
def test_the_time_for_an_answer_goes_by_its_length(
    two_local: dict[str, Any],
    setting: float | None,
    model: str,
    max_tokens: int,
    timeout: float,
) -> None:
    """Fails if a provider that hangs costs ten minutes, or a slow local model fails.

    A remote model has 60 s, and 0.1 s for each token. A number is used as it is.
    """
    fake = ScriptedTransport()
    models = applied(fake, **two_local, request_timeout=setting)
    models.complete(PROMPT, model=model, max_tokens=max_tokens)
    assert [request.timeout for request in fake.requests] == [timeout]


def test_the_time_for_an_answer_goes_by_what_is_asked_of_each_model() -> None:
    """Fails if a reply that was cut to a model's room still gets the time of a long one."""
    fake = ScriptedTransport(ContextTooLongError("too much"), tokens=900)
    rows = changed(mini={"context": 1000}, luna={"max_output": 300})
    applied(fake, catalogue=rows).complete(PROMPT, max_tokens=500)
    assert [request.timeout for request in fake.requests] == [70.0, 90.0]


def test_a_temperature_of_zero_is_a_temperature() -> None:
    """Fails if 0.0 is taken for "not given"."""
    fake = ScriptedTransport()
    applied(fake, default_temperature=0.9).complete(PROMPT, temperature=0.0)
    assert fake.requests[0].temperature == 0.0


@pytest.mark.parametrize("strict", [True, False])
def test_only_strict_mode_asks_for_the_hosts_own_address(strict: bool) -> None:
    """Fails if a strict request may be redirected, or a lenient one may not."""
    fake = ScriptedTransport()
    applied(fake, only_cleared_models=strict).complete(PROMPT)
    assert [request.pin_address for request in fake.requests] == [strict]


class Picky(ScriptedTransport):
    """A transport for one host only."""

    def __init__(self, host: str, outcome: Outcome) -> None:
        """Name the host.

        Args:
            host: Its id.
            outcome: What comes of every request.
        """
        super().__init__(otherwise=outcome)
        self.host = host

    def handles(self, host: HostInfo | None) -> bool:
        """Say whether it is the one.

        Args:
            host: The host.

        Returns:
            Whether its id matches.
        """
        return host is not None and host.id == self.host


def _with_transports(*transports: ScriptedTransport) -> LLMs:
    """Make an ``LLMs`` for OpenAI and Mistral with several transports.

    Args:
        *transports: The transports, in order.

    Returns:
        The object, with a config applied.
    """
    models = LLMs(catalogue=sample_catalogue(), transports=transports)
    config = LLMConfig(
        only_cleared_models=False, rate_throttle=False, hosts=["openai", "mistral"]
    )
    models.apply_config(config)
    return models


def test_the_first_transport_that_handles_the_host_is_used() -> None:
    """Fails if the first, or the last that fits, is taken whatever the host."""
    openai, mistral = Picky("openai", "first"), Picky("mistral", "second")
    models = _with_transports(openai, mistral, ScriptedTransport(otherwise="third"))
    assert models.complete(PROMPT, model=SMALL).text == "second"
    assert models.complete(PROMPT, model=MINI).text == "first"


def test_a_host_that_no_transport_handles_is_passed_over() -> None:
    """Fails if a gap in the caller's transports ends the call with an odd error."""
    done = _with_transports(Picky("mistral", "x")).complete(PROMPT, model=MINI)
    assert done.attempts[0].outcome == "request rejected"
    assert "openai" in done.attempts[0].detail
    assert done.host == "mistral"


def test_nothing_to_send_to_says_what_to_call() -> None:
    """Fails if a missing config surfaces as an odd error from deep inside."""
    models = LLMs(catalogue=sample_catalogue(), transports=[ScriptedTransport()])
    with pytest.raises(RuntimeError, match=r"apply_config\(\)"):
        models.complete(PROMPT)


@pytest.mark.parametrize("prompt", [None, "", "  \n", 5])
def test_a_prompt_must_hold_something(prompt: Any) -> None:
    """Fails if a request without a question is sent and paid for."""
    fake = ScriptedTransport()
    with pytest.raises(ValueError, match="prompt must"):
        applied(fake).complete(prompt)
    assert fake.requests == []


# ---- room for the prompt and the reply ----


@pytest.mark.parametrize(
    ("facts", "tokens", "words"),
    [
        ({"max_input": 100, "context": 1000}, 101, "100 token input limit"),
        ({"max_input": None, "context": 1000}, 1000, "fully occupies the 1000 token"),
    ],
)
def test_a_prompt_over_the_input_limit_is_a_value_error(
    facts: dict[str, Any], tokens: int, words: str
) -> None:
    """Fails if a limit is ignored or off by one, or another model is asked instead."""
    fake = ScriptedTransport(tokens=tokens)
    models = applied(fake, catalogue=changed(mini=facts))
    with pytest.raises(ValueError, match=words) as caught:
        models.complete(PROMPT, model=MINI)
    assert str(tokens) in str(caught.value) and PROMPT not in str(caught.value)
    assert fake.requests == []


@pytest.mark.parametrize(
    ("facts", "tokens", "sent"),
    [
        ({"max_input": 100, "context": 1000}, 100, 500),
        ({"max_input": None, "context": 1000}, 999, 1),
        ({"context": None, "max_output": None}, 10**7, 500),  # nothing is known
    ],
)
def test_a_prompt_that_just_fits_is_sent(
    facts: dict[str, Any], tokens: int, sent: int
) -> None:
    """Fails if a limit is off by one the other way, or an unknown one counts as zero."""
    fake = ScriptedTransport(tokens=tokens)
    models = applied(fake, catalogue=changed(mini=facts))
    models.complete(PROMPT, model=MINI, max_tokens=500)
    assert [request.max_tokens for request in fake.requests] == [sent]


@pytest.mark.parametrize("facts", [{"context": 100}, {"max_input": 100}])
def test_a_failover_model_that_is_too_small_is_skipped(facts: dict[str, Any]) -> None:
    """Fails if it is asked in vain, ends the call, or uses up a place.

    gpt-6-luna is next by price. There are two places.
    """
    fake = ScriptedTransport(RequestRejectedError("no"), tokens=150)
    models = applied(fake, catalogue=changed(luna=facts), max_failover_candidates=2)
    done = models.complete(PROMPT)
    assert fake.models == [MINI, SOL]
    assert [made.model for made in done.attempts] == [MINI, SOL]


def test_max_tokens_is_cut_for_each_model_on_its_own() -> None:
    """Fails if the cut made for one model is kept for the next.

    The prompt takes 900 of gpt-5-mini's 1,000 tokens; gpt-6-luna answers with
    300 at most; gpt-6-sol has room for everything.
    """
    fake = ScriptedTransport(
        RequestRejectedError("no"), RequestRejectedError("no"), tokens=900
    )
    rows = changed(mini={"context": 1000}, luna={"max_output": 300})
    applied(fake, catalogue=rows).complete(PROMPT, max_tokens=500)
    sent = [(request.model, request.max_tokens) for request in fake.requests]
    assert sent == [(MINI, 100), (LUNA, 300), (SOL, 500)]


def test_a_cut_is_reported_once_for_each_model(
    naps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if every retry repeats the warning, or the next model's cut goes untold.

    gpt-5-mini is asked three times. The prompt leaves it 100 tokens.
    """
    fake = ScriptedTransport(*[TransientError("busy")] * 3, tokens=900)
    rows = changed(mini={"context": 1000}, luna={"max_output": 300})
    models = applied(fake, catalogue=rows)
    models._cooldowns = Cooldowns(lambda: 0.0)
    models.complete(PROMPT, max_tokens=500)
    assert fake.models == [MINI, MINI, MINI, LUNA]
    assert [line for line in caplog.messages if "max_tokens" in line] == [
        f"Clamped max_tokens from 500 to 100 to fit {MINI}",
        f"Clamped max_tokens from 500 to 300 to fit {LUNA}",
    ]


# ---- failover ----


def by_name(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
    """Pick the last name: a strategy no built-in one agrees with.

    Args:
        cands: The candidates.
        ctx: Ignored.

    Returns:
        The winner.
    """
    return max(cands, key=lambda mi: mi.name)


@pytest.mark.parametrize(
    ("strategy", "hosts", "model", "asked"),
    [
        # Skills 0.875 twice (the cheaper first), 0.5 twice, 0.25 and 0.0. The
        # models without a skill come after these six.
        (
            "code_skill_then_price",
            ("openai", "anthropic", "mistral"),
            None,
            [
                SONNET,
                SOL,
                "mistral/zai-glm-5-4",
                "mistral/mistral-large-4",
                LUNA,
                HAIKU,
            ],
        ),
        ("by_name", ("openai",), None, [SOL, LUNA, MINI]),
        ("by_name", ("openai",), "gpt-6-luna", [LUNA, SOL, MINI]),
    ],
)
def test_failover_follows_the_strategy(
    strategy: str, hosts: Sequence[str], model: str | None, asked: list[str]
) -> None:
    """Fails if failover goes by price, or the requested model is not the first."""
    fake = ScriptedTransport(otherwise=RequestRejectedError("no"))
    models = applied(
        fake,
        hosts=hosts,
        strategies={"by_name": by_name},
        selection_strategy=strategy,
    )
    with pytest.raises(FailoverError):
        models.complete(PROMPT, model=model)
    assert fake.models == asked


def _stranger(cands: Sequence[ModelInfo], ctx: SelectionContext) -> Any:
    """Return a model that is not a candidate, once the first one is gone."""
    first = by_name(cands, ctx)
    return first if first.name == SOL else replace(first, name="openai/gpt-nope")


def _nothing(cands: Sequence[ModelInfo], ctx: SelectionContext) -> Any:
    """Return nothing, once the first one is gone."""
    first = by_name(cands, ctx)
    return first if first.name == SOL else None


def _broken(cands: Sequence[ModelInfo], ctx: SelectionContext) -> Any:
    """Find nothing to choose from, once the first one is gone."""
    return next(iter([mi for mi in cands if mi.name == SOL]))


@pytest.mark.parametrize("strategy", [_stranger, _nothing, _broken])
def test_a_strategy_that_leaves_the_pool_ends_the_ranking(strategy: Any) -> None:
    """Fails if a model that was never a candidate is asked, or the call never ends.

    What went wrong with the request must also still reach the caller.
    """
    fake = ScriptedTransport(otherwise=RequestRejectedError("no"))
    models = applied(fake, strategies={"odd": strategy}, selection_strategy="odd")
    with pytest.raises(FailoverError, match="request rejected"):
        models.complete(PROMPT)
    assert fake.models == [SOL]


def test_a_strategy_may_return_a_copy() -> None:
    """Fails if a winner is known by identity, so that a custom strategy stops short."""

    def copying(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
        return replace(by_name(cands, ctx), meta={"note": "picked"})

    fake = ScriptedTransport(otherwise=RequestRejectedError("no"))
    models = applied(fake, strategies={"copy": copying}, selection_strategy="copy")
    with pytest.raises(FailoverError):
        models.complete(PROMPT)
    assert fake.models == [SOL, LUNA, MINI]


def test_the_strategy_chooses_among_those_that_are_left() -> None:
    """Fails if a model that was asked is offered again and shifts the others' ranks."""
    offered: list[set[str]] = []

    def watching(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
        offered.append({mi.name for mi in cands})
        return by_name(cands, ctx)

    fake = ScriptedTransport(otherwise=RequestRejectedError("no"))
    models = applied(fake, strategies={"watch": watching}, selection_strategy="watch")
    offered.clear()
    with pytest.raises(FailoverError):
        models.complete(PROMPT, model=LUNA)
    assert offered == [{MINI, SOL}, {MINI}]


def test_the_error_says_which_model_is_usable_first(naps: list[float]) -> None:
    """Fails if the models that are cooling down are not told apart.

    One asks for a pause of 40 s, and the two others for one of no stated length, which
    counts as 60 s.
    """
    no = RateLimitedError("no")
    soon = RateLimitedError("too fast", retry_after=40.0)
    models = applied(
        ScriptedTransport(no, soon, no), rate_retry_max_wait=29, retries_per_model=0
    )
    with pytest.raises(FailoverError):
        models.complete(PROMPT)
    with pytest.raises(
        FailoverError, match=f"left alone: {LUNA} for .*too fast.*{MINI}"
    ):
        models.complete(PROMPT)


def _passed_over(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the warnings that another model is asked instead.

    Args:
        caplog: What was logged.

    Returns:
        Their text, in order.
    """
    return [
        record.getMessage()
        for record in caplog.records
        if "instead" in record.getMessage() and record.levelno == logging.WARNING
    ]


@pytest.mark.parametrize(
    ("error", "period", "stand_in"),
    [
        (ModelUnavailableError("gone"), "for the rest of this session", LUNA),
        # 30 s and 600 s, of which 11.5 s are over.
        (TransientError("late", timed_out=True), "for the next 19 s", LUNA),
        (AccountError("bad key"), "for the next 589 s", SMALL),
    ],
)
def test_a_model_that_is_passed_over_is_named(
    naps: list[float],
    caplog: pytest.LogCaptureFixture,
    error: TransportError,
    period: str,
    stand_in: str,
) -> None:
    """Fails if another model answers in silence, or the warning is wrong or repeated.

    The stand-in is asked twice in the second call. In the first one the requested
    model was asked, so there is nothing to tell. The strategy picks by name.
    """
    now = [1000.0]
    fake = ScriptedTransport(error, "ok", TransientError("busy"), "ok")
    order = {LUNA: 0, SMALL: 1}
    models = applied(
        fake,
        hosts=("openai", "mistral"),
        strategies={
            "fixed": lambda cands, ctx: min(cands, key=lambda m: order.get(m.name, 2))
        },
        selection_strategy="fixed",
    )
    models._cooldowns = Cooldowns(lambda: now[0])
    models.complete(PROMPT, model=MINI)
    assert _passed_over(caplog) == []

    now[0] += 11.5
    assert models.complete(PROMPT, model=MINI).model == stand_in
    assert fake.models.count(MINI) == 1
    assert fake.models[2:] == [stand_in, stand_in]
    assert _passed_over(caplog) == [
        (
            f"Model {MINI} is left alone {period}, because it or its host failed; "
            f"asking {stand_in} instead"
        )
    ]


def test_a_passed_over_model_without_a_stand_in_is_told_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if a warning promises another model when none can be asked."""
    fake = ScriptedTransport(otherwise=ModelUnavailableError("gone"))
    models = applied(fake)
    with pytest.raises(FailoverError):
        models.complete(PROMPT)
    with pytest.raises(FailoverError, match="for the rest of this session"):
        models.complete(PROMPT)
    assert len(fake.requests) == 3
    assert _passed_over(caplog) == []


def test_a_config_that_leaves_no_other_model_says_why(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if there is no failover and nobody learns that the price limit is why.

    For 10 tokens in and out, gpt-5-mini costs $0.0000125 and gpt-6-luna $0.000025.
    That gpt-6-luna is cooling down as well is not the reason.
    """
    fake = ScriptedTransport(otherwise=RequestRejectedError("no"))
    models = applied(fake, max_estimated_cost=0.00002)
    models._cooldowns.cool_model(LUNA, 60.0)
    with pytest.raises(FailoverError, match="request rejected"):
        models.complete(PROMPT)
    assert fake.models == [MINI]
    [reason] = [line for line in caplog.messages if "stand in" in line]
    assert reason.startswith(f"No other model can stand in for {MINI}: ")
    assert f"max_estimated_cost=2e-05. Cheapest is '{LUNA}'" in reason


@pytest.mark.parametrize(
    "setting", [{"model_filter": MINI}, {"candidate_models": [MINI]}]
)
@pytest.mark.parametrize("usable", [True, False])
def test_a_single_candidate_is_no_cause_for_a_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    setting: dict[str, Any],
    usable: bool,
) -> None:
    """Fails if the caller is told why no other model stands in, when there is none.

    It must make no difference that the only candidate stops being usable itself.
    """

    def fail(request: Request) -> Outcome:
        if not usable:
            monkeypatch.delenv("OPENAI_API_KEY")
        return RequestRejectedError("no")

    fake = ScriptedTransport(fail)
    with pytest.raises(FailoverError, match="request rejected"):
        applied(fake, **setting).complete(PROMPT)
    assert fake.models == [MINI]
    assert "stand in" not in caplog.text


def test_failing_models_are_not_blamed_on_the_config(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if the warning also comes when the others were asked, or were not needed."""
    fake = ScriptedTransport("ok", otherwise=RequestRejectedError("no"))
    models = applied(fake)
    models.complete(PROMPT)
    with pytest.raises(FailoverError):
        models.complete(PROMPT)
    assert fake.models == [MINI, MINI, LUNA, SOL]
    assert "stand in" not in caplog.text


def test_having_no_other_candidate_does_not_hide_the_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the caller is told of an empty pool, and not of what was tried.

    The only key is withdrawn during the request, so no other model is usable.
    """

    def fail(request: Request) -> Outcome:
        monkeypatch.delenv("OPENAI_API_KEY")
        return RequestRejectedError("no")

    with pytest.raises(FailoverError, match="request rejected") as caught:
        applied(ScriptedTransport(fail)).complete(PROMPT)
    assert [made.model for made in caught.value.attempts] == [MINI]
    [reason] = [line for line in caplog.messages if "stand in" in line]
    assert "provider_not_available" in reason


def test_the_number_of_models_is_limited_by_the_config() -> None:
    """Fails if ``max_failover_candidates`` is not passed on."""
    fake = ScriptedTransport(otherwise=RequestRejectedError("no"))
    with pytest.raises(FailoverError):
        applied(fake, max_failover_candidates=2).complete(PROMPT)
    assert fake.models == [MINI, LUNA]


@pytest.mark.parametrize(
    ("config", "waits", "asked"),
    [
        ({}, [7.0, 7.0], [MINI, MINI, MINI, LUNA]),
        ({"retries_per_model": 1}, [7.0], [MINI, MINI, LUNA]),
        ({"rate_retry_max_wait": 10}, [7.0], [MINI, MINI, LUNA]),
        ({"rate_retry_max_wait": 6}, [], [MINI, LUNA]),
    ],
)
def test_the_waits_are_limited_by_the_config(
    naps: list[float], config: dict[str, Any], waits: list[float], asked: list[str]
) -> None:
    """Fails if a setting is not passed on, or the default is not two retries."""
    busy = RateLimitedError("slow down", retry_after=7.0)

    def answer(request: Request) -> Outcome:
        return busy if request.model == MINI else "x"

    fake = ScriptedTransport(otherwise=answer)
    applied(fake, **config).complete(PROMPT)
    assert (naps, fake.models) == (waits, asked)


def test_a_bad_key_moves_to_another_provider_and_is_remembered() -> None:
    """Fails if the refused key is tried again, with another model or by the next call."""
    fake = ScriptedTransport(AccountError("bad key"))
    models = applied(fake, hosts=("openai", "mistral"))
    first = models.complete(PROMPT, model=MINI)
    second = models.complete(PROMPT, model=MINI)
    assert [made.outcome for made in first.attempts] == ["account refused", "ok"]
    assert first.host == second.host == "mistral"
    assert [made.outcome for made in second.attempts] == ["ok"]
    assert len(fake.requests) == 3


def test_every_failure_is_listed(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if a failure is missing, or the prompt or a key is told or logged."""
    caplog.set_level(logging.DEBUG)
    fake = ScriptedTransport(
        RequestRejectedError("odd"),
        ContextTooLongError("too much"),
        ModelUnavailableError("gone"),
    )
    with pytest.raises(FailoverError) as caught:
        applied(fake).complete(PROMPT, SYSTEM)
    assert [(a.model, a.outcome, a.detail) for a in caught.value.attempts] == [
        (MINI, "request rejected", "odd"),
        (LUNA, "prompt too long", "too much"),
        (SOL, "model unavailable", "gone"),
    ]
    for private in (PROMPT, SYSTEM, KEY):
        assert private not in str(caught.value)
        assert private not in caplog.text


def test_a_call_does_not_change_the_selection() -> None:
    """Fails if the model that stood in becomes the selected one."""
    fake = ScriptedTransport(RequestRejectedError("no"))
    models = applied(fake)
    before = (models.model, [mi.name for mi in models.list_candidates()])
    assert models.complete(PROMPT).model == LUNA
    assert (models.model, [mi.name for mi in models.list_candidates()]) == before


@pytest.mark.parametrize(
    ("error", "reason", "models_out"),
    [
        (ModelUnavailableError("gone"), "temporarily_unavailable(model)", {MINI}),
        (
            AccountError("bad key"),
            "temporarily_unavailable(provider)",
            {MINI, LUNA, SOL, "openai/gpt-free"},
        ),
    ],
)
def test_what_is_cooling_down_is_left_out_of_a_selection(
    error: TransportError, reason: str, models_out: set[str]
) -> None:
    """Fails if a failure is forgotten when a config is applied, or its reason is wrong."""
    models = applied(ScriptedTransport(error), hosts=("openai", "mistral"))
    models.complete(PROMPT, model=MINI)
    models.refresh_selection()
    _, reasons = models.alternative_model(strategy="cheapest", return_reasons=True)
    assert {name for name, why in reasons.items() if reason in why} == models_out
    assert not models_out & {mi.name for mi in models.list_candidates()}


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (RateLimitedError("slow", retry_after=99.0), "temporarily_unavailable(model)"),
        (ModelUnavailableError("gone"), "temporarily_unavailable(model)"),
        (AccountError("bad key"), "temporarily_unavailable(provider)"),
    ],
    ids=lambda value: getattr(value, "kind", ""),
)
def test_selecting_does_not_fail_while_every_model_rests(
    error: TransportError, reason: str
) -> None:
    """Fails if a program cannot apply a config until a rest is over.

    gpt-6-luna and gpt-6-sol are candidates, the first is cheaper, and both rest.
    """
    models = applied(
        ScriptedTransport(otherwise=error), candidate_models=[SOL, LUNA], max_tokens=5
    )
    with pytest.raises(FailoverError):
        models.complete(PROMPT)
    models.refresh_selection()
    assert models.model == LUNA
    assert [mi.name for mi in models.list_candidates()] == [SOL, LUNA]
    models.apply_config(replace(models.get_config(), candidate_models=[SOL]))
    assert models.model == SOL
    other, reasons = models.alternative_model(
        strategy="cheapest", candidate_models=[SOL, LUNA], return_reasons=True
    )
    assert other.name == LUNA
    assert reasons == {SOL: [reason], LUNA: [reason]}  # so a caller can still tell


def test_a_resting_model_is_selected_only_if_it_is_all_that_is_left() -> None:
    """Fails if other settings no longer rule a model out, or a usable one loses.

    For 10 tokens in and out, gpt-6-luna costs $0.000025 and gpt-6-sol $0.00025.
    """
    models = applied(ScriptedTransport(), candidate_models=[MINI, LUNA, SOL])
    models._cooldowns.cool_model(MINI, 60.0)
    assert models.alternative_model(strategy="cheapest").name == LUNA
    models._cooldowns.cool_model(LUNA, 60.0)
    assert models.alternative_model(strategy="cheapest").name == SOL
    # The price limit leaves out the only one that does not rest.
    capped = models.alternative_model(strategy="cheapest", max_estimated_cost=0.00003)
    assert capped.name == MINI


def test_a_pool_that_is_empty_for_good_still_says_why() -> None:
    """Fails if resting hides what rules every candidate out, or nothing is raised."""
    models = applied(ScriptedTransport(), candidate_models=[MINI, LUNA])
    models._cooldowns.cool_model(MINI, 60.0)
    with pytest.raises(RuntimeError, match="context_too_small.*temporarily") as caught:
        models.alternative_model(strategy="cheapest", min_context_tokens=10**8)
    assert caught.value.__context__ is None or caught.value.__suppress_context__


def test_a_model_left_out_while_cooling_can_stand_in_later() -> None:
    """Fails if failover offers only what was usable when the config was applied.

    A model that timed out is left alone for 30 s.
    """
    now = [1000.0]
    fake = ScriptedTransport(
        TransientError("busy", timed_out=True), "ok", RequestRejectedError("no")
    )
    models = applied(fake)
    models._cooldowns = Cooldowns(lambda: now[0])
    models.complete(PROMPT, model=MINI)
    models.refresh_selection()
    assert MINI not in {mi.name for mi in models.list_candidates()}

    now[0] += 31
    models.complete(PROMPT, model=LUNA)
    assert fake.models == [MINI, LUNA, LUNA, MINI]


def test_the_candidates_are_prepared_once_and_only_when_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a call that needs no failover, or each next model, costs a whole pool."""
    fake = ScriptedTransport("x", otherwise=RequestRejectedError("no"))
    models = applied(fake)
    built: list[str] = []
    build = models._build_model_info

    def counting(name: str, cfg: LLMConfig) -> ModelInfo:
        built.append(name)
        return build(name, cfg)

    monkeypatch.setattr(models, "_build_model_info", counting)
    models.complete(PROMPT)
    assert built == []
    with pytest.raises(FailoverError):
        models.complete(PROMPT)
    assert sorted(built) == sorted({MINI, LUNA, SOL, "openai/gpt-free"})


def test_a_model_outside_the_catalogue_is_sent_as_given(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if facts are made up for it, or no other model stands in for it."""
    fake = ScriptedTransport(RequestRejectedError("no"))
    done = applied(fake).complete(PROMPT, model="bedrock/some-model")
    assert (done.model, fake.models) == (MINI, ["bedrock/some-model", MINI])
    assert (fake.requests[0].row, fake.requests[0].host) == (None, None)
    assert "bedrock/some-model is not in the catalogue" in caplog.text


def test_without_a_config_only_the_named_model_is_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if models that no config allows stand in for it."""
    lenient = LLMConfig(only_cleared_models=False, rate_throttle=False)
    monkeypatch.setattr(llm, "LLMConfig", lambda: lenient)
    fake = ScriptedTransport(RequestRejectedError("no"))
    models = LLMs(catalogue=sample_catalogue(), transports=[fake])
    with pytest.raises(FailoverError):
        models.complete(PROMPT, model=MINI)
    assert fake.models == [MINI]


def test_the_result_of_a_model_outside_the_catalogue() -> None:
    """Fails if a host or a cost is made up for it."""
    fake = ScriptedTransport(Reply("x", None, 10, 10))
    done = applied(fake).complete(PROMPT, model="bedrock/some-model")
    assert (done.model, done.host, done.cost) == ("bedrock/some-model", "", None)


def test_a_refused_account_outside_the_catalogue_costs_only_that_provider() -> None:
    """Fails if all models of unknown hosts are taken to share one account."""
    fake = ScriptedTransport(AccountError("bad key"))
    models = applied(fake)
    for name in ("bedrock/a", "vertex/b", "bedrock/c"):
        models.complete(PROMPT, model=name)
    assert fake.models == ["bedrock/a", MINI, "vertex/b", MINI]


# ---- strict mode ----


@pytest.fixture
def mirrored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Clear the sample's ``mirror`` host; return the config that uses it."""
    monkeypatch.setenv("MIRROR_API_KEY", KEY)
    policy = tmp_path / "policy.toml"
    policy.write_text(
        'cleared_hosts = ["openai", "mirror"]\ncleared_labs = ["openai", "anthropic"]\n'
    )
    return {
        "only_cleared_models": True,
        "policy_path": policy,
        "hosts": ("openai", "mirror"),
        "candidate_models": [MINI, "mirror/claude-sonnet-5-6"],
    }


def test_strict_mode_uses_the_cleared_mirror(mirrored: dict[str, Any]) -> None:
    """Fails if the next test passes only because the mirror is never a candidate."""
    fake = ScriptedTransport(RequestRejectedError("no"))
    done = applied(fake, **mirrored).complete(PROMPT)
    assert done.model == "mirror/claude-sonnet-5-6"


@pytest.mark.parametrize(
    ("error", "variable"),
    [
        (RequestRejectedError("no"), "MIRROR_BASE_URL"),  # another model
        (TransientError("busy"), "USE_LITELLM_PROXY"),  # the same one again
    ],
)
def test_strict_mode_is_checked_before_every_request(
    mirrored: dict[str, Any],
    naps: list[float],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: TransportError,
    variable: str,
) -> None:
    """Fails if only the first request is checked, or a refusal is passed over.

    A refused request must not take up room in the rate limits either.
    """

    def fail(request: Request) -> Outcome:
        monkeypatch.setenv(variable, "http://user:hunter2@elsewhere:9/v1")
        return error

    fake = ScriptedTransport(fail)
    log = tmp_path / "rate.db"
    models = applied(fake, **mirrored, rate_throttle=True, rate_db_path=log)
    with pytest.raises(NotClearedError, match=variable) as caught:
        models.complete(PROMPT)
    assert "hunter2" not in str(caught.value)
    assert fake.models == [MINI]
    assert [provider for provider, *_ in _throttled(log)] == ["OpenAI"]


def test_a_cooling_model_is_still_refused() -> None:
    """Fails if strict mode passes over the model that was asked for in silence."""
    uncleared = "mistral/zai-glm-5-4"
    fake = ScriptedTransport(ModelUnavailableError("gone"))
    models = applied(fake, hosts=("mistral",))
    models.complete(PROMPT, model=uncleared)
    strict = replace(models.get_config(), only_cleared_models=True, candidate_models=[])
    models.apply_config(strict)
    fake.requests.clear()
    with pytest.raises(NotClearedError, match=uncleared):
        models.complete(PROMPT, model=uncleared)
    assert fake.requests == []


def test_strict_mode_is_checked_before_a_resting_model_is_asked(
    mirrored: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a model that is asked before its rest is over goes out unchecked.

    The key of the requested model was refused, so only the mirror's model can be asked.
    Its host has been redirected since the config was applied.
    """
    fake = ScriptedTransport()
    log = tmp_path / "rate.db"
    models = applied(fake, **mirrored, rate_throttle=True, rate_db_path=log)
    models._cooldowns.cool_host("openai", 600.0, "account refused", "bad key")
    models._cooldowns.cool_host("mirror", 160.0, "temporary failure", "late")
    monkeypatch.setenv("MIRROR_BASE_URL", "http://user:hunter2@elsewhere:9/v1")

    with pytest.raises(NotClearedError, match="MIRROR_BASE_URL") as caught:
        models.complete(PROMPT)

    assert "hunter2" not in str(caught.value)
    assert fake.requests == []
    assert not log.exists()

    monkeypatch.delenv("MIRROR_BASE_URL")
    assert models.complete(PROMPT).model == "mirror/claude-sonnet-5-6"
    assert [provider for provider, *_ in _throttled(log)] == ["Mirror"]


def test_a_prompt_too_long_for_a_cooling_model_is_a_value_error() -> None:
    """Fails if the same call gives an error or an answer depending on the moment."""
    fake = ScriptedTransport(
        ModelUnavailableError("gone"),
        tokens=lambda request: len(request.messages[0]["content"]),
    )
    models = applied(fake, catalogue=changed(mini={"max_input": 100}))
    models.complete("x" * 100, model=MINI)
    with pytest.raises(ValueError, match="input limit"):
        models.complete("x" * 101, model=MINI)
    assert fake.models == [MINI, LUNA]


# ---- the throttle ----


def test_every_request_is_throttled(tmp_path: Path, naps: list[float]) -> None:
    """Fails if a retry or a failover does not count, or what was not asked for does.

    gpt-5-mini has room for 388 tokens beside the 12 of the prompt. The request that
    failed at once got none of them; the one that timed out may still get them.
    """
    late = TransientError("late", timed_out=True)
    fake = ScriptedTransport(TransientError("busy"), late, tokens=12)
    models = applied(
        fake,
        catalogue=changed(mini={"context": 400}),
        hosts=("openai", "mistral"),
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
        retries_per_model=1,
    )
    models.complete(PROMPT, model=MINI, max_tokens=500)
    assert len(fake.requests) == 3
    rows = [("OpenAI", 12, 0), ("OpenAI", 12, 388), ("Mistral", 12, 500)]
    assert _throttled(tmp_path / "rate.db") == rows


class Clock:
    """A clock that a sleep and a request move.

    Attributes:
        now: The time.
        slept: The length of each sleep.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replace the real clock.

        Args:
            monkeypatch: Undoes it.
        """
        self.now = 1_800_000_000.0
        self.slept: list[float] = []
        monkeypatch.setattr(time, "monotonic", lambda: self.now)
        monkeypatch.setattr(time, "time", lambda: self.now)
        monkeypatch.setattr(time, "sleep", self.sleep)

    def sleep(self, seconds: float) -> None:
        """Move the clock.

        Args:
            seconds: How far.
        """
        self.slept.append(seconds)
        self.now += seconds


@pytest.mark.parametrize(
    ("max_wait", "asked", "logged"),
    [
        (60, [MINI, MINI, SMALL], ["OpenAI", "OpenAI", "Mistral"]),
        (5, [MINI, SMALL], ["OpenAI", "Mistral"]),
    ],
)
def test_the_throttle_does_not_hold_failover_up(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    max_wait: int,
    asked: list[str],
    logged: list[str],
) -> None:
    """Fails if a retry waits for the throttle longer than one model may be waited for.

    Each prompt takes up 14,000 of the 27,000 tokens in that are assumed for a minute,
    also if it is refused. So the first retry can go out a minute after the first
    request, and there is no time left for another. A request that is not made is not
    logged.
    """
    clock = Clock(monkeypatch)

    def answer(request: Request) -> Outcome:
        clock.now += 0.5
        return TransientError("busy") if request.model == MINI else "x"

    fake = ScriptedTransport(otherwise=answer, tokens=14_000)
    models = applied(
        fake,
        hosts=("openai", "mistral"),
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
        rate_retry_max_wait=max_wait,
        candidate_models=[MINI, SMALL],
    )
    began = clock.now
    models.complete(PROMPT, model=MINI, max_tokens=100)
    assert fake.models == asked
    assert clock.now - began == pytest.approx(61.0 if max_wait == 60 else 1.75, abs=0.5)
    assert [name for name, *_ in _throttled(tmp_path / "rate.db")] == logged


def test_the_first_request_waits_for_the_throttle_as_long_as_it_needs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if a prompt goes to another model only because the last one was a moment ago.

    Two prompts of 4,000 tokens do not go out within a minute.
    """
    clock = Clock(monkeypatch)
    fake = ScriptedTransport()
    models = applied(
        fake,
        hosts=("openai", "mistral"),
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
        rate_retry_max_wait=5,
    )
    for _ in range(3):
        models.complete(PROMPT, model=MINI, max_tokens=4000)
    assert fake.models == [MINI] * 3
    assert clock.slept == [pytest.approx(60.0)] * 2


# ---- what becomes of a reservation ----


def test_short_replies_do_not_hold_up_the_next_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if a request goes on counting with the longest reply that it asked for.

    Each asks for 7,500 tokens, more than the 7,200 that are assumed for a minute.
    """
    clock = Clock(monkeypatch)
    fake = ScriptedTransport(otherwise=Reply("Yes.", "stop", 12, 20), tokens=12)
    log = tmp_path / "rate.db"
    models = applied(fake, rate_throttle=True, rate_db_path=log)
    for _ in range(3):
        models.complete(PROMPT, model=MINI, max_tokens=7_500)
    assert fake.models == [MINI] * 3
    assert clock.slept == []
    assert _reserved(log) == [(MINI, 12, 20)] * 3


@pytest.mark.parametrize(
    ("outcome", "left"),
    [
        (Reply("x", "stop", tokens_in=30, tokens_out=20), [(MINI, 30, 20)]),
        (Reply("x", "stop"), [(MINI, 12, 500)]),
        (TransientError("no route", connection=True), []),
        (TransientError("no route", connection=True, timed_out=True), []),
        (TransientError("late", timed_out=True), [(MINI, 12, 500)]),
        (TransientError("busy"), [(MINI, 12, 0)]),
        (RateLimitedError("slow down"), [(MINI, 12, 0)]),
        (RequestRejectedError("no"), [(MINI, 12, 0)]),
        (ImportError("no library"), []),
        (AccountError("no key", sent=False), []),
        (RequestRejectedError("nowhere to send", sent=False), []),
        (TransientError("not sent", timed_out=True, sent=False), []),
        (KeyboardInterrupt(), [(MINI, 12, 500)]),
    ],
    ids=[
        "a reply that states its tokens",
        "a reply that does not",
        "no connection",
        "no connection in time",
        "no answer in time",
        "a server error",
        "a rate limit",
        "a refusal",
        "a missing library",
        "an account refused before sending",
        "a request refused before sending",
        "not sent, though it counts as timed out",
        "an interruption",
    ],
)
def test_what_becomes_of_a_reservation(
    tmp_path: Path, outcome: Outcome, left: list[tuple[str, int, int]]
) -> None:
    """Fails if a request keeps room that it did not use, or loses what it may have used.

    By our count the prompt has 12 tokens; the longest reply is 500.
    """
    fake = ScriptedTransport(outcome, tokens=12)
    log = tmp_path / "rate.db"
    models = applied(
        fake,
        candidate_models=[MINI],
        rate_throttle=True,
        rate_db_path=log,
        retries_per_model=0,
        rate_retry_max_wait=0,
    )
    with suppress(FailoverError, ImportError, KeyboardInterrupt):
        models.complete(PROMPT, max_tokens=500)
    assert fake.models == [MINI]
    assert _reserved(log) == left


def test_a_request_that_strict_mode_does_not_send_takes_up_no_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the real transport's own refusal is counted as the provider's.

    The key is removed after the config is applied, so nothing can be sent.
    """
    log = tmp_path / "rate.db"
    models = applied(
        None,
        candidate_models=[MINI],
        only_cleared_models=True,
        rate_throttle=True,
        rate_db_path=log,
    )
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(FailoverError, match="nothing was sent"):
        models.complete(PROMPT, model=MINI)
    assert _reserved(log) == []


def test_a_stand_in_whose_library_is_missing_takes_up_no_room(tmp_path: Path) -> None:
    """Fails if only the model that was asked for gives its room back."""
    fake = ScriptedTransport(
        RequestRejectedError("no"), ImportError("no library"), "x", tokens=12
    )
    log = tmp_path / "rate.db"
    models = applied(
        fake, hosts=("openai", "mistral"), rate_throttle=True, rate_db_path=log
    )
    models.complete(PROMPT, model=MINI, max_tokens=500)
    assert [name.partition("/")[0] for name in fake.models] == [
        "openai",
        "mistral",
        "openai",
    ]
    assert _reserved(log) == [(MINI, 12, 0), (fake.models[2], 12, 500)]


def test_a_request_that_no_transport_takes_takes_up_no_room(tmp_path: Path) -> None:
    """Fails if what emmykit itself refused after the reservation is taken for sent."""
    models = _with_transports(Picky("mistral", "x"))
    log = tmp_path / "rate.db"
    settings = replace(models.get_config(), rate_throttle=True, rate_db_path=log)
    models.apply_config(settings)
    assert models.complete(PROMPT, model=MINI).host == "mistral"
    assert [name.partition("/")[0] for name, *_ in _reserved(log)] == ["mistral"]


def test_a_request_that_could_not_be_prepared_takes_up_no_room(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if an error between the reservation and the request leaves the room taken.

    The prompt leaves no room for 500 tokens, so there is a warning, which fails here.
    """
    models = applied(
        ScriptedTransport(tokens=12),
        catalogue=changed(mini={"context": 400}),
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
    )

    def broken(*args: object) -> None:
        raise OSError("the log's disk is full")

    monkeypatch.setattr(logging, "warning", broken)
    with pytest.raises(OSError, match="disk is full"):
        models.complete(PROMPT, model=MINI, max_tokens=500)
    assert _reserved(tmp_path / "rate.db") == []


def test_a_retry_after_a_server_error_has_room(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if a request that got no reply goes on counting with 7,000 of 7,200 tokens.

    The first backoff is between half a second and one second.
    """
    clock = Clock(monkeypatch)
    fake = ScriptedTransport(TransientError("busy"), "x")
    models = applied(fake, rate_throttle=True, rate_db_path=tmp_path / "rate.db")
    models.complete(PROMPT, model=MINI, max_tokens=7_000)
    assert fake.models == [MINI] * 2
    [backoff] = clock.slept
    assert 0.5 <= backoff <= 1.0


class Unhurried(ScriptedTransport):
    """A transport that takes 5 s to count, 3 s to say what it handles, and 2 s to send."""

    def __init__(self, clock: Clock) -> None:
        """Answer with 100 tokens.

        Args:
            clock: What to move.
        """
        super().__init__(otherwise=Reply("x", "stop", tokens_in=12, tokens_out=100))
        self.clock = clock

    def handles(self, host: HostInfo | None) -> bool:
        """Take every host, after 3 s.

        Args:
            host: The host.

        Returns:
            ``True``.
        """
        self.clock.now += 3.0
        return super().handles(host)

    def count_tokens(self, request: Request) -> int | None:
        """Count 12 tokens, after 5 s.

        Args:
            request: Ignored.

        Returns:
            12.
        """
        self.clock.now += 5.0
        return 12

    def send(self, request: Request) -> Reply:
        """Answer, after 2 s.

        Args:
            request: The request.

        Returns:
            The reply.
        """
        self.clock.now += 2.0
        return super().send(request)


def test_a_call_is_timed_without_what_comes_before_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if a model seems slow because of the counting, the throttle or the set-up."""
    clock = Clock(monkeypatch)
    log = tmp_path / "rate.db"
    models = applied(Unhurried(clock), rate_throttle=True, rate_db_path=log)
    models.complete(PROMPT, model=MINI)
    calls = "SELECT model, seconds, tokens_in, tokens_out FROM calls"
    assert _query(log, calls) == [(MINI, pytest.approx(2.0), 12, 100)]


def test_a_request_that_failed_says_nothing_about_speed(tmp_path: Path) -> None:
    """Fails if a quick refusal is kept as a call that took no time."""
    fake = ScriptedTransport(RequestRejectedError("no"), "x")
    log = tmp_path / "rate.db"
    applied(fake, rate_throttle=True, rate_db_path=log).complete(PROMPT)
    assert len(fake.models) == 2
    assert _query(log, "SELECT * FROM calls") == []


# ---- which rate limits hold ----

ASSUMED = {
    "scope": "provider",
    "rpm": 50,
    "tpm_in": 30_000,
    "tpm_out": 8_000,
    "tpm_sum": 0,
    "source": "assumed",
}
LEARNED = {  # from OPENAI_LIMITS
    "scope": "model",
    "rpm": 600,
    "tpm_in": 0,
    "tpm_out": 0,
    "tpm_sum": 70_000,
    "source": "learned",
}


def _shown(models: LLMs, name: str) -> dict[str, Any]:
    """Return the rate limits that ``describe_selection()`` shows for a model.

    Args:
        models: What to ask.
        name: The model's canonical name.

    Returns:
        The limits.
    """
    considered = models.describe_selection()["considered"]
    [limits] = [entry["rate_limit"] for entry in considered if entry["name"] == name]
    return dict(limits)


def test_a_reply_teaches_the_limits_of_its_model(tmp_path: Path) -> None:
    """Fails if headers are ignored, count for the whole host, or stay in one program."""
    answer = Reply("x", "stop", 12, 20, headers=OPENAI_LIMITS)
    config: dict[str, Any] = {
        "rate_throttle": True,
        "rate_db_path": tmp_path / "rate.db",
    }
    models = applied(ScriptedTransport(answer), **config)
    assert _shown(models, MINI) == ASSUMED

    models.complete(PROMPT, model=MINI)

    assert _shown(models, MINI) == LEARNED
    assert _shown(models, LUNA) == ASSUMED
    # This is as of the last apply_config().
    assert dict(models.model_info[MINI]["rate_limit"]) == ASSUMED

    second = applied(ScriptedTransport(), **config)
    assert _shown(second, MINI) == LEARNED
    assert dict(second.model_info[MINI]["rate_limit"]) == LEARNED
    assert dict(second.model_info[LUNA]["rate_limit"]) == ASSUMED


def test_what_a_provider_does_not_state_is_still_assumed(tmp_path: Path) -> None:
    """Fails if a model whose token limits are not known goes without any."""
    headers = {"x-ratelimit-limit-requests": "600"}
    models = applied(
        ScriptedTransport(Reply("x", headers=headers)),
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
    )
    models.complete(PROMPT, model=MINI)
    tokens = {"tpm_in": 30_000, "tpm_out": 8_000, "tpm_sum": 0}
    assert _shown(models, MINI) == {**LEARNED, **tokens}


@pytest.mark.parametrize(
    "error",
    [
        RateLimitedError("slow down", headers=OPENAI_LIMITS),
        RequestRejectedError("no", headers=OPENAI_LIMITS),
        TransientError("late", headers=OPENAI_LIMITS, timed_out=True),
    ],
    ids=["a rate limit", "a refusal", "a time-out"],
)
def test_a_refusal_teaches_limits_too(tmp_path: Path, error: TransportError) -> None:
    """Fails if only replies are read, or the limits go to the model that stands in."""
    fake = ScriptedTransport(error)
    models = applied(
        fake,
        hosts=("openai", "mistral"),
        candidate_models=[MINI, SMALL],
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
        retries_per_model=0,
    )
    assert models.complete(PROMPT, model=MINI).model == SMALL
    assert _shown(models, MINI) == LEARNED
    assert _shown(models, SMALL) == ASSUMED


@pytest.fixture
def busy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[LLMs, Clock]:
    """Let another program use a model while a request to it waits for its first minute.

    The other program learns that the model takes one request a minute, and sends one.
    A request with 4,000 tokens out went out before, so the next one has to wait.
    """
    clock = Clock(monkeypatch)
    log = RateLog(tmp_path / "rate.db")
    learned = RateLimits(rpm=1)

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.slept) == 1:
            limits = AppliedLimits(learned, "learned", "model")
            log.reserve("OpenAI", MINI, limits, 12, 500)
            log.finish(MINI, None, learned=learned)

    monkeypatch.setattr(time, "sleep", sleep)
    models = applied(ScriptedTransport(), rate_throttle=True, rate_db_path=log.path)
    models.complete(PROMPT, model=MINI, max_tokens=4_000)
    return models, clock


def test_limits_learned_during_a_wait_hold_after_it(
    busy: tuple[LLMs, Clock], caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the limits, or what the warning says of them, are those before the wait."""
    models, clock = busy
    models.complete(PROMPT, model=MINI, max_tokens=4_000)
    assert clock.slept == [pytest.approx(60.0)] * 2
    first, second = [text for text in caplog.messages if text.startswith("Waiting")]
    assert "assumed for OpenAI" in first
    assert f"learned for {MINI}" in second


def test_a_request_is_declined_for_the_limits_learned_during_its_wait(
    busy: tuple[LLMs, Clock],
) -> None:
    """Fails if the error blames limits that no longer hold, or the wait goes on too long."""
    models, clock = busy
    with pytest.raises(NotReadyError, match=f"learned for {MINI}") as caught:
        models._throttle_if_needed("OpenAI", MINI, 12, 4_000, may_wait=100.0)
    assert caught.value.seconds == pytest.approx(60.0)
    assert clock.slept == [pytest.approx(60.0)]


@pytest.mark.parametrize(
    ("learned", "entries", "source"),
    [
        (None, {}, "the rate limits assumed for OpenAI"),
        (RateLimits(rpm=1), {}, f"the rate limits learned for {MINI}"),
        (
            RateLimits(rpm=600),
            {MINI: RateLimits(rpm=1)},
            f"the rate limits set in LLMConfig.rate_limits for {MINI}",
        ),
        (
            RateLimits(rpm=600),
            {"openai": RateLimits(rpm=1)},
            "the rate limits set in LLMConfig.rate_limits for OpenAI",
        ),
    ],
    ids=["assumed", "learned", "set for the model", "set for the host"],
)
def test_a_wait_says_where_the_limits_come_from(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    learned: RateLimits | None,
    entries: dict[str, RateLimits],
    source: str,
) -> None:
    """Fails if a program waits, or passes a model over, for a limit nobody can find."""
    Clock(monkeypatch)
    log = tmp_path / "rate.db"
    models = applied(
        ScriptedTransport(), rate_throttle=True, rate_db_path=log, rate_limits=entries
    )
    if learned is not None:
        RateLog(log).finish(MINI, None, learned=learned)
    models.complete(PROMPT, model=MINI, max_tokens=4_000)

    with pytest.raises(NotReadyError, match=re.escape(source)):
        models._throttle_if_needed("OpenAI", MINI, 12, 4_000, may_wait=1.0)

    models.complete(PROMPT, model=MINI, max_tokens=4_000)
    [announced] = [text for text in caplog.messages if text.startswith("Waiting")]
    assert source in announced


def _set(scope: str, **limits: int) -> dict[str, Any]:
    """Describe limits that the config sets, as ``model_info`` shows them.

    Args:
        scope: Whose requests count.
        **limits: Those that are not 0.

    Returns:
        The description.
    """
    none = {"rpm": 0, "tpm_in": 0, "tpm_out": 0, "tpm_sum": 0}
    return {**none, **limits, "scope": scope, "source": "config"}


def test_the_config_beats_what_was_learned(tmp_path: Path) -> None:
    """Fails if a host's entry wins over its model's, or a learned limit over either.

    An entry replaces the other limits as a whole: what it leaves out is not limited.
    """
    log = tmp_path / "rate.db"
    for name in (MINI, LUNA, SMALL):
        RateLog(log).finish(
            name, None, learned=RateLimits(rpm=600, tpm_in=5, tpm_out=5)
        )
    models = applied(
        ScriptedTransport(),
        hosts=("openai", "mistral"),
        rate_throttle=True,
        rate_db_path=log,
        rate_limits={
            "openai": RateLimits(tpm_sum=9_000),
            MINI: RateLimits(rpm=7),
        },
    )
    expected = {
        MINI: _set("model", rpm=7),
        LUNA: _set("provider", tpm_sum=9_000),
        SMALL: {**LEARNED, "tpm_in": 5, "tpm_out": 5, "tpm_sum": 0},
    }
    assert {name: _shown(models, name) for name in expected} == expected
    info = {name: dict(models.model_info[name]["rate_limit"]) for name in expected}
    assert info == expected


@pytest.mark.parametrize(
    ("entries", "waits"),
    [
        ({"openai": RateLimits(rpm=1)}, 1),
        ({MINI: RateLimits(rpm=1), LUNA: RateLimits(rpm=1)}, 0),
        ({"openai": RateLimits(rpm=1), LUNA: RateLimits(rpm=5)}, 0),
        ({"openai": RateLimits()}, 0),
    ],
    ids=["a host's", "each model's own", "a model that is excepted", "no limits"],
)
def test_an_entry_in_the_config_holds_for_requests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    entries: dict[str, RateLimits],
    waits: int,
) -> None:
    """Fails if an entry is only shown, or counts other requests than it says.

    Together, the replies are longer than the limits that are assumed without an entry.
    """
    clock = Clock(monkeypatch)
    models = applied(
        ScriptedTransport(),
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
        rate_limits=entries,
    )
    models.complete(PROMPT, model=MINI, max_tokens=4_000)
    models.complete(PROMPT, model=LUNA, max_tokens=4_000)
    assert clock.slept == [pytest.approx(60.0)] * waits


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        ({}, {**_set("model"), "source": "none"}),
        ({"local:box": RateLimits(rpm=30)}, _set("provider", rpm=30)),
        ({"local:box/a": RateLimits(rpm=30)}, _set("model", rpm=30)),
        ({"local:other": RateLimits(rpm=30)}, {**_set("model"), "source": "none"}),
    ],
    ids=["none", "the server's", "the model's", "another server's"],
)
def test_a_local_server_is_limited_only_if_the_config_names_it(
    two_local: dict[str, Any],
    tmp_path: Path,
    entries: dict[str, RateLimits],
    expected: dict[str, Any],
) -> None:
    """Fails if a remote host's assumed limits hold for it, or an entry has no effect."""
    log = tmp_path / "rate.db"
    models = applied(
        ScriptedTransport(),
        **two_local,
        rate_throttle=True,
        rate_db_path=log,
        rate_limits=entries,
    )
    assert _shown(models, "local:box/a") == expected
    models.complete(PROMPT, model="local:box/a")
    logged = [] if expected["source"] == "none" else ["local:box/a"]
    if log.exists():
        assert [name for name, *_ in _reserved(log)] == logged
    else:
        assert logged == []


def test_a_local_server_that_comes_up_late_has_its_limits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if a model that is loaded during a call has no limits, or not its own."""
    served: dict[str, Any] = {}
    monkeypatch.setattr(LLMs, "_http_get_json", lambda *a, **k: served or None)
    box = LocalEndpoint(name="box", base_url="http://localhost:1", models={"a": "meta"})
    models = applied(
        ScriptedTransport(),
        local_endpoints=[box],
        availability_probe_ttl_sec=0.0,
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
        rate_limits={"local:box": RateLimits(rpm=30)},
    )
    assert "local:box/a" not in models.model_info
    served["data"] = [{"id": "a"}]
    assert models.complete(PROMPT, model="local:box/a").host == "local:box"
    limits = models.model_info["local:box/a"]["rate_limit"]
    assert dict(limits) == _set("provider", rpm=30)


def test_a_server_that_does_not_answer_takes_up_no_room(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if a request that emmykit does not even try to send stays in the rate log."""
    monkeypatch.setattr(LLMs, "_http_get_json", lambda *a, **k: None)
    box = LocalEndpoint(name="box", base_url="http://localhost:1", models={"a": "meta"})
    log = tmp_path / "rate.db"
    models = applied(
        ScriptedTransport(tokens=12),
        local_endpoints=[box],
        rate_throttle=True,
        rate_db_path=log,
        rate_limits={"local:box/a": RateLimits(rpm=30)},
    )
    done = models.complete(PROMPT, model="local:box/a", max_tokens=500)
    assert _reserved(log) == [(done.model, 12, 500)]
    assert done.host == "openai"


def test_a_request_refused_after_the_wait_takes_up_no_room(
    mirrored: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if strict mode's second check leaves the room of the refused request taken.

    The mirror takes one request a minute, and is redirected while the second one waits.
    """
    clock = Clock(monkeypatch)
    mirror = "mirror/claude-sonnet-5-6"
    log = tmp_path / "rate.db"
    models = applied(
        ScriptedTransport(tokens=12),
        **mirrored,
        rate_throttle=True,
        rate_db_path=log,
        rate_limits={"mirror": RateLimits(rpm=1)},
    )
    models.complete(PROMPT, model=mirror, max_tokens=500)

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        monkeypatch.setenv("MIRROR_BASE_URL", "http://elsewhere:9/v1")

    monkeypatch.setattr(time, "sleep", sleep)
    with pytest.raises(NotClearedError, match="MIRROR_BASE_URL"):
        models.complete(PROMPT, model=mirror, max_tokens=400)
    assert clock.slept == [pytest.approx(60.0)]
    assert _reserved(log) == [(mirror, 12, 500)]


def test_a_request_that_is_given_up_before_it_is_sent_takes_up_no_room(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if something raises between the wait and the request, and the room stays taken.

    The only model is cooling after its first failure, so the second call warns that
    it asks early, between the reservation and the request. A log filter raises there.
    """

    def fail(record: logging.LogRecord) -> bool:
        if record.getMessage().startswith("No model is usable"):
            raise RuntimeError("the log is full")
        return True

    log = tmp_path / "rate.db"
    transport = ScriptedTransport(otherwise=TransientError("busy"), tokens=12)
    models = applied(
        transport,
        candidate_models=[MINI],
        retries_per_model=0,
        rate_retry_max_wait=0.0,
        rate_throttle=True,
        rate_db_path=log,
    )
    with pytest.raises(FailoverError):
        models.complete(PROMPT, model=MINI, max_tokens=500)
    sent, logged = len(transport.requests), _reserved(log)
    assert logged == [(MINI, 12, 0)] * sent
    monkeypatch.setattr(logging.getLogger("emmykit.llm.failover"), "filters", [fail])
    with pytest.raises(RuntimeError, match="the log is full"):
        models.complete(PROMPT, model=MINI, max_tokens=500)
    assert len(transport.requests) == sent
    assert _reserved(log) == logged


def test_a_request_that_may_have_been_sent_keeps_its_room(tmp_path: Path) -> None:
    """Fails if an unexpected error from a transport is taken to mean nothing went out."""
    log = tmp_path / "rate.db"
    models = applied(
        ScriptedTransport(ValueError("odd answer"), tokens=12),
        rate_throttle=True,
        rate_db_path=log,
    )
    with pytest.raises(ValueError, match="odd answer"):
        models.complete(PROMPT, model=MINI, max_tokens=500)
    assert _reserved(log) == [(MINI, 12, 500)]


@pytest.mark.parametrize(
    "headers",
    [None, {"x-ratelimit-limit-requests": 600}],
    ids=["no mapping", "a number"],
)
def test_headers_that_cannot_be_read_do_not_lose_a_reply(
    tmp_path: Path, headers: Any
) -> None:
    """Fails if a transport's odd headers cost a paid answer, or its token counts."""
    log = tmp_path / "rate.db"
    answer = Reply("In the gyre.", "stop", 12, 20, headers=headers)
    models = applied(ScriptedTransport(answer), rate_throttle=True, rate_db_path=log)
    assert models.complete(PROMPT, model=MINI).text == "In the gyre."
    assert _reserved(log) == [(MINI, 12, 20)]


@pytest.mark.parametrize(
    "counts",
    [("10", "200"), ("10", 200), (10, "200")],
    ids=["both text", "tokens in", "tokens out"],
)
def test_token_counts_that_are_no_numbers_do_not_lose_a_reply(
    counts: tuple[Any, Any],
) -> None:
    """Fails if a transport's odd counts cost a paid answer, or give it a price."""
    models = applied(ScriptedTransport(Reply("In the gyre.", "stop", *counts)))
    done = models.complete(PROMPT, model=MINI)
    assert (done.text, done.cost) == ("In the gyre.", None)


def test_a_cut_off_reply_without_a_text_is_returned(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if a transport's ``None`` for an empty answer ends in an error."""
    answer = Reply(None, "length", 12, 20)  # type: ignore[arg-type]
    done = applied(ScriptedTransport(answer)).complete(PROMPT, model=MINI)
    assert (done.finish_reason, done.tokens_out) == ("length", 20)
    assert "so the text is empty" in caplog.text


def test_headers_that_cannot_be_read_do_not_hide_a_refusal(tmp_path: Path) -> None:
    """Fails if a refusal with odd headers ends the call, so that no other model is asked."""
    refusal = RateLimitedError("slow down")
    refusal.headers = None  # type: ignore[assignment]
    models = applied(
        ScriptedTransport(refusal, "from the next one"),
        retries_per_model=0,
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
    )
    assert models.complete(PROMPT, model=MINI).text == "from the next one"


def test_a_rate_log_that_raises_after_a_reply_does_not_lose_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if any error of the bookkeeping, not only of the headers, costs the answer."""

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("unforeseen")

    monkeypatch.setattr(RateLog, "finish", fail)
    models = applied(
        ScriptedTransport("In the gyre."),
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
    )
    assert models.complete(PROMPT, model=MINI).text == "In the gyre."


def _with_trouble(
    trouble: str, monkeypatch: pytest.MonkeyPatch, log: Path
) -> tuple[LLMs, str]:
    """Have the bookkeeping of a reply fail; return the object and how the debug line starts."""
    answer = Reply("In the gyre.", "stop", 12, 20)
    message = f"Rate limits not read for {MINI}: "
    if trouble == "odd headers":
        answer = replace(answer, headers=None)  # type: ignore[arg-type]
    else:

        def fail(*args: object, **kwargs: object) -> None:
            raise RuntimeError("unforeseen")

        monkeypatch.setattr(RateLog, "finish", fail)
        message = f"Rate log not updated for {MINI}: RuntimeError"
    fake = ScriptedTransport(answer)
    return applied(fake, rate_throttle=True, rate_db_path=log), message


@pytest.mark.parametrize("trouble", ["odd headers", "a log that raises"])
def test_trouble_with_the_bookkeeping_does_not_set_up_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, trouble: str
) -> None:
    """Fails if a debug line adds a root handler: the program's own basicConfig() then does nothing."""
    models, _ = _with_trouble(trouble, monkeypatch, tmp_path / "rate.db")
    with unconfigured_logging() as root:
        models.complete(PROMPT, model=MINI)
        assert root.handlers == []


@pytest.mark.parametrize("trouble", ["odd headers", "a log that raises"])
def test_trouble_with_the_bookkeeping_is_logged_for_debugging(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    trouble: str,
) -> None:
    """Fails if the reason is lost, or is logged at a level that a user sees."""
    models, message = _with_trouble(trouble, monkeypatch, tmp_path / "rate.db")
    caplog.set_level(logging.DEBUG)
    models.complete(PROMPT, model=MINI)
    found = [r for r in caplog.records if r.getMessage().startswith(message)]
    assert [r.levelno for r in found] == [logging.DEBUG]


@pytest.mark.parametrize("shorthand", ["setting", "variable"])
def test_a_declared_server_is_a_known_name_although_local_models_are_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, shorthand: str
) -> None:
    """Fails if the vLLM shorthand is reported as a typing mistake, or nothing is."""
    setting: dict[str, Any] = {"vllm_base_url": "http://vllm:1"}
    if shorthand == "variable":
        monkeypatch.setenv("VLLM_BASE_URL", "http://vllm:1")
        setting = {}
    applied(
        ScriptedTransport(),
        allow_local_models=False,
        rate_limits=dict.fromkeys(
            ["local:vllm", "local:vllm/m", "local:other"], RateLimits(rpm=30)
        ),
        **setting,
    )
    [warning] = [text for text in caplog.messages if "LLMConfig.rate_limits" in text]
    assert "'local:other'" in warning


@pytest.mark.parametrize(
    ("first", "second", "provider"),
    [
        (MINI, "openai/gpt-brand-new", "OpenAI"),
        ("openai/gpt-brand-new", MINI, "OpenAI"),
        ("anthropic/claude-new", "anthropic/claude-newer", "Anthropic"),
    ],
    ids=["a known one first", "a new one first", "a host that is not in use"],
)
def test_a_hosts_entry_holds_for_a_model_that_is_not_in_the_catalogue(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    first: str,
    second: str,
    provider: str,
) -> None:
    """Fails if a new model escapes its host's limit, or is counted apart from it."""
    clock = Clock(monkeypatch)
    log = tmp_path / "rate.db"
    models = applied(
        ScriptedTransport(tokens=12),
        rate_throttle=True,
        rate_db_path=log,
        rate_limits={
            "openai": RateLimits(rpm=1),
            "anthropic": RateLimits(rpm=1),
        },
    )
    models.complete(PROMPT, model=first, max_tokens=500)
    models.complete(PROMPT, model=second, max_tokens=500)
    assert clock.slept == [pytest.approx(60.0)]
    rows = _query(log, "SELECT provider, name FROM requests")
    assert rows == [(provider, first), (provider, second)]


def test_a_new_model_with_its_own_entry_counts_for_its_host_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if it is logged as a stranger's, so that the host's limit does not see it."""
    clock = Clock(monkeypatch)
    new = "openai/gpt-brand-new"
    models = applied(
        ScriptedTransport(),
        rate_throttle=True,
        rate_db_path=tmp_path / "rate.db",
        rate_limits={"openai": RateLimits(rpm=1), new: RateLimits(rpm=30)},
    )
    models.complete(PROMPT, model=new)
    models.complete(PROMPT, model=MINI)
    assert clock.slept == [pytest.approx(60.0)]


@pytest.mark.parametrize(
    ("name", "entries"),
    [
        ("openai/gpt-brand-new", {}),
        ("openai/gpt-brand-new", {"anthropic": RateLimits(rpm=1)}),
        ("gpt-brand-new", {"openai": RateLimits(rpm=1)}),
        ("nohost/model", {"nohost": RateLimits(rpm=1)}),
    ],
    ids=["no entry", "another host's", "no prefix", "a prefix that is no host"],
)
def test_other_models_outside_the_catalogue_are_not_limited(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    entries: dict[str, RateLimits],
) -> None:
    """Fails if a model is limited or logged that no entry holds for."""
    clock = Clock(monkeypatch)
    log = tmp_path / "rate.db"
    models = applied(
        ScriptedTransport(), rate_throttle=True, rate_db_path=log, rate_limits=entries
    )
    models.complete(PROMPT, model=name)
    models.complete(PROMPT, model=name)
    assert clock.slept == []
    assert not log.exists() or _reserved(log) == []


def test_an_unknown_name_in_rate_limits_is_reported_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a typing mistake lifts a limit in silence, or a good name is reported.

    ``anthropic`` is known but not in use. The server ``box`` does not answer, so
    nobody knows what it serves; ``full`` does, and has no model ``b``.
    """

    def get_json(self: LLMs, url: str, *args: object, **kwargs: object) -> Any:
        return {"data": [{"id": "a"}]} if "full" in url else None

    monkeypatch.setattr(LLMs, "_http_get_json", get_json)
    good = ["openai", "anthropic", MINI, HAIKU, "local:box", "local:box/a"]
    good += ["local:full", "local:full/a"]
    bad = ["opnai", "openai/gpt-5-mni", "box", "gpt-5-mini", "local:full/b"]
    models = applied(
        ScriptedTransport(),
        local_endpoints=[
            LocalEndpoint(name="box", base_url="http://box:1", models={}),
            LocalEndpoint(name="full", base_url="http://full:1", models={}),
        ],
        rate_limits=dict.fromkeys(good + bad, RateLimits(rpm=30)),
    )
    models.refresh_selection()
    models.complete(PROMPT, model=MINI)
    told = [text for text in caplog.messages if "LLMConfig.rate_limits" in text]
    assert len(told) == len(bad)
    for name, warning in zip(bad, told, strict=True):
        assert repr(name) in warning


@pytest.mark.parametrize(
    "wrong",
    [
        {"openai": {"rpm": 5}},
        {MINI: 5},
        [("openai", RateLimits(rpm=5))],
        {None: RateLimits(rpm=5)},
    ],
    ids=["a dict", "a number", "no mapping", "a key that is no text"],
)
def test_an_entry_that_is_no_rate_limits_is_refused(wrong: Any, tmp_path: Path) -> None:
    """Fails if it is found out only during a call, or puts out the config in force."""
    log = tmp_path / "rate.db"
    models = applied(
        ScriptedTransport(), max_tokens=77, rate_throttle=True, rate_db_path=log
    )
    config = replace(models.get_config(), max_tokens=99, rate_limits=wrong)
    with pytest.raises(TypeError, match=r"LLMConfig\.rate_limits"):
        models.apply_config(config)
    assert models.get_config().max_tokens == 77
    models.refresh_selection()
    assert models.get_config().max_tokens == 77
    assert models.complete(PROMPT).model == MINI
    with pytest.raises(ValueError, match=r"LLMConfig\.rate_limits"):
        models.alternative_model(strategy="cheapest", rate_limits=wrong)


@pytest.mark.parametrize("kind", ["a text file", "a folder"])
def test_a_broken_rate_log_does_not_stop_a_call(tmp_path: Path, kind: str) -> None:
    """Fails if the answer is lost, or changed, because the rate log cannot be used."""
    log = tmp_path / "rate.db"
    if kind == "a folder":
        log.mkdir()
    else:
        log.write_text("This is no database.\n" * 100)
    answer = Reply("In the gyre.", "stop", 1000, 500, headers=OPENAI_LIMITS)
    models = applied(ScriptedTransport(answer), rate_throttle=True, rate_db_path=log)
    done = models.complete(PROMPT, model=MINI)
    assert (done.text, done.model, done.cost) == (
        "In the gyre.",
        MINI,
        pytest.approx(0.00075),
    )
    assert [made.outcome for made in done.attempts] == ["ok"]
    assert _shown(models, MINI) == ASSUMED


def test_the_log_is_left_alone_if_throttling_is_off(tmp_path: Path) -> None:
    """Fails if the setting only stops the waits, and what replies say is still kept."""
    refused = RateLimitedError("slow down", headers=OPENAI_LIMITS)
    answer = Reply("x", "stop", 12, 20, headers=OPENAI_LIMITS)
    log = tmp_path / "rate.db"
    models = applied(
        ScriptedTransport(refused, answer), retries_per_model=0, rate_db_path=log
    )
    assert len(models.complete(PROMPT).attempts) == 2
    models.describe_selection()
    assert not log.exists()


def test_what_was_learned_does_not_count_if_throttling_is_off(tmp_path: Path) -> None:
    """Fails if the file is read although the setting says to leave it alone."""
    log = tmp_path / "rate.db"
    RateLog(log).finish(MINI, None, learned=RateLimits(rpm=600))
    models = applied(ScriptedTransport(), rate_throttle=False, rate_db_path=log)
    assert _shown(models, MINI) == ASSUMED
    assert dict(models.model_info[MINI]["rate_limit"]) == ASSUMED


# ---- with and without LiteLLM ----


def test_a_prompt_goes_through_the_real_litellm(tmp_path: Path) -> None:
    """Fails if what `LLMs` asks for is not what LiteLLM sends, or its answer is misread.

    The first answer refuses the key of OpenAI; Mistral's server then answers with
    3 tokens in and 2 out, at $0.10 and $0.30 a million. Both requests take up a
    rate limit.
    """
    pytest.importorskip("litellm")
    refusal = {"error": {"message": "Bad key", "code": "invalid_api_key"}}
    with (
        serve(Answer(status=401, body=refusal)) as openai,
        serve(reply("mistral", "In the gyre.")) as mistral,
    ):
        addresses = {
            "openai": openai.address("openai"),
            "mistral": mistral.address("mistral"),
        }
        models = LLMs(
            catalogue=sample_catalogue(),
            transports=[LocalTransport(), LiteLLMTransport(addresses=addresses)],
        )
        config = LLMConfig(
            only_cleared_models=True,
            availability_probe=False,
            hosts=["openai", "mistral"],
            rate_db_path=tmp_path / "rate.db",
        )
        models.apply_config(config)
        done = models.complete(PROMPT, SYSTEM, model=MINI, max_tokens=50)
    assert [made.outcome for made in done.attempts] == ["account refused", "ok"]
    assert (done.text, done.model, done.finish_reason) == (
        "In the gyre.",
        SMALL,
        "stop",
    )
    assert done.cost == pytest.approx(3 * 0.1e-6 + 2 * 0.3e-6)
    logged = [provider for provider, *_ in _throttled(tmp_path / "rate.db")]
    assert logged == ["OpenAI", "Mistral"]
    [first], [second] = openai.received, mistral.received
    assert first.body["model"] == "gpt-5-mini"
    assert second.body["model"] == "mistral-small-2603"
    assert second.body["messages"][-1] == {"role": "user", "content": PROMPT}


def test_the_offline_fallback_needs_no_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a local model needs LiteLLM or the internet: to count, probe or send."""
    monkeypatch.setitem(sys.modules, "litellm", None)  # type: ignore[arg-type]
    monkeypatch.setattr(llm, "is_internet_available", lambda *a, **k: False)
    # One server answers both what it serves and the prompt.
    body = {"data": [{"id": "llama-local"}], **reply("openai", "In the gyre.").body}
    with serve(Answer(body=body)) as server:
        box = LocalEndpoint(
            name="box", base_url=server.url, models={"llama-local": "meta"}
        )
        models = applied(None, only_cleared_models=True, local_endpoints=[box])
        done = models.complete(PROMPT)
    assert (done.text, done.model) == ("In the gyre.", "local:box/llama-local")
    assert (done.host, done.cost) == ("local:box", 0.0)
    assert server.received[-1].path == "/v1/chat/completions"


def test_a_remote_model_without_litellm_is_an_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if it is blamed on the models, one after another."""
    monkeypatch.setitem(sys.modules, "litellm", None)  # type: ignore[arg-type]
    models = applied(None)
    with pytest.raises(ImportError, match=r"pip install 'emmykit\[llm\]'"):
        models.complete(PROMPT)
    models.refresh_selection()
    assert models.model == MINI


@pytest.fixture
def two_local(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Serve the models ``a`` and ``b`` locally; return the config that adds them."""
    served = {"data": [{"id": "a"}, {"id": "b"}]}
    monkeypatch.setattr(LLMs, "_http_get_json", lambda *a, **k: served)
    box = LocalEndpoint(name="box", base_url="http://localhost:1", models={})
    return {
        "local_endpoints": [box],
        "hosts": ("openai", "anthropic", "mistral"),
        "retries_per_model": 0,
    }


def _only_local(**outcomes: Outcome) -> Callable[[Request], Outcome]:
    """Answer for local models only, as when LiteLLM is missing.

    Args:
        **outcomes: Id of a local model -> what comes of a request to it.

    Returns:
        The script.
    """

    def answer(request: Request) -> Outcome:
        if request.host is not None and request.host.is_local:
            return outcomes[request.model.rpartition("/")[2]]
        return ImportError("LiteLLM is needed to send to remote models")

    return answer


def test_without_litellm_another_local_model_stands_in(
    two_local: dict[str, Any],
) -> None:
    """Fails if a missing library ends the call of a local model, or uses up its places.

    There are two places. ``b`` comes last, as its server is in trouble; before it,
    each remote host is given up after one model.
    """
    late = TransientError("late", timed_out=True)
    fake = ScriptedTransport(otherwise=_only_local(a=late, b="In the gyre."))
    models = applied(fake, **two_local, max_failover_candidates=2)
    done = models.complete(PROMPT, model="local:box/a")
    assert (done.text, done.model) == ("In the gyre.", "local:box/b")
    first, *remote, last = done.attempts
    assert (first.model, last.outcome) == ("local:box/a", "ok")
    assert sorted(made.model.partition("/")[0] for made in remote) == [
        "anthropic",
        "mistral",
        "openai",
    ]
    assert {(made.outcome, made.detail) for made in remote} == {
        ("library missing", "LiteLLM is needed to send to remote models")
    }


def test_a_library_that_another_transport_misses_is_named(
    two_local: dict[str, Any],
) -> None:
    """Fails if a caller's own transport is told that LiteLLM is not installed.

    The text of the error can be long, or on several lines.
    """
    missing = ImportError("No module named\n 'groq'" + "x" * 400)

    def answer(request: Request) -> Outcome:
        local = request.host is not None and request.host.is_local
        return RequestRejectedError("no") if local else missing

    with pytest.raises(FailoverError) as caught:
        applied(ScriptedTransport(otherwise=answer), **two_local).complete(
            PROMPT, model="local:box/a"
        )
    details = {
        made.detail
        for made in caught.value.attempts
        if made.outcome == "library missing"
    }
    [detail] = details
    assert detail.startswith("No module named 'groq'x")
    assert len(detail) == 300
    assert "LiteLLM" not in str(caught.value)


def test_without_litellm_no_time_is_spent_on_remote_models(
    two_local: dict[str, Any],
    naps: list[float],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a remote model is asked again, waited for, or takes up a rate limit.

    Nothing is sent to it, and the library will not appear while the caller waits.
    """
    monkeypatch.setitem(sys.modules, "litellm", None)  # type: ignore[arg-type]
    late = TransientError("late", timed_out=True)
    local = Picky("local:box", _only_local(a=late, b="In the gyre."))
    models = LLMs(catalogue=sample_catalogue(), transports=[local, LiteLLMTransport()])
    log = tmp_path / "rate.db"
    settings = {**two_local, "retries_per_model": 2, "rate_db_path": log}
    models.apply_config(LLMConfig(only_cleared_models=False, **settings))
    done = models.complete(PROMPT, model="local:box/a")
    assert [made.model.partition("/")[0] for made in done.attempts] == [
        "local:box",
        "mistral",
        "openai",
        "anthropic",
        "local:box",
    ]
    assert naps == []
    assert not log.exists()  # local requests are not logged either


def test_without_litellm_the_request_that_was_asked_for_is_not_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a request that cannot be sent waits for, or takes up, a rate limit."""
    monkeypatch.setitem(sys.modules, "litellm", None)  # type: ignore[arg-type]
    log = tmp_path / "rate.db"
    with pytest.raises(ImportError):
        applied(None, rate_throttle=True, rate_db_path=log).complete(PROMPT)
    assert not log.exists()


def test_without_litellm_the_error_lists_every_attempt(
    two_local: dict[str, Any], naps: list[float]
) -> None:
    """Fails if a caller who asked for a local model learns only that LiteLLM is missing.

    No library appears while the caller waits, so nothing is waited for either.
    """
    no = RequestRejectedError("out of memory")
    fake = ScriptedTransport(otherwise=_only_local(a=no, b=no))
    with pytest.raises(FailoverError, match="local:box/a: request rejected") as caught:
        applied(fake, **two_local).complete(PROMPT, model="local:box/a")
    asked = [made.model for made in caught.value.attempts]
    assert asked == fake.models
    assert {"local:box/a", "local:box/b"} < set(asked)
    assert len(asked) == 5
    assert naps == []
    assert "library missing (LiteLLM is needed" in str(caught.value)


# ---- strategies ----


def test_an_unknown_strategy_is_refused_and_changes_nothing() -> None:
    """Fails if a misspelt name silently picks the cheapest model, or ends the config in force."""
    models = applied(ScriptedTransport())
    before, config = models.model, models.get_config()
    with pytest.raises(ValueError, match="^Unknown strategy: code_skil_then_price$"):
        models.apply_config(replace(config, selection_strategy="code_skil_then_price"))
    assert (models.model, models.get_config()) == (before, config)
    models.refresh_selection()  # from the last config that was accepted
    assert models.model == before


# ---- counting ----


def _fake_tiktoken(monkeypatch: pytest.MonkeyPatch, encode: Callable[..., Any]) -> None:
    """Install a stand-in for tiktoken.

    Args:
        monkeypatch: Undoes it.
        encode: What every encoding does with a text.
    """
    encoding = types.SimpleNamespace(encode=encode)
    module = types.SimpleNamespace(get_encoding=lambda name: encoding)
    monkeypatch.setitem(sys.modules, "tiktoken", module)  # type: ignore[arg-type]


def test_tokenize_counts_the_text_alone() -> None:
    """Fails if the tokens around a chat message, 7 here, are counted with the text."""

    def tokens(request: Request) -> int:
        return 7 + sum(len(m["content"].split()) for m in request.messages)

    fake = ScriptedTransport(tokens=tokens)
    assert applied(fake).tokenize("some private text", MINI) == 3
    assert {request.model for request in fake.counted} == {MINI}


@pytest.mark.parametrize(("model", "count"), [(MINI, 42), (SMALL, 3)])
def test_tiktoken_counts_for_openai_only(
    monkeypatch: pytest.MonkeyPatch, model: str, count: int
) -> None:
    """Fails if a model of another lab is measured with OpenAI's tokens.

    When the transport cannot say, a word or a punctuation mark is a token.
    """
    _fake_tiktoken(monkeypatch, lambda text: [0] * 42)
    models = applied(ScriptedTransport(tokens=None), hosts=("openai", "mistral"))
    assert models.tokenize("Hello, world", model) == count


@pytest.mark.parametrize(
    ("model", "encoding"),
    [
        ("gpt-3.5-turbo", "cl100k_base"),
        ("gpt-4", "cl100k_base"),
        ("gpt-4-turbo", "cl100k_base"),
        ("gpt-4o-mini", "o200k_base"),
        ("gpt-4.1", "o200k_base"),
        ("gpt-4.5-preview", "o200k_base"),
        ("o3-mini", "o200k_base"),
        (MINI, "o200k_base"),
        (SOL, "o200k_base"),
        ("gpt-7", "o200k_base"),
    ],
)
def test_tiktoken_encoding_of_each_openai_family(
    monkeypatch: pytest.MonkeyPatch, model: str, encoding: str
) -> None:
    """Fails if a new family is counted with the encoding of GPT-4, as it is not in a list.

    The families up to GPT-5 are those of tiktoken's own table. It has none after them,
    so the newest encoding is the best guess.
    """
    asked: list[str] = []

    def get_encoding(name: str) -> Any:
        asked.append(name)
        return types.SimpleNamespace(encode=lambda text: [0])

    monkeypatch.setitem(sys.modules, "tiktoken", types.SimpleNamespace(get_encoding=get_encoding))  # type: ignore[arg-type]
    applied(ScriptedTransport(tokens=None)).tokenize("Hello", model)
    assert asked == [encoding]


@pytest.mark.parametrize(
    ("model", "overhead"),
    [(MINI, 6), ("mirror/gpt-5-mini-turbo", 6), ("gpt-7", 6), (SMALL, 0)],
)
def test_a_chat_with_an_openai_model_has_the_same_overhead_on_any_host(
    monkeypatch: pytest.MonkeyPatch, model: str, overhead: int
) -> None:
    """One message costs 4 tokens around it, and the reply 2, whoever hosts the model.

    Fails if the text is counted as OpenAI's and the chat around it is not.
    """
    monkeypatch.setenv("MIRROR_API_KEY", KEY)
    _fake_tiktoken(monkeypatch, lambda text: [0] * 42)
    models = applied(ScriptedTransport(tokens=None), hosts=("openai", "mistral", "mirror"))
    chat = [{"role": "user", "content": "Hello, world"}]
    assert models._count_chat_tokens(chat, model) - models.tokenize("Hello, world", model) == overhead


def test_counting_that_fails_shows_no_prompt(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a counter's error ends the call, or its text is logged."""
    caplog.set_level(logging.DEBUG)

    def refuse(text: Any) -> Any:
        raise ValueError(f"cannot count {PROMPT} {SYSTEM}")

    _fake_tiktoken(monkeypatch, refuse)
    fake = ScriptedTransport(tokens=refuse)
    models = applied(fake)
    assert models.complete(PROMPT, SYSTEM).text == "ok"
    assert models.tokenize(PROMPT) == 7  # six words and a question mark
    assert "count" in caplog.text
    assert PROMPT not in caplog.text and SYSTEM not in caplog.text


# ---- what the package offers ----


def test_the_result_types_are_in_the_package() -> None:
    """Fails if a caller has to know where a result, an error or a setting is defined."""
    import emmykit
    from emmykit.llm import failover

    assert emmykit.Completion is Completion
    assert emmykit.FailoverError is FailoverError
    assert emmykit.Attempt is failover.Attempt
    assert emmykit.RateLimits is RateLimits
    names = {"Completion", "FailoverError", "Attempt", "RateLimits"}
    assert names <= set(emmykit.__all__)


# ---- which models stand in ----


def _by_model(outcomes: dict[str, Outcome], otherwise: Outcome = "ok") -> Outcome:
    """Script what comes of a request by the model that it asks."""
    return lambda request: outcomes.get(request.model, otherwise)


def _floored(log: Path, fake: ScriptedTransport, **tokens_per_second: int) -> LLMs:
    """Apply a floor of 60 tokens a second to OpenAI's models, with replies measured.

    Args:
        log: Where to write the rate log.
        fake: What to send with.
        **tokens_per_second: ``luna`` or ``sol`` -> the speed of its one 2 s reply.

    Returns:
        The object.
    """
    names = {"luna": LUNA, "sol": SOL}
    measured_speeds(log, {names[model]: rate for model, rate in tokens_per_second.items()})
    return applied(fake, rate_throttle=True, rate_db_path=log, speed_floor=60.0)


def test_a_floor_lets_unmeasured_and_slower_models_stand_in(tmp_path: Path) -> None:
    """Fails if the floor removes stand-ins: of unknown speed (mini) or below it (sol).

    Only luna reaches the floor, so it is selected; mini is the cheaper of the others.
    """
    gone = ModelUnavailableError("gone")
    fake = ScriptedTransport(otherwise=_by_model({LUNA: gone, MINI: gone, SOL: "Yes."}))
    models = _floored(tmp_path / "rate.db", fake, luna=80, sol=50)
    assert models.model == LUNA
    done = models.complete(PROMPT, model=LUNA)
    assert (done.text, done.model) == ("Yes.", SOL)
    assert [made.model for made in done.attempts] == [LUNA, MINI, SOL]


def test_stand_ins_that_reach_the_floor_are_asked_first(tmp_path: Path) -> None:
    """Fails if the cheaper mini comes before sol, which reaches the floor.

    It also fails if selection drops the floor once every model is left alone:
    mini, the cheapest, would be selected then.
    """
    gone = ModelUnavailableError("gone")
    fake = ScriptedTransport(otherwise=_by_model({LUNA: gone, SOL: gone, MINI: gone}))
    models = _floored(tmp_path / "rate.db", fake, luna=80, sol=90)
    with pytest.raises(FailoverError) as caught:
        models.complete(PROMPT, model=LUNA)
    assert [made.model for made in caught.value.attempts] == [LUNA, SOL, MINI]
    models.refresh_selection()
    assert models.model == LUNA
    assert [mi.name for mi in models.list_candidates()] == [SOL, LUNA]


def test_a_slower_local_model_has_the_last_place(
    tmp_path: Path, two_local: dict[str, Any]
) -> None:
    """Fails if the floor keeps ``b`` from the place that is kept for a local model.

    ``a`` reaches the floor but is left alone after the first call. Of the two
    places of the second call, a remote model has one.
    """
    log = measured_speeds(tmp_path / "rate.db", {"local:box/a": 80})
    late = TransientError("late", timed_out=True)
    gone = ModelUnavailableError("gone")
    fake = ScriptedTransport(late, "ok", gone, "In the gyre.")
    models = applied(
        fake,
        **two_local,
        max_failover_candidates=2,
        rate_throttle=True,
        rate_db_path=log,
        speed_floor=60.0,
    )
    models.complete(PROMPT, model="local:box/a")
    done = models.complete(PROMPT, model=MINI)
    assert [made.model for made in done.attempts] == [MINI, "local:box/b"]
    assert done.text == "In the gyre."


def test_a_slower_local_model_gets_the_place_kept_for_one(
    tmp_path: Path, two_local: dict[str, Any]
) -> None:
    """Fails if the last resort leaves out ``b`` because ``a`` reaches the floor.

    Every other model reaches it too, so ``b`` has no turn before the kept place.
    """
    log = measured_speeds(
        tmp_path / "rate.db", dict.fromkeys(("local:box/a", MINI, HAIKU, SMALL), 80)
    )
    late = TransientError("late", timed_out=True)
    gone = ModelUnavailableError("gone")
    fake = ScriptedTransport(late, "ok", gone, gone, "In the gyre.")
    models = applied(
        fake,
        **two_local,
        max_failover_candidates=3,
        rate_throttle=True,
        rate_db_path=log,
        speed_floor=60.0,
    )
    models.complete(PROMPT, model="local:box/a")
    done = models.complete(PROMPT, model=MINI)
    assert (done.model, len(done.attempts)) == ("local:box/b", 3)


def test_a_strategy_that_fails_on_the_fast_models_still_ranks_the_others(
    tmp_path: Path,
) -> None:
    """Fails if mini is not asked because the strategy cannot rank sol.

    Sol is the only stand-in that reaches the floor.
    """

    def without_sol(cands: Sequence[ModelInfo], ctx: SelectionContext) -> ModelInfo:
        return next(mi for mi in cands if mi.name != SOL)

    log = measured_speeds(tmp_path / "rate.db", {LUNA: 80, SOL: 80})
    fake = ScriptedTransport(
        otherwise=_by_model({LUNA: ModelUnavailableError("gone")}, "Yes.")
    )
    models = applied(
        fake,
        strategies={"no_sol": without_sol},
        selection_strategy="no_sol",
        rate_throttle=True,
        rate_db_path=log,
        speed_floor=60.0,
    )
    done = models.complete(PROMPT, model=LUNA)
    assert [made.model for made in done.attempts] == [LUNA, MINI]


def test_an_error_that_skips_the_base_class_still_fails_over(tmp_path: Path) -> None:
    """Fails if a caller's own error without ``sent`` ends the call."""

    class Mine(RequestRejectedError):
        def __init__(self) -> None:
            """Set nothing, as a careless subclass does."""

    fake = ScriptedTransport(otherwise=_by_model({MINI: Mine()}, "Yes."))
    models = applied(fake, rate_throttle=True, rate_db_path=tmp_path / "rate.db")
    done = models.complete(PROMPT)
    assert (done.text, done.attempts[0].model) == ("Yes.", MINI)
    assert done.model != MINI


# --- a name that is not in the catalogue --------------------------------------


@pytest.mark.parametrize(
    "typed", ["openai/gpt-6-lunna", "gpt6-luna", "OpenAI/GPT-6-Luna", "opnai/gpt-6-luna"]
)
def test_a_mistyped_model_is_sent_with_a_hint_of_the_right_name(
    caplog: pytest.LogCaptureFixture, typed: str
) -> None:
    """The warning names the loaded model that is most like it.

    Fails if there is no hint, so that the reason for an answer by another model
    has to be guessed, or if a bare id, other capitals or a mistake in the host
    keep the name from being found.
    """
    applied(ScriptedTransport()).complete(PROMPT, model=typed)

    assert (
        f"Model {typed} is not in the catalogue as loaded; sending it as given. "
        f"Did you mean {LUNA}?"
    ) in caplog.messages


@pytest.mark.parametrize(
    "name", ["openai/brand-new", "azure/gpt-6-luna", "openrouter/openai/gpt-6-luna"]
)
def test_a_name_that_may_be_right_gets_no_hint(caplog: pytest.LogCaptureFixture, name: str) -> None:
    """A model that LiteLLM knows and emmykit does not is not taken for a mistake.

    Fails if the nearest name is given however far away it is, or if a model that
    is reached through another provider is taken for the one of OpenAI's own.
    """
    applied(ScriptedTransport()).complete(PROMPT, model=name)

    assert (
        f"Model {name} is not in the catalogue as loaded; sending it as given"
    ) in caplog.messages


def test_strict_mode_refuses_a_mistyped_model_with_a_hint() -> None:
    """The error names the right model, and nothing is sent.

    Fails if the user is only told that the name is not cleared, which reads as a
    decision of the policy.
    """
    fake = ScriptedTransport()
    models = applied(fake, only_cleared_models=True)

    with pytest.raises(NotClearedError, match=f"Did you mean {LUNA}\\?$"):
        models.complete(PROMPT, model="openai/gpt-6-lunna")

    assert fake.requests == []


def test_strict_mode_gives_no_hint_for_a_model_that_is_known() -> None:
    """A model that the policy does not clear is refused for that, not as a slip of the keyboard.

    Fails if every refusal ends with a hint, here of a model with a similar name.
    """
    whole = sample_catalogue()
    known = replace(whole.entries[LUNA], lab="zhipuai", model_id="gpt-6-lunar")
    models = applied(
        ScriptedTransport(), catalogue=whole.extended([], [known]), only_cleared_models=True
    )

    with pytest.raises(NotClearedError) as refused:
        models.complete(PROMPT, model="openai/gpt-6-lunar")

    assert "is not among the loaded, cleared models" in str(refused.value)
    assert "Did you mean" not in str(refused.value)


def test_a_mistyped_model_filter_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    """The error that no candidate is left comes after a warning that says why.

    Fails if only the error is given, which counts the candidates and does not
    name the filter.
    """
    with pytest.raises(RuntimeError, match="No candidates available"):
        applied(ScriptedTransport(), model_filter="openai/gpt-6-lunna")

    assert [line for line in caplog.messages if "model_filter" in line] == [
        "LLMConfig.model_filter names openai/gpt-6-lunna, which is not in the catalogue, "
        f"so it is left out. Did you mean {LUNA}?"
    ]


def test_a_known_candidate_without_a_key_is_not_reported_as_unknown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A model of a host that is not in use is in the catalogue, so nothing is wrong with its name.

    Fails if every candidate that is not loaded gets the warning.
    """
    applied(ScriptedTransport(), candidate_models=["anthropic/claude-sonnet-5-6", SOL])

    assert [line for line in caplog.messages if "candidate_models" in line] == []


def test_a_mistyped_candidate_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    """A name in candidate_models that nothing is known of is left out with a warning.

    Fails if it is left out silently, so that the choice is made among fewer
    models than the program asked for. The name that is right gets no warning.
    """
    models = applied(ScriptedTransport(), candidate_models=["openai/gpt-6-lunna", SOL])

    assert models.selected is not None and models.selected.name == SOL
    assert [line for line in caplog.messages if "candidate_models" in line] == [
        "LLMConfig.candidate_models names openai/gpt-6-lunna, which is not in the catalogue, "
        f"so it is left out. Did you mean {LUNA}?"
    ]


# --- models that share a limit --------------------------------------------------

SONNET_55 = "anthropic/claude-sonnet-5-5"


def _anthropic_limits(requests: int) -> dict[str, str]:
    """Return the headers of a Claude model.

    Args:
        requests: Its limit of requests a minute. Those on tokens are out of reach.
    """
    return {
        "anthropic-ratelimit-requests-limit": str(requests),
        "anthropic-ratelimit-input-tokens-limit": "2000000",
        "anthropic-ratelimit-output-tokens-limit": "400000",
    }


def _after_one_request_each(
    log: Path, first: str, other: str, headers: Sequence[dict[str, str]], **facts: Any
) -> LLMs:
    """Send one request to each of two models, so that both have learned their limits.

    Args:
        log: The rate log.
        first: The model that is asked first. It is in the sample.
        other: The model that is asked next: a copy of the first.
        headers: Those of the two replies.
        **facts: What the copy has of its own.

    Returns:
        What sent them. It keeps to the whole of a limit, without headroom.
    """
    whole = sample_catalogue()
    copy = replace(whole.entries[first], model_id=other.partition("/")[2], **facts)
    models = applied(
        ScriptedTransport(*(Reply("x", headers=one) for one in headers)),
        catalogue=whole.extended([], [copy]),
        hosts=("openai", "anthropic"),
        rate_throttle=True,
        rate_headroom=1.0,
        rate_db_path=log,
    )
    models.complete(PROMPT, model=first, max_tokens=10)
    models.complete(PROMPT, model=other, max_tokens=10)
    return models


def test_claude_models_that_share_a_limit_are_counted_together(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two requests a minute are used up by one to each of two models that share them.

    Anthropic: Claude Sonnet 5.6 and Claude Sonnet 5.5 "share those limits". Fails
    if a model's own requests are counted alone: the third request then goes out at
    once, and is refused.
    """
    clock = Clock(monkeypatch)
    limits = _anthropic_limits(2)
    models = _after_one_request_each(tmp_path / "rate.db", SONNET, SONNET_55, [limits, limits])
    assert clock.slept == []

    models.complete(PROMPT, model=SONNET, max_tokens=10)

    assert clock.slept == [pytest.approx(60.0)]
    [announced] = [text for text in caplog.messages if text.startswith("Waiting")]
    assert f"learned for {SONNET} and the models that may share them" in announced
    assert _shown(models, SONNET)["scope"] == "family"


@pytest.mark.parametrize(
    ("first", "other", "headers", "facts"),
    [
        (SONNET, SONNET_55, [_anthropic_limits(2), _anthropic_limits(3)], {}),
        (SONNET, "anthropic/claude-x", [_anthropic_limits(2)] * 2, {"family": "claude-x"}),
        (SONNET, "anthropic/claude-x", [_anthropic_limits(2)] * 2, {"family": None}),
        (MINI, "openai/gpt-5-mini-b", [{"x-ratelimit-limit-requests": "2"}] * 2, {}),
    ],
    ids=["other limits", "another family", "no family", "a host with limits for each model"],
)
def test_models_that_cannot_share_a_limit_are_counted_apart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    first: str,
    other: str,
    headers: Sequence[dict[str, str]],
    facts: dict[str, Any],
) -> None:
    """A model waits for its own requests only.

    Fails if all models of a host or of a family are lumped together, as Claude Opus
    5 and 5.6 are not: a busy model with high limits would then hold up another.
    """
    clock = Clock(monkeypatch)
    models = _after_one_request_each(tmp_path / "rate.db", first, other, headers, **facts)

    models.complete(PROMPT, model=first, max_tokens=10)

    assert clock.slept == []
    assert _shown(models, first)["scope"] == "model"


def test_your_own_limit_for_a_model_counts_that_model_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An entry of rate_limits is for the model that it names.

    Fails if the other models of the family use it up.
    """
    clock = Clock(monkeypatch)
    log = tmp_path / "rate.db"
    limits = _anthropic_limits(2)
    _after_one_request_each(log, SONNET, SONNET_55, [limits, limits])
    models = applied(
        ScriptedTransport(),
        hosts=("anthropic",),
        rate_throttle=True,
        rate_headroom=1.0,
        rate_db_path=log,
        rate_limits={SONNET: RateLimits(rpm=2)},
    )

    models.complete(PROMPT, model=SONNET, max_tokens=10)

    assert clock.slept == []
