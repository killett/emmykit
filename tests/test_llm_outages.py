"""Programs that call `send_prompt()` in a loop while something is wrong.

A fake clock runs: a scripted request, and a sleep, move it. The catalogue has three
hosts with eight models each, and the eight cheapest models are all Mistral's, as in
the bundled catalogue. Settings are the defaults unless a test names them.
"""

from __future__ import annotations

import math
import os
import socket
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from emmykit import llm
from emmykit.llm import LLMConfig, LLMs, LocalEndpoint
from emmykit.llm.catalogue import Catalogue, CatalogueEntry, HostInfo
from emmykit.llm.failover import FailoverError
from emmykit.llm.transport import (
    AccountError,
    ModelUnavailableError,
    RateLimitedError,
    Request,
    RequestRejectedError,
    TransientError,
    TransportError,
)
from tests._llm_fakes import Outcome, ScriptedTransport

HOSTS = {"mistral": 1.0, "openai": 10.0, "anthropic": 100.0}  # and a price
OPENAI = "openai/m0"
MISTRAL = "mistral/m0"
BOX = LocalEndpoint(
    name="box", base_url="http://localhost:8080", models={"llama": "meta"}
)
LOCAL = "local:box/llama"


class World:
    """A clock, and a server that may be up.

    Attributes:
        now: The time.
        box_is_up: Whether the local server answers.
    """

    def __init__(self) -> None:
        """Start with the local server down."""
        self.now = 1_000_000.0
        self.box_is_up = False

    def sleep(self, seconds: float) -> None:
        """Move the clock instead of waiting.

        Args:
            seconds: How far.
        """
        self.now += seconds

    def get_json(self, url: str, *args: Any) -> Any:
        """Say what the local server serves.

        Args:
            url: The address that is asked.
            *args: Ignored.

        Returns:
            The answer, or ``None`` if there is none.
        """
        listed = self.box_is_up and url.endswith("/models")
        return {"data": [{"id": "llama"}]} if listed else None

    def after(self, seconds: float, outcome: Outcome = "ok") -> Outcome:
        """Let a request take some time.

        Args:
            seconds: How long.
            outcome: What comes of it.

        Returns:
            The outcome.
        """
        self.now += seconds
        return outcome


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    """Fake the clock, three keys and the internet; refuse every connection."""

    def refuse(*args: object) -> None:
        raise OSError("tests must not touch the network")

    made = World()
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(time, "monotonic", lambda: made.now)
    monkeypatch.setattr(time, "time", lambda: made.now)
    monkeypatch.setattr(time, "sleep", made.sleep)
    monkeypatch.setattr(llm, "is_internet_available", lambda *a, **k: True)
    monkeypatch.setattr(LLMs, "_http_get_json", lambda self, *a: made.get_json(*a))
    for name in list(os.environ):
        if name.endswith(("_API_KEY", "BASE_URL", "API_BASE")):
            monkeypatch.delenv(name)
    for host in HOSTS:
        monkeypatch.setenv(f"{host.upper()}_API_KEY", "a key")
    return made


def applied(
    path: Path, answer: Callable[[Request], Outcome], **config: Any
) -> tuple[LLMs, ScriptedTransport]:
    """Make an ``LLMs`` with a config applied.

    Args:
        path: A folder for the rate log.
        answer: What comes of each request.
        **config: Settings.

    Returns:
        The object, and its transport.
    """
    hosts = {
        name: HostInfo(id=name, name=name.title(), env=(f"{name.upper()}_API_KEY",))
        for name in HOSTS
    }
    rows = [
        CatalogueEntry(
            host=host,
            model_id=f"m{n}",
            display_name=f"{host} {n}",
            lab=host,
            context=200_000,
            price_input=(price + n) * 1e-7,
            price_output=(price + n) * 1e-7,
        )
        for host, price in HOSTS.items()
        for n in range(8)
    ]
    catalogue = Catalogue(
        hosts=hosts, entries={row.name: row for row in rows}, family_labs={}
    )
    transport = ScriptedTransport(otherwise=answer, tokens=10)
    models = LLMs(catalogue=catalogue, transports=[transport])
    settings = {"only_cleared_models": False, "rate_db_path": path / "rate.db"}
    models.apply_config(LLMConfig(**{**settings, **config}))
    return models, transport


def loop(
    models: LLMs, model: str | None, prompts: int, *, max_tokens: int = 100
) -> Counter[str]:
    """Send many prompts, one after another.

    Args:
        models: What to send with.
        model: The model to ask for; ``None`` for the selected one.
        prompts: How many.
        max_tokens: The longest reply.

    Returns:
        How many prompts each host answered, and how many calls ``"failed"``.
    """
    seen: Counter[str] = Counter()
    for _ in range(prompts):
        try:
            seen[models.complete("hi", model=model, max_tokens=max_tokens).host] += 1
        except FailoverError:
            seen["failed"] += 1
    return seen


# ---- a provider that is back within a minute ----


@pytest.mark.parametrize("throttle", [True, False])
def test_a_limit_per_minute_without_a_stated_delay(
    world: World, tmp_path: Path, throttle: bool
) -> None:
    """Fails if a call gives up while the only model is about to be back.

    Mistral takes 20 requests a minute and says of the next one only that it is too
    many. 0.8.0 answered 96 of 100 prompts; the first version of failover 20.
    """
    sent: list[float] = []

    def limited(request: Request) -> Outcome:
        world.now += 1.0
        if len([at for at in sent if at > world.now - 60.0]) >= 20:
            return RateLimitedError("HTTP 429: Requests rate limit exceeded")
        sent.append(world.now)
        return "ok"

    models, _ = applied(
        tmp_path, limited, candidate_models=[MISTRAL], rate_throttle=throttle
    )
    began = world.now
    assert loop(models, MISTRAL, 100) == {"mistral": 100}
    assert world.now - began < 600.0  # five windows of a minute, and some slack


@pytest.mark.parametrize("throttle", [True, False])
@pytest.mark.parametrize("max_tokens", [100, 1000, 8000])
def test_a_connection_that_is_lost_for_five_seconds(
    world: World, tmp_path: Path, throttle: bool, max_tokens: int
) -> None:
    """Fails if a short loss costs a program its prompts for half a minute.

    0.8.0 answered 26 of 60 prompts, the first version of failover 11.
    """
    start = world.now

    def blip(request: Request) -> Outcome:
        if 10.0 < world.now - start < 15.0:
            return world.after(
                0.05, TransientError("could not connect", connection=True)
            )
        return world.after(1.0)

    models, _ = applied(
        tmp_path, blip, candidate_models=[OPENAI], rate_throttle=throttle
    )
    assert loop(models, OPENAI, 60, max_tokens=max_tokens) == {"openai": 60}


@pytest.mark.parametrize("seconds", [5.0, 25.0])
def test_a_short_loss_of_the_internet(
    world: World, tmp_path: Path, seconds: float
) -> None:
    """Fails if a loop with three providers gives up a prompt for a short loss."""
    start = world.now

    def blip(request: Request) -> Outcome:
        if 10.0 < world.now - start < 10.0 + seconds:
            return world.after(
                0.05, TransientError("could not connect", connection=True)
            )
        return world.after(1.0)

    models, _ = applied(tmp_path, blip, rate_throttle=False)
    assert loop(models, OPENAI, 60)["failed"] == 0


def test_the_internet_is_gone_for_ten_minutes(world: World, tmp_path: Path) -> None:
    """Fails if each call of a loop waits for a minute to find that out again.

    No local model is declared. Each failed call may wait for one host, which rests for
    30 s, and the first one also needs a few seconds to try all three.
    """
    start = world.now

    def answer(request: Request) -> Outcome:
        if world.now - start < 600.0:
            return world.after(
                0.05, TransientError("could not connect", connection=True)
            )
        return world.after(1.0)

    models, _ = applied(tmp_path, answer)
    while world.now - start < 560.0:
        began = world.now
        with pytest.raises(FailoverError, match="could not connect"):
            models.complete("hi", model=OPENAI)
        assert world.now - began < 40.0
    world.now = start + 600.0
    assert loop(models, OPENAI, 10)["failed"] == 0


# ---- a provider that does not answer in time ----


def test_a_call_in_which_every_provider_hangs(world: World, tmp_path: Path) -> None:
    """Fails if the six models of a call are given their 160 s twice."""

    def hang(request: Request) -> Outcome:
        late = TransientError("timed out", timed_out=True)
        return world.after(request.timeout, late)

    models, transport = applied(tmp_path, hang, rate_throttle=False)
    began = world.now
    with pytest.raises(FailoverError):
        models.complete("hi", model=OPENAI, max_tokens=1000)
    assert world.now - began == 6 * 160.0
    assert len(transport.requests) == 6


@pytest.mark.parametrize("strategy", ["cheapest", "general_skill_then_price"])
@pytest.mark.parametrize(
    ("throttle", "hangs", "minutes"), [(True, 5, 30.0), (False, 4, 20.0)]
)
def test_a_provider_that_hangs(
    world: World,
    tmp_path: Path,
    strategy: str,
    throttle: bool,
    hangs: int,
    minutes: float,
) -> None:
    """Fails if a loop goes back to a provider that hangs every half a minute.

    Without trouble the 100 prompts take 14 minutes with the throttle, and 8 without.
    A time-out is 160 s, and the model then rests for as long. The first version of
    failover hung 17 times for ten minutes each. By skill, the models of the provider
    that hangs are the best eight, which must not cost eight time-outs.
    """
    skills = {f"openai/m{n}": {"general": 0.9} for n in range(8)}

    def answer(request: Request) -> Outcome:
        if request.model.startswith("openai/"):
            late = TransientError("timed out", timed_out=True)
            return world.after(request.timeout, late)
        return world.after(5.0)

    models, transport = applied(
        tmp_path,
        answer,
        rate_throttle=throttle,
        selection_strategy=strategy,
        model_scores=skills,
    )
    began = world.now
    assert loop(models, OPENAI, 100, max_tokens=1000) == {"mistral": 100}
    asked = [name for name in transport.models if name.startswith("openai/")]
    assert asked == [OPENAI] * hangs
    assert world.now - began <= minutes * 60.0


# ---- a program that names one model, or a few ----


@pytest.mark.parametrize("throttle", [True, False])
@pytest.mark.parametrize("pause", [0.0, 1.0])
@pytest.mark.parametrize("model", [OPENAI, LOCAL])
def test_one_hang_costs_a_program_with_one_model_one_prompt(
    world: World, tmp_path: Path, model: str, pause: float, throttle: bool
) -> None:
    """Fails if every prompt is lost until the model has rested for its time-out.

    The model hangs once and is well again. It rests for 160 s, or for 600 s if it is
    local, and a call waits for at most 60 s. 0.8.0 answered 99 of 100 prompts, the first
    versions of failover 9.
    """
    world.box_is_up = True

    def answer(request: Request) -> Outcome:
        world.now += pause
        if len(transport.requests) == 10:
            late = TransientError("timed out", timed_out=True)
            return world.after(request.timeout, late)
        return world.after(1.0)

    models, transport = applied(
        tmp_path,
        answer,
        candidate_models=[model],
        local_endpoints=[BOX],
        rate_throttle=throttle,
    )
    seen = loop(models, model, 100, max_tokens=1000)
    assert seen == {model.rpartition("/")[0]: 99, "failed": 1}
    assert len(transport.requests) == 100


@pytest.mark.parametrize("throttle", [True, False])
@pytest.mark.parametrize("names", [1, 3])
def test_a_prompt_that_every_named_model_rejects_costs_only_itself(
    world: World, tmp_path: Path, names: int, throttle: bool
) -> None:
    """Fails if one bad prompt takes the good ones of the next minute with it.

    0.8.0 answered 99 of 100 prompts, the first versions of failover 9.
    """

    def answer(request: Request) -> Outcome:
        bad = request.messages[0]["content"] == "bad"
        return world.after(1.0, RequestRejectedError("HTTP 400") if bad else "ok")

    models, transport = applied(
        tmp_path,
        answer,
        candidate_models=[f"openai/m{n}" for n in range(names)],
        rate_throttle=throttle,
    )
    assert loop(models, OPENAI, 9) == {"openai": 9}
    with pytest.raises(FailoverError) as caught:
        models.complete("bad", model=OPENAI)
    assert len(caught.value.attempts) == names
    assert loop(models, OPENAI, 90) == {"openai": 90}
    assert len(transport.requests) == 99 + names


@pytest.mark.parametrize("max_tokens", [1000, 4000])
def test_a_model_that_rejects_everything_does_not_keep_a_healthy_one_out(
    world: World, tmp_path: Path, max_tokens: int
) -> None:
    """Fails if the early request goes to the same model on call after call.

    Of two named models, the first rejects each prompt, and the second hangs once, on
    the first prompt. Three calls fail: that one; the next, as the first model is usable
    again by then; and one whose early request goes to the first model, which is back
    sooner. Then it is the turn of the second. Before, no call was answered.
    """

    def answer(request: Request) -> Outcome:
        world.now += 1.0
        if request.model == OPENAI:
            return RequestRejectedError("HTTP 400: missing header")
        if transport.models.count(MISTRAL) == 1:
            late = TransientError("timed out", timed_out=True)
            return world.after(request.timeout, late)
        return "ok"

    models, transport = applied(
        tmp_path, answer, candidate_models=[OPENAI, MISTRAL], rate_throttle=False
    )
    seen = loop(models, OPENAI, 100, max_tokens=max_tokens)
    assert seen == {"mistral": 97, "failed": 3}


def test_a_healthy_model_is_not_put_behind_one_that_hangs(
    world: World, tmp_path: Path
) -> None:
    """Fails if a model that answers an early request loses its turn for it.

    Every 10th prompt is rejected, which rests the first model. The second one hangs for
    good. Only the ten bad prompts may be lost; the next good one is asked early, and is
    for the first model each time. Before, 86 were answered.
    """

    def answer(request: Request) -> Outcome:
        if request.model == MISTRAL:
            late = TransientError("timed out", timed_out=True)
            return world.after(request.timeout, late)
        bad = request.messages[0]["content"] == "bad"
        return world.after(1.0, RequestRejectedError("HTTP 400") if bad else "ok")

    models, _ = applied(
        tmp_path, answer, candidate_models=[OPENAI, MISTRAL], rate_throttle=False
    )
    lost = []
    for n in range(100):
        world.now += 1.0
        try:
            models.complete("bad" if n % 10 == 5 else "hi", model=OPENAI)
        except FailoverError:
            lost.append(n)
    assert lost == [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]


def test_a_server_that_hangs_and_is_then_started_again(
    world: World, tmp_path: Path
) -> None:
    """Fails if a loop burns through its prompts while its only server starts.

    The server takes one prompt, never answers it, and is down for 20 s after that. The
    next call finds it down at once. The one after that has to wait for it, although the
    rest for the time-out would be too long to wait for.
    """
    down_until = [math.inf]
    world.box_is_up = True

    def answer(request: Request) -> Outcome:
        if len(transport.requests) == 10:
            late = TransientError("timed out", timed_out=True)
            world.now += request.timeout
            down_until[0] = world.now + 20.0
            return late
        if len(transport.requests) > 10 and world.now < down_until[0]:
            lost = TransientError("could not connect", connection=True)
            return world.after(0.05, lost)
        return world.after(1.0)

    models, transport = applied(
        tmp_path, answer, candidate_models=[LOCAL], local_endpoints=[BOX]
    )
    assert loop(models, LOCAL, 100) == {"local:box": 98, "failed": 2}


def test_a_local_model_that_hung_is_asked_though_litellm_is_missing(
    world: World, tmp_path: Path
) -> None:
    """Fails if remote models that nothing was sent to keep the local one unasked."""
    world.box_is_up = True

    def answer(request: Request) -> Outcome:
        if request.host is None or not request.host.is_local:
            return ImportError("LiteLLM is needed to send to remote models")
        local = [name for name in transport.models if name == LOCAL]
        if len(local) == 10:
            late = TransientError("timed out", timed_out=True)
            return world.after(request.timeout, late)
        return world.after(1.0)

    models, transport = applied(tmp_path, answer, local_endpoints=[BOX])
    assert loop(models, LOCAL, 100) == {"local:box": 99, "failed": 1}


@pytest.mark.parametrize(
    "error",
    [
        AccountError("HTTP 401: bad key"),
        ModelUnavailableError("HTTP 404: no such model"),
        RateLimitedError("HTTP 429: slow down", retry_after=300.0),
    ],
    ids=lambda error: error.kind,
)
def test_a_provider_that_wants_to_be_left_alone_is_not_asked_again(
    world: World, tmp_path: Path, error: TransportError
) -> None:
    """Fails if a loop goes on asking with a refused key, or during a long pause."""

    def answer(request: Request) -> Outcome:
        return world.after(1.0, error)

    models, transport = applied(tmp_path, answer, candidate_models=[OPENAI])
    assert loop(models, OPENAI, 20) == {"failed": 20}
    assert transport.models == [OPENAI]


# ---- a provider, or something before it, that refuses everything ----


def test_a_provider_that_rejects_every_request(world: World, tmp_path: Path) -> None:
    """Fails if the eight cheapest models, all of one provider, use up the call.

    A call every 5 s for ten minutes, so that the models are usable again and again.
    """

    def answer(request: Request) -> Outcome:
        if request.model.startswith("mistral/"):
            return world.after(0.2, RequestRejectedError("HTTP 400: missing header"))
        return world.after(5.0)

    models, _ = applied(tmp_path, answer, rate_throttle=False)
    assert models.model == MISTRAL
    assert loop(models, None, 120) == {"openai": 120}


@pytest.mark.parametrize(
    "error",
    [
        ModelUnavailableError("HTTP 403: blocked by policy"),
        RequestRejectedError("unreadable answer"),
    ],
    ids=["403", "sign-in page"],
)
@pytest.mark.parametrize("places", [6, 3])
def test_a_firewall_in_front_of_every_provider(
    world: World, tmp_path: Path, error: TransportError, places: int
) -> None:
    """Fails if the local model has to wait until every remote one has been refused.

    It has no skill of its own, so it ranks last. The last place is kept for it, even
    if there are no more places than providers.
    """
    world.box_is_up = True
    skills = {f"{host}/m{n}": {"general": 0.9} for host in HOSTS for n in range(8)}

    def answer(request: Request) -> Outcome:
        local = request.host is not None and request.host.is_local
        return world.after(5.0, "ok" if local else error)

    models, transport = applied(
        tmp_path,
        answer,
        local_endpoints=[BOX],
        rate_throttle=False,
        max_failover_candidates=places,
        selection_strategy="general_skill_then_price",
        model_scores=skills,
    )
    assert loop(models, OPENAI, 100) == {"local:box": 100}
    # Each provider is asked at most once in a call, and only a few models in all.
    assert len(transport.requests) <= 100 * min(len(HOSTS) + 1, places)


# ---- a local server that comes up late ----


@pytest.mark.parametrize("strict", [True, False])
def test_a_local_server_that_comes_up_an_hour_later(
    world: World, tmp_path: Path, strict: bool
) -> None:
    """Fails if a program that began without its local server cannot fall back on it.

    An hour of work, then the server comes up, and then the internet is lost.
    """
    lost = [False]

    def answer(request: Request) -> Outcome:
        if request.host is not None and request.host.is_local:
            return world.after(5.0)
        if lost[0]:
            return world.after(
                0.1, TransientError("could not connect", connection=True)
            )
        return world.after(5.0)

    models, _ = applied(
        tmp_path, answer, local_endpoints=[BOX], only_cleared_models=strict
    )
    assert loop(models, OPENAI, 20) == {"openai": 20}
    world.now += 3600.0
    world.box_is_up = True
    lost[0] = True
    assert loop(models, OPENAI, 20) == {"local:box": 20}
    lost[0] = False
    world.now += 60.0
    assert loop(models, OPENAI, 20) == {"openai": 20}


def test_a_late_local_server_answers_while_every_provider_rests(
    world: World, tmp_path: Path
) -> None:
    """Fails if a call waits for a provider, or gives up, before it looks for the server.

    Each provider asked for a pause of five minutes. The first look is a minute old.
    """
    busy = RateLimitedError("HTTP 429: slow down", retry_after=300.0)

    def answer(request: Request) -> Outcome:
        local = request.host is not None and request.host.is_local
        return world.after(1.0, "ok" if local else busy)

    names = [f"{host}/m0" for host in HOSTS]
    models, transport = applied(
        tmp_path, answer, local_endpoints=[BOX], rate_throttle=False
    )
    for name in names:
        models._cooldowns.cool_model(name, 30.0, "rate limited", "slow down")
    for host in HOSTS:
        models._cooldowns.cool_host(host, 300.0, "rate limited", "slow down")
    world.now += 61.0
    world.box_is_up = True

    done = models.complete("hi", model=OPENAI)

    assert done.model == LOCAL
    assert transport.models == [LOCAL]
    assert done.seconds == 1.0
