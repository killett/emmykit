"""Tests of the engine that tries one model after another."""

from __future__ import annotations

import logging
import math
import pickle
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

import pytest

from emmykit.llm.failover import (
    Attempt,
    Cooldowns,
    FailoverError,
    NotReadyError,
    Rest,
    run_failover,
)
from emmykit.llm.transport import (
    AccountError,
    ContextTooLongError,
    ModelUnavailableError,
    RateLimitedError,
    Reply,
    RequestRejectedError,
    TransientError,
    TransportError,
)

PROMPT = "Summarise the salinity record of the northern mooring."

# How long each request takes on the fake clock.
TOOK = 2.0

# A longest wait with time for two retries, but not for any model to come back.
SHORT = 5.0


class World:
    """Models that answer by script, and a clock that moves only when told.

    Attributes:
        now: The time on the clock.
        cooldowns: Cooldowns that run on this clock.
        asked: The model of each request, in order.
        slept: The length of each wait, in order.
        offered: The candidates that the engine took from the iterator.
        took: How long each request takes.
    """

    def __init__(self, script: Mapping[str, Sequence[BaseException | str]]) -> None:
        """Set up the models.

        Args:
            script: Model -> what each request to it gives: an exception to
                raise, or the text of a reply. One more request is a mistake.
        """
        self.now = 1000.0
        self.cooldowns = Cooldowns(self.clock)
        self.asked: list[str] = []
        self.slept: list[float] = []
        self.offered: list[str] = []
        self.took = TOOK
        self._script = {model: list(answers) for model, answers in script.items()}

    def clock(self) -> float:
        """Read the clock.

        Returns:
            The time, in seconds.
        """
        return self.now

    def sleep(self, seconds: float) -> None:
        """Move the clock instead of waiting.

        Args:
            seconds: How far.
        """
        self.slept.append(seconds)
        self.now += seconds

    def attempt(self, model: str) -> Reply:
        """Make one request.

        Args:
            model: The model to ask.

        Returns:
            The scripted reply.
        """
        self.asked.append(model)
        self.now += self.took
        answers = self._script[model]
        assert answers, f"{model} was asked once more than expected"
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return Reply(text=answer)

    def offer(self, candidates: Iterable[tuple[str, str]]) -> Iterator[tuple[str, str]]:
        """Hand out candidates one at a time and note each.

        Args:
            candidates: The candidates.

        Yields:
            Each candidate.
        """
        for model, host in candidates:
            self.offered.append(model)
            yield model, host

    def run(
        self,
        *candidates: tuple[str, str],
        max_candidates: int = 6,
        retries: int = 2,
        max_wait: float = 60.0,
        random: float = 1.0,
        prepare: Callable[[str, float], float] | None = None,
        last_resort: Iterable[tuple[str, str]] = (),
    ) -> tuple[str, Reply, tuple[Attempt, ...]]:
        """Run the engine in this world.

        Args:
            *candidates: Model and host of each candidate.
            max_candidates: Passed on.
            retries: Passed on.
            max_wait: Passed on.
            random: What the random number generator always gives.
            prepare: Passed on.
            last_resort: Passed on; what is taken from it is offered too.

        Returns:
            What the engine returns.
        """
        return run_failover(
            self.offer(candidates),
            self.attempt,
            cooldowns=self.cooldowns,
            max_candidates=max_candidates,
            retries=retries,
            max_wait=max_wait,
            sleep=self.sleep,
            clock=self.clock,
            rng=lambda: random,
            prepare=prepare,
            last_resort=self.offer(last_resort),
        )


def _outcomes(attempts: Iterable[Attempt]) -> list[tuple[str, str]]:
    """List who was asked and what came of it.

    Args:
        attempts: The attempts.

    Returns:
        Model and outcome of each.
    """
    return [(attempt.model, attempt.outcome) for attempt in attempts]


A = ("one/a", "one")
B = ("one/b", "one")
C = ("two/c", "two")


# --- Each kind of failure ---


def test_a_stated_delay_is_waited_for() -> None:
    """Fails if the delay is replaced by a backoff, or if another model is asked."""
    world = World({"one/a": [RateLimitedError("slow", retry_after=7.5), "pong"]})

    model, reply, attempts = world.run(A, C)

    assert (model, reply.text) == ("one/a", "pong")
    assert world.slept == [7.5]
    assert _outcomes(attempts) == [("one/a", "rate limited"), ("one/a", "ok")]
    assert world.cooldowns.model_left("one/a") == 0.0


def test_a_rate_limit_without_a_delay_backs_off_and_cools_for_a_minute() -> None:
    """Fails if it is not asked again, or if the default cooldown is not 60 s."""
    world = World({"one/a": [RateLimitedError("slow")] * 3, "two/c": ["pong"]})

    model, _, _ = world.run(A, C)

    assert model == "two/c"
    assert world.asked == ["one/a"] * 3 + ["two/c"]
    assert world.slept == [1.0, 2.0]
    # Two seconds of the minute went into the request to the second model.
    assert world.cooldowns.model_left("one/a") == 60.0 - TOOK
    assert world.cooldowns.host_left("one") == 0.0


@pytest.mark.parametrize(
    ("stated", "slept", "cooled"),
    [
        ([5.0, 8.0, 9.0], [5.0, 8.0], 9.0),
        ([5.0, None, None], [5.0, 2.0], 5.0),
        ([None, None, 9.0], [1.0, 2.0], 9.0),
        ([9.0, 8.0, 5.0], [9.0, 8.0], 5.0),
    ],
    ids=["all stated", "first stated", "last stated", "last is shortest"],
)
def test_a_used_up_rate_limit_cools_for_the_last_stated_delay(
    stated: list[float | None], slept: list[float], cooled: float
) -> None:
    """Fails if the first or longest delay is used, or 60 s although one is known."""
    errors = [RateLimitedError("slow", retry_after=delay) for delay in stated]
    world = World({"one/a": errors, "two/c": ["pong"]})

    world.run(A, C)

    assert world.slept == slept
    assert world.cooldowns.model_left("one/a") == cooled - TOOK


def test_a_stated_delay_outlasts_a_failure_of_another_kind() -> None:
    """Fails if a 5xx in between makes the engine forget what the provider asked."""
    errors = [
        RateLimitedError("slow", retry_after=5.0),
        TransientError("500"),
        RateLimitedError("slow"),
    ]
    world = World({"one/a": errors, "two/c": ["pong"]})

    world.run(A, C)

    assert world.cooldowns.model_left("one/a") == 5.0 - TOOK


def test_an_hour_long_delay_is_not_waited_for() -> None:
    """Fails if the engine sleeps for it, or forgets it after a minute."""
    world = World(
        {"one/a": [RateLimitedError("slow", retry_after=3600.0)], "one/b": ["pong"]}
    )

    model, _, attempts = world.run(A, B)

    assert model == "one/b"  # only the model cools, not its host
    assert world.slept == []
    assert _outcomes(attempts) == [("one/a", "rate limited"), ("one/b", "ok")]
    assert world.cooldowns.model_left("one/a") == 3600.0 - TOOK


@pytest.mark.parametrize(("delay", "slept"), [(60.0, [60.0]), (60.5, [])])
def test_the_longest_delay_that_is_waited_for(delay: float, slept: list[float]) -> None:
    """Fails if a delay of exactly ``max_wait`` is refused, or a longer one cut."""
    world = World(
        {
            "one/a": [RateLimitedError("slow", retry_after=delay), "pong"],
            "two/c": ["pong"],
        }
    )

    world.run(A, C, max_wait=60.0)

    assert world.slept == slept


@pytest.mark.parametrize(
    ("stated", "slept", "cooled"),
    [
        ([60.0, 60.0], [60.0], 60.0),
        ([30.0, 30.0, 30.0], [30.0, 30.0], 30.0),
        ([40.0, 20.5], [40.0], 20.5),
        ([58.5, None, None], [58.5, 1.0], 58.5),
    ],
    ids=["one", "two", "a longer sum", "with a backoff"],
)
def test_the_waits_for_a_model_add_up_to_at_most_the_longest_wait(
    stated: list[float | None], slept: list[float], cooled: float
) -> None:
    """Fails if only each single wait is limited, or if the last one is cut short."""
    errors = [RateLimitedError("slow", retry_after=delay) for delay in stated]
    world = World({"one/a": errors, "two/c": ["pong"]})

    world.run(A, C, retries=5, max_wait=60.0, random=0.0)

    assert world.slept == slept
    assert world.cooldowns.model_left("one/a") == cooled - TOOK


def test_each_model_has_its_own_time_to_wait() -> None:
    """Fails if the waits for one model leave none for the next."""
    limited = RateLimitedError("slow", retry_after=60.0)
    world = World({"one/a": [limited, limited], "two/c": [limited, "pong"]})

    model, _, _ = world.run(A, C, max_wait=60.0)

    assert model == "two/c"
    assert world.slept == [60.0, 60.0]


@pytest.mark.parametrize("max_wait", [-1.0, math.nan])
def test_a_longest_wait_that_makes_no_sense_counts_as_zero(max_wait: float) -> None:
    """Fails if a retry waits for a negative time, or if any delay is waited for."""
    world = World(
        {
            "one/a": [TransientError("500"), RateLimitedError("slow", retry_after=1.0)],
            "two/c": ["pong"],
        }
    )

    model, _, _ = world.run(A, C, max_wait=max_wait)

    assert model == "two/c"
    assert world.asked == ["one/a", "one/a", "two/c"]
    assert world.slept == [0.0]


def test_a_refused_account_cools_the_host() -> None:
    """Fails if the key is tried again, on this model or on the host's others."""
    world = World({"one/a": [AccountError("bad key")], "two/c": ["pong"]})

    model, _, attempts = world.run(A, B, C)

    assert model == "two/c"
    assert world.asked == ["one/a", "two/c"]
    assert world.slept == []
    assert _outcomes(attempts) == [("one/a", "account refused"), ("two/c", "ok")]
    assert world.cooldowns.host_left("one") == 600.0 - TOOK


def test_an_unavailable_model_is_out_for_the_session() -> None:
    """Fails if it is asked again, ever, or if its host pays for it."""
    world = World({"one/a": [ModelUnavailableError("gone")], "one/b": ["pong"]})

    model, _, attempts = world.run(A, B)

    assert model == "one/b"
    assert world.slept == []
    assert _outcomes(attempts) == [("one/a", "model unavailable"), ("one/b", "ok")]
    assert world.cooldowns.model_left("one/a") == math.inf


def test_a_prompt_that_is_too_long_costs_the_model_nothing() -> None:
    """Fails if the prompt is sent again, or if a shorter one would be refused."""
    world = World({"one/a": [ContextTooLongError("too long")], "one/b": ["pong"]})

    model, _, attempts = world.run(A, B)

    assert model == "one/b"
    assert world.slept == []
    assert _outcomes(attempts) == [("one/a", "prompt too long"), ("one/b", "ok")]
    assert world.cooldowns.model_left("one/a") == 0.0
    assert world.cooldowns.host_left("one") == 0.0


def test_a_temporary_failure_is_tried_again_and_cools_the_model() -> None:
    """Fails without the retries, or if a 5xx puts the whole host aside."""
    world = World({"one/a": [TransientError("500")] * 3, "one/b": ["pong"]})

    model, _, attempts = world.run(A, B)

    assert model == "one/b"
    assert world.slept == [1.0, 2.0]
    assert _outcomes(attempts) == [("one/a", "temporary failure")] * 3 + [
        ("one/b", "ok")
    ]
    assert world.cooldowns.model_left("one/a") == 30.0 - TOOK
    assert world.cooldowns.host_left("one") == 0.0


def test_a_timeout_is_not_tried_again() -> None:
    """Fails if a request that already took minutes is repeated."""
    world = World(
        {"one/a": [TransientError("slow", timed_out=True)], "one/b": ["pong"]}
    )

    model, _, _ = world.run(A, B)

    assert model == "one/b"
    assert world.slept == []
    assert world.cooldowns.model_left("one/a") == 30.0 - TOOK


@pytest.mark.parametrize("connection", [False, True])
@pytest.mark.parametrize(
    ("took", "rest"), [(2.0, 30.0), (30.5, 30.5), (160.0, 160.0), (900.0, 600.0)]
)
def test_a_model_that_timed_out_rests_for_as_long_as_it_took(
    took: float, rest: float, connection: bool
) -> None:
    """Fails if a program goes back to a provider that hangs every half a minute.

    If not even a connection was made, the same holds for the host.
    """
    late = TransientError("late", timed_out=True, connection=connection)
    world = World({"one/a": [late]})
    world.took = took

    with pytest.raises(FailoverError):
        world.run(A, max_wait=0.0)

    assert world.cooldowns.model_left("one/a") == rest
    assert world.cooldowns.host_left("one") == (rest if connection else 0.0)


def test_a_slow_failure_is_not_a_time_out() -> None:
    """Fails if a provider that was slow to say 500 is left alone for minutes."""
    world = World({"one/a": [TransientError("500")]})
    world.took = 160.0

    with pytest.raises(FailoverError):
        world.run(A, retries=0, max_wait=0.0)

    assert world.cooldowns.model_left("one/a") == 30.0


def test_a_host_that_lets_connecting_time_out_is_asked_once() -> None:
    """Fails if minutes of waiting are repeated, or if the host stays in use."""
    error = TransientError("no answer", connection=True, timed_out=True)
    world = World({"one/a": [error], "two/c": ["pong"]})

    model, _, _ = world.run(A, B, C, max_candidates=1)

    assert model == "two/c"
    assert world.asked == ["one/a", "two/c"]
    assert world.slept == []
    assert world.cooldowns.model_left("one/a") == 30.0 - TOOK
    assert world.cooldowns.host_left("one") == 30.0 - TOOK


@pytest.mark.parametrize(
    ("connection", "host_left"),
    [([False, True], 30.0 - TOOK), ([True, False], 0.0)],
    ids=["last", "first only"],
)
def test_the_last_failure_decides_whether_the_host_cools(
    connection: list[bool], host_left: float
) -> None:
    """Fails if a host that answered in the end counts as unreachable."""
    errors = [TransientError("down", connection=lost) for lost in connection]
    world = World({"one/a": errors, "two/c": ["pong"]})

    world.run(A, C, retries=1)

    assert world.cooldowns.model_left("one/a") == 30.0 - TOOK
    assert world.cooldowns.host_left("one") == host_left


def test_a_rejected_request_is_not_repeated() -> None:
    """Fails if it is sent again, or if the model does not cool for 60 s."""
    world = World({"one/a": [RequestRejectedError("no")], "one/b": ["pong"]})

    model, _, attempts = world.run(A, B)

    assert model == "one/b"
    assert world.slept == []
    assert _outcomes(attempts) == [("one/a", "request rejected"), ("one/b", "ok")]
    assert world.cooldowns.model_left("one/a") == 60.0 - TOOK


def test_a_kind_of_failure_that_the_table_lacks() -> None:
    """Fails if a new error class is retried, or leaves its model in use."""

    class NewError(TransportError):
        kind = "something new"

    world = World({"one/a": [NewError("what")], "one/b": ["pong"]})

    _, _, attempts = world.run(A, B)

    assert _outcomes(attempts) == [("one/a", "something new"), ("one/b", "ok")]
    assert world.cooldowns.model_left("one/a") == 60.0 - TOOK


def test_the_retries_are_shared_by_all_kinds_of_failure() -> None:
    """Fails if a change of kind starts the count, or the backoff, again."""
    errors = [TransientError("500"), RateLimitedError("slow"), TransientError("500")]
    world = World({"one/a": errors, "two/c": ["pong"]})

    world.run(A, C, retries=2)

    assert world.slept == [1.0, 2.0]
    assert world.cooldowns.model_left("one/a") == 30.0 - TOOK


@pytest.mark.parametrize(
    ("random", "max_wait", "slept"),
    [
        (0.0, 60.0, [0.5, 1.0, 2.0, 4.0, 8.0]),
        (0.5, 60.0, [0.75, 1.5, 3.0, 6.0, 12.0]),
        (1.0, 60.0, [1.0, 2.0, 4.0, 8.0, 16.0]),
        # The third wait is half of three seconds, not of four.
        (0.0, 3.0, [0.5, 1.0, 1.5]),
    ],
)
def test_the_backoff_doubles_up_to_the_longest_wait(
    random: float, max_wait: float, slept: list[float]
) -> None:
    """Fails if a wait leaves the range from half the bound to all of it."""
    errors = [TransientError("500")] * (len(slept) + 1)
    world = World({"one/a": errors, "two/c": ["pong"]})

    world.run(A, C, retries=5, max_wait=max_wait, random=random)

    assert world.slept == slept


# --- Which candidates are tried ---


def test_a_dead_host_is_not_asked_through_its_other_models() -> None:
    """Fails if a host that cannot be reached is asked once for every model."""
    world = World(
        {"one/a": [TransientError("down", connection=True)], "two/c": ["pong"]}
    )

    model, _, _ = world.run(A, B, C, retries=0)

    assert model == "two/c"
    assert world.asked == ["one/a", "two/c"]
    assert world.cooldowns.host_left("one") == 30.0 - TOOK


@pytest.mark.parametrize(("hosts", "models"), [(3, 3), (8, 1), (8, 3)])
def test_an_outage_reaches_the_local_model_whatever_its_rank(
    hosts: int, models: int
) -> None:
    """Fails if dead hosts, or their models, use up the places before a local one."""
    remote = [(f"h{h}/{m}", f"h{h}") for h in range(hosts) for m in range(models)]
    script: dict[str, Sequence[BaseException | str]] = {
        model: [TransientError("down", connection=True)] for model, _ in remote
    }
    world = World({**script, "local:box/m": ["pong"]})

    model, _, attempts = world.run(
        *remote, ("local:box/m", "local:box"), max_candidates=6, retries=0
    )

    assert model == "local:box/m"
    assert _outcomes(attempts) == [
        *((f"h{h}/0", "temporary failure") for h in range(hosts)),
        ("local:box/m", "ok"),
    ]


@pytest.mark.parametrize(
    ("connection", "asked"),
    [([False, True], ["one/a", "one/a", "two/c"]), ([True, False], ["one/a", "one/a"])],
    ids=["last", "first only"],
)
def test_the_last_failure_decides_whether_a_model_takes_a_place(
    connection: list[bool], asked: list[str]
) -> None:
    """Fails if an earlier failure decides, or if the last one is ignored."""
    errors = [TransientError("down", connection=lost) for lost in connection]
    world = World({"one/a": errors, "two/c": [AccountError("bad key")]})

    with pytest.raises(FailoverError):
        world.run(
            A, C, ("three/d", "three"), max_candidates=1, retries=1, max_wait=SHORT
        )

    assert world.asked == asked


@pytest.mark.parametrize(
    "error",
    [
        RateLimitedError("slow", retry_after=3600.0),
        AccountError("bad key"),
        ModelUnavailableError("gone"),
        ContextTooLongError("long"),
        TransientError("slow", timed_out=True),
        TransientError("500"),
        RequestRejectedError("no"),
    ],
    ids=lambda error: f"{error.kind}: {error}",
)
def test_every_other_failure_takes_a_place(error: TransportError) -> None:
    """Fails if a request that reached a provider does not count."""
    world = World({"one/a": [error]})

    with pytest.raises(FailoverError):
        world.run(A, C, max_candidates=1, retries=0, max_wait=SHORT)

    assert world.asked == ["one/a"]


@pytest.mark.parametrize(
    "error",
    [
        RateLimitedError("slow", retry_after=60.0),
        RateLimitedError("slow"),
        TransientError("503"),
        TransientError("slow", timed_out=True),
        RequestRejectedError("400"),
        ModelUnavailableError("403"),
    ],
    ids=["delay stated", "no delay", "5xx", "timeout", "rejected", "unavailable"],
)
def test_one_provider_in_trouble_does_not_use_up_the_places(
    error: TransportError,
) -> None:
    """Fails if a second provider waits behind six models of the first.

    A provider can refuse everything it is sent, whatever the kind of failure.
    """
    one = [(f"one/m{n}", "one") for n in range(6)]
    world = World({"one/m0": [error] * 3, "two/c": ["pong"]})

    model, _, _ = world.run(*one, C, ("local:box/m", "local:box"), max_candidates=6)

    assert model == "two/c"
    assert set(world.asked) == {"one/m0", "two/c"}
    assert world.offered == [name for name, _ in one] + ["two/c"]


@pytest.mark.parametrize(
    ("places", "asked"),
    [
        (6, ["one/a", "two/c", "three/f", "one/b", "two/e", "one/d"]),
        (4, ["one/a", "two/c", "three/f", "one/b"]),
        (3, ["one/a", "two/c", "three/f"]),
    ],
)
def test_candidates_put_off_are_tried_in_their_order_when_nothing_else_is_left(
    places: int, asked: list[str]
) -> None:
    """Fails if they are dropped, sorted by host, put off again or not counted."""
    world = World(
        {
            "one/a": [RateLimitedError("slow")],
            "one/b": [RateLimitedError("slow")],
            "one/d": [RequestRejectedError("no")],
            "two/c": [TransientError("500")],
            "two/e": [RequestRejectedError("no")],
            "three/f": [RequestRejectedError("no")],
        }
    )

    with pytest.raises(FailoverError):
        world.run(
            A,
            B,
            C,
            B,
            ("two/e", "two"),
            ("one/d", "one"),
            ("three/f", "three"),
            max_candidates=places,
            retries=0,
            max_wait=SHORT,
        )

    assert world.asked == asked


def test_a_prompt_that_is_too_long_does_not_put_the_host_off() -> None:
    """Fails if a model with a small window costs its host the turn of a larger one."""
    world = World({"one/a": [ContextTooLongError("long")], "one/b": ["pong"]})

    model, _, _ = world.run(A, B, C)

    assert model == "one/b"
    assert world.offered == ["one/a", "one/b"]


def test_a_candidate_of_a_cooling_host_is_skipped_and_not_put_off() -> None:
    """Fails if it is asked at the end, although its host was refused for minutes."""
    world = World(
        {
            "one/a": [AccountError("bad key")],
            "two/c": [RequestRejectedError("no")],
        }
    )

    with pytest.raises(FailoverError):
        world.run(A, B, C, retries=0)

    assert world.asked == ["one/a", "two/c"]


def test_a_candidate_put_off_is_skipped_if_it_is_cooling_by_then() -> None:
    """Fails if cooldowns are looked at only when a candidate is read."""
    world = World(
        {
            "one/a": [RateLimitedError("slow")],
            "one/b": [AccountError("no credit")],
            "two/c": [RequestRejectedError("no")],
        }
    )

    with pytest.raises(FailoverError):
        world.run(A, B, ("one/d", "one"), C, retries=0)

    assert world.asked == ["one/a", "two/c", "one/b"]


def test_a_host_is_put_off_for_one_run_only() -> None:
    """Fails if the next run ranks the host's other models last."""
    world = World({"one/a": [TransientError("500")], "two/c": ["pong"]})
    world.run(A, B, C, retries=0)
    world.asked.clear()
    second = World({"one/b": ["pong"]})
    second.cooldowns = world.cooldowns

    model, _, _ = second.run(A, B, C)

    assert model == "one/b"


def test_a_host_that_hangs_is_put_off_until_its_model_is_back() -> None:
    """Fails if each run hangs on another model of the host, or if they are dropped.

    The model that is asked for is asked, whatever its host did. ``one/a`` rests for the
    100 s that it took. Then the host has its rank again.
    """
    late = TransientError("late", timed_out=True)
    world = World({"one/a": [late], "one/b": ["pong"] * 3, "two/c": ["pong"]})
    world.took = 100.0
    with pytest.raises(FailoverError):
        world.run(A, max_wait=0.0)
    world.took = 1.0
    world.asked.clear()

    assert world.run(A, B, C)[0] == "two/c"
    assert world.run(B, C)[0] == "one/b"
    assert world.run(A, B)[0] == "one/b"
    world.now += 100.0
    world.cooldowns.cool_model("one/a", 5.0)
    assert world.run(A, B, C)[0] == "one/b"


def test_a_bad_key_is_not_tried_again_on_the_next_run() -> None:
    """Fails if a run forgets what an earlier one learned about a provider."""
    world = World({"one/a": [AccountError("bad key")], "two/c": ["pong", "pong"]})
    world.run(A, C)
    world.asked.clear()

    model, _, attempts = world.run(A, C)

    assert model == "two/c"
    assert world.asked == ["two/c"]
    assert _outcomes(attempts) == [("two/c", "ok")]


def test_a_cooldown_ends_by_itself() -> None:
    """Fails if a model stays out after its time, or comes back too early."""
    world = World(
        {"one/a": [RequestRejectedError("no"), "pong"], "two/c": ["pong", "pong"]}
    )
    world.run(A, C)

    world.now += 60.0 - TOOK - 0.5
    assert world.run(A, C)[0] == "two/c"

    world.now += 0.5
    assert world.run(A, C)[0] == "one/a"


def test_a_success_does_not_clear_other_cooldowns() -> None:
    """Fails if one good answer sends the next call back to a refused account."""
    world = World({"two/c": ["pong"]})
    world.cooldowns.cool_model("one/b", 500.0)
    world.cooldowns.cool_host("one", 600.0)

    world.run(A, C)

    assert world.cooldowns.model_left("one/b") == 500.0 - TOOK
    assert world.cooldowns.host_left("one") == 600.0 - TOOK


def test_a_candidate_offered_twice_is_tried_once() -> None:
    """Fails if a model that does not cool down is asked again, or counted twice."""
    world = World({"one/a": [ContextTooLongError("too long")], "two/c": ["pong"]})

    model, _, attempts = world.run(A, A, A, C, max_candidates=2)

    assert model == "two/c"
    assert _outcomes(attempts) == [("one/a", "prompt too long"), ("two/c", "ok")]


def test_the_limit_counts_models_and_not_requests() -> None:
    """Fails if retries use up the places, or if a third model is tried."""
    world = World({"one/a": [TransientError("500")] * 3, "two/c": [AccountError("no")]})

    with pytest.raises(FailoverError) as caught:
        world.run(
            A, C, ("three/d", "three"), max_candidates=2, retries=2, max_wait=SHORT
        )

    assert world.asked == ["one/a"] * 3 + ["two/c"]
    assert len(caught.value.attempts) == 4


def test_a_cooling_candidate_takes_no_place() -> None:
    """Fails if a skipped model, the first one too, is an attempt or is counted."""
    world = World({"two/c": ["pong"]})
    world.cooldowns.cool_model("one/a", 5.0)
    world.cooldowns.cool_model("one/b", 5.0)

    model, _, attempts = world.run(A, B, C, max_candidates=1)

    assert model == "two/c"
    assert _outcomes(attempts) == [("two/c", "ok")]


def test_no_more_candidates_are_read_than_needed() -> None:
    """Fails if the engine makes a list of them, or reads one ahead."""
    answered = World({"one/a": ["pong"]})
    answered.run(A, B, C)
    assert answered.offered == ["one/a"]

    full = World(
        {"one/a": [ContextTooLongError("long")], "one/b": [ContextTooLongError("long")]}
    )
    with pytest.raises(FailoverError):
        full.run(A, B, C, max_candidates=2)
    assert full.offered == ["one/a", "one/b"]


def test_limits_below_the_least_still_ask_the_first_model_once() -> None:
    """Fails if a setting of zero or less means that nothing is sent."""
    world = World({"one/a": [TransientError("500")]})

    with pytest.raises(FailoverError) as caught:
        world.run(A, C, max_candidates=0, retries=-1, max_wait=SHORT)

    assert _outcomes(caught.value.attempts) == [("one/a", "temporary failure")]
    assert world.slept == []


def test_a_limit_of_zero_still_walks_past_an_unreachable_host() -> None:
    """Fails if zero does not mean the same as one."""
    world = World(
        {"one/a": [TransientError("down", connection=True)], "two/c": ["pong"]}
    )

    model, _, _ = world.run(A, C, max_candidates=0, retries=0)

    assert model == "two/c"


# --- The last resort ---

BOX = ("local:box/m", "local:box")


def test_the_last_resort_is_not_looked_at_while_others_answer() -> None:
    """Fails if a call that needs no last resort looks for one, which takes time."""
    world = World({"one/a": [RequestRejectedError("no")], "two/c": ["pong"]})

    world.run(A, C, last_resort=[BOX])

    assert world.offered == ["one/a", "two/c"]


def test_the_last_resort_comes_before_what_was_put_off() -> None:
    """Fails if it has to wait for the other models of providers in trouble."""
    no = RequestRejectedError("no")
    world = World({"one/a": [no], "two/c": [no], "local:box/m": ["pong"]})

    model, _, _ = world.run(A, B, C, last_resort=[BOX])

    assert model == "local:box/m"
    assert world.asked == ["one/a", "two/c", "local:box/m"]


def test_the_last_place_is_kept_for_the_last_resort() -> None:
    """Fails if as many providers in trouble as there are places keep it from its turn."""
    hosts = [(f"h{n}/m", f"h{n}") for n in range(9)]
    refused = ModelUnavailableError("403")
    world = World({**{model: [refused] for model, _ in hosts}, "local:box/m": ["pong"]})

    model, _, _ = world.run(*hosts, max_candidates=6, last_resort=[BOX])

    assert model == "local:box/m"
    assert world.asked == [f"h{n}/m" for n in range(5)] + ["local:box/m"]


@pytest.mark.parametrize(
    ("outcome", "asked"),
    [
        (None, ["one/a", "two/c", "three/d"]),
        (RequestRejectedError("no"), ["one/a", "two/c", "local:box/m"]),
        (
            TransientError("down", connection=True),
            ["one/a", "two/c", "local:box/m", "three/d"],
        ),
    ],
    ids=["none", "rejected", "not reached"],
)
def test_a_last_place_that_is_not_used_goes_to_the_next_candidate(
    outcome: TransportError | None, asked: list[str]
) -> None:
    """Fails if the kept place is lost when there is no last resort, or is used twice."""
    no = RequestRejectedError("no")
    script: dict[str, Sequence[BaseException | str]] = {
        model: [no] for model in ("one/a", "two/c", "three/d")
    }
    if outcome is not None:
        script["local:box/m"] = [outcome]
    world = World(script)

    with pytest.raises(FailoverError):
        world.run(
            A,
            C,
            ("three/d", "three"),
            ("four/e", "four"),
            max_candidates=3,
            retries=0,
            max_wait=SHORT,
            last_resort=[] if outcome is None else [BOX],
        )

    assert world.asked == asked


def test_one_or_two_places_are_not_kept() -> None:
    """Fails if a caller who allows one model gets two, or not the best that is left.

    With two places, the only stand-in would always be the last resort.
    """
    world = World({"one/a": [RequestRejectedError("no")], "two/c": ["pong"] * 2})
    with pytest.raises(FailoverError):
        world.run(A, C, max_candidates=1, last_resort=[BOX])
    assert world.offered == ["one/a"]
    # Now ``one/a`` rests.
    assert world.run(A, C, max_candidates=1, last_resort=[BOX])[0] == "two/c"

    world = World({"one/a": [RequestRejectedError("no")], "two/c": ["pong"]})
    assert world.run(A, C, max_candidates=2, last_resort=[BOX])[0] == "two/c"


def test_the_last_resort_answers_at_once_while_all_others_rest() -> None:
    """Fails if the call waits for a resting model although another one is usable."""
    world = World({"local:box/m": ["pong"]})
    world.cooldowns.cool_model("one/a", 5.0, "temporary failure", "503")
    world.cooldowns.cool_host("two", 600.0, "account refused", "bad key")

    model, _, _ = world.run(A, C, last_resort=[BOX])

    assert model == "local:box/m"
    assert world.slept == []


def test_a_model_is_asked_once_whether_as_a_candidate_or_as_the_last_resort() -> None:
    """Fails if the last resort is asked again, or a resting one is not waited for."""
    no = RequestRejectedError("no")
    world = World({"local:box/m": [no], "local:pc/m": ["pong"], "one/a": [no]})
    world.cooldowns.cool_model("local:pc/m", 9.0, "temporary failure", "503")

    model, _, _ = world.run(BOX, A, last_resort=[BOX, ("local:pc/m", "local:pc")])

    assert model == "local:pc/m"
    assert world.asked == ["local:box/m", "one/a", "local:pc/m"]
    assert world.slept == [9.0 - 2 * TOOK]


# --- Nothing gives up while a usable model is about to be back ---


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """List the warnings that a model is waited for.

    Args:
        caplog: What was logged.

    Returns:
        Their text, in order.
    """
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "waiting" in record.getMessage()
    ]


@pytest.mark.parametrize(
    ("error", "waits"),
    [
        (RateLimitedError("slow"), [60.0]),
        (RateLimitedError("slow", retry_after=12.0), [12.0]),
        (TransientError("503"), [30.0]),
        (TransientError("down", connection=True), [30.0]),
    ],
    ids=["no delay", "delay stated", "5xx", "no connection"],
)
def test_the_only_model_is_waited_for_and_asked_again(
    error: TransportError, waits: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a call gives up although its model is back within a minute."""
    world = World({"one/a": [error, "pong"]})

    model, reply, attempts = world.run(A, retries=0)

    assert (model, reply.text) == ("one/a", "pong")
    assert world.slept == waits
    assert _outcomes(attempts) == [("one/a", error.kind), ("one/a", "ok")]
    [warning] = _warnings(caplog)
    assert "No model answered" in warning
    assert "one/a" in warning and f"{waits[0]:.0f} s" in warning


@pytest.mark.parametrize(
    "error",
    [
        AccountError("bad key"),
        ModelUnavailableError("gone"),
        RequestRejectedError("no"),
        ContextTooLongError("long"),
    ],
    ids=lambda error: error.kind,
)
def test_a_failure_that_does_not_pass_is_not_waited_for(error: TransportError) -> None:
    """Fails if a caller waits a minute to be refused the same way again."""
    world = World({"one/a": [error]})

    with pytest.raises(FailoverError):
        world.run(A, max_wait=1e9)

    assert world.asked == ["one/a"]
    assert world.slept == []


def test_a_rest_from_an_earlier_run_is_waited_for() -> None:
    """Fails if only a model that failed in this very run counts, as in a loop."""
    world = World({"one/a": [RateLimitedError("slow", retry_after=61.0), "pong"]})
    with pytest.raises(FailoverError):
        world.run(A)
    world.now += 40.0

    model, _, attempts = world.run(A)

    assert model == "one/a"
    assert world.slept == [21.0]
    assert _outcomes(attempts) == [("one/a", "ok")]


@pytest.mark.parametrize(
    "error",
    [AccountError("bad key"), ModelUnavailableError("")],
    ids=lambda error: error.kind,
)
def test_an_earlier_refusal_is_not_waited_for(error: TransportError) -> None:
    """Fails if the reason for a rest is forgotten between two runs."""
    world = World({"one/a": [error]})
    for _ in range(2):
        with pytest.raises(FailoverError):
            world.run(A, max_wait=1e9)

    assert world.asked == ["one/a"]
    assert world.slept == []


def test_a_host_that_refused_the_key_keeps_its_models_out() -> None:
    """Fails if a model's own short rest hides the long one of its host."""
    world = World({"one/b": [AccountError("bad key")], "one/a": []})
    world.cooldowns.cool_model("one/a", 5.0, "temporary failure", "503")

    with pytest.raises(FailoverError):
        world.run(A, B, max_wait=1e9)

    assert world.asked == ["one/b"]
    assert world.slept == []


def test_the_model_that_is_back_first_is_asked_first() -> None:
    """Fails if the best-ranked one is waited for, or a model gets a second chance.

    After the first round, ``one/a`` is back in 60 s less the 4 s that the other two
    took, ``two/c`` in 30 s less 2 s, and ``three/d`` in 40 s.
    """
    world = World(
        {
            "one/a": [RateLimitedError("slow"), "pong"],
            "two/c": [TransientError("500"), TransientError("500")],
            "three/d": [RateLimitedError("slow", retry_after=40.0)] * 2,
        }
    )

    model, _, attempts = world.run(A, C, ("three/d", "three"), retries=0)

    assert model == "one/a"
    assert world.asked[3:] == ["two/c", "three/d", "one/a"]
    # 28 s; then 40 s less those and 2 s; then 56 s less 28, 2, 10 and 2.
    assert world.slept == [28.0, 10.0, 14.0]
    assert len(attempts) == 6


def test_no_model_is_retried_or_asked_twice_in_the_second_phase() -> None:
    """Fails if a call goes round and round, or backs off again after its wait."""
    world = World({"one/a": [TransientError("500")] * 2})

    with pytest.raises(FailoverError) as caught:
        world.run(A, retries=0, max_wait=1e6)

    assert world.slept == [30.0]
    assert len(caught.value.attempts) == 2
    assert world.cooldowns.model_left("one/a") == 30.0


@pytest.mark.parametrize(
    ("max_wait", "asked", "slept"),
    [
        (27.5, [], []),
        (28.0, ["two/c"], [28.0]),
        (53.5, ["two/c"], [28.0]),
        (54.0, ["two/c", "one/a"], [28.0, 26.0]),
    ],
)
def test_all_waits_of_the_second_phase_together_are_limited(
    max_wait: float, asked: list[str], slept: list[float]
) -> None:
    """Fails if each wait has the whole time, or if a model is asked too early.

    ``two/c`` is back 28 s after the first round, and ``one/a`` 56 s after it. Two
    seconds of those go into the request to ``two/c``, which leaves 26 s to wait.
    """
    world = World(
        {
            "one/a": [RateLimitedError("slow")] * 2,
            "two/c": [TransientError("500")] * 2,
            "one/x": [RequestRejectedError("no")],
        }
    )

    with pytest.raises(FailoverError):
        world.run(A, C, ("one/x", "one"), retries=0, max_wait=max_wait)

    assert world.asked[3:] == asked
    assert world.slept == slept


@pytest.mark.parametrize(("places", "again"), [(2, 2), (5, 3)])
def test_the_second_phase_asks_no_more_models_than_the_first(
    places: int, again: int
) -> None:
    """Fails if a long list of resting models is gone through to its end."""
    world = World({f"h{n}/m": [TransientError("500")] for n in range(3)})
    for n in range(3):
        world.cooldowns.cool_model(f"h{n}/m", 5.0, "temporary failure", "500")

    with pytest.raises(FailoverError):
        world.run(*[(f"h{n}/m", f"h{n}") for n in range(3)], max_candidates=places)

    assert world.asked == [f"h{n}/m" for n in range(again)]
    assert world.slept == [5.0]


def test_a_model_that_is_back_by_then_is_asked_without_a_wait(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if a rest that ended while others were asked ends the run, or is slept.

    ``one/a`` rests for 3 s, and the two requests that follow take 4 s.
    """
    limited = RateLimitedError("slow", retry_after=3.0)
    no = RequestRejectedError("no")
    world = World({"one/a": [limited, "pong"], "two/c": [no], "two/e": [no]})

    model, _, _ = world.run(A, C, ("two/e", "two"), retries=0)

    assert model == "one/a"
    assert world.slept == []
    assert _warnings(caplog) == []


@pytest.mark.parametrize("took", [2.0, 100.0], ids=["still resting", "back again"])
def test_a_model_that_hung_is_not_asked_again_in_the_same_run(took: float) -> None:
    """Fails if a call in which everything hangs goes through its time-outs twice.

    With 100 s a time-out, ``one/a`` is usable again when the last one ends.
    """
    late = TransientError("late", timed_out=True)
    world = World({"one/a": [late], "two/c": [late], "three/d": [late]})
    world.took = took

    with pytest.raises(FailoverError):
        world.run(A, C, ("three/d", "three"), max_wait=1e6)

    assert world.asked == ["one/a", "two/c", "three/d"]
    assert world.slept == []


def test_beside_a_model_that_hung_the_others_are_still_waited_for() -> None:
    """Fails if one time-out ends the whole second phase.

    ``two/c`` asked for 20 s, and ``one/a``, which hung for 2 s, is not back before.
    """
    world = World(
        {
            "one/a": [TransientError("late", timed_out=True)],
            "two/c": [RateLimitedError("slow", retry_after=20.0), "pong"],
        }
    )

    model, _, _ = world.run(A, C, retries=0)

    assert model == "two/c"
    assert world.slept == [20.0]


def test_a_model_that_hung_in_an_earlier_run_is_waited_for() -> None:
    """Fails if a time-out keeps a model out of the next calls too, once it is back."""
    world = World({"one/a": [TransientError("late", timed_out=True), "pong"]})
    with pytest.raises(FailoverError):
        world.run(A)
    world.now += 12.0

    model, _, _ = world.run(A)

    assert model == "one/a"
    assert world.slept == [18.0]


LOST = TransientError("could not connect", connection=True)
D = ("three/d", "three")


@pytest.mark.parametrize(
    "lost",
    [LOST, TransientError("no answer", connection=True, timed_out=True)],
    ids=["at once", "in time"],
)
def test_without_the_internet_only_one_model_is_waited_for(
    lost: TransientError,
) -> None:
    """Fails if each host in turn is waited for when none can be reached.

    ``one/a`` is back 30 s after its own request, of which the other two took 4 s. A
    connection that is not made in time is no model that hung.
    """
    world = World({"one/a": [lost] * 2, "two/c": [lost], "three/d": [lost]})

    with pytest.raises(FailoverError):
        world.run(A, B, C, D, retries=0, max_wait=1e6)

    assert world.asked == ["one/a", "two/c", "three/d", "one/a"]
    assert world.slept == [26.0]


@pytest.mark.parametrize(
    ("script", "asked"),
    [
        # A server answered, if only with an error: in the first phase, ...
        (
            {"one/a": [LOST] * 2, "two/c": [TransientError("500"), "pong"]},
            ["one/a", "two/c", "one/a", "two/c"],
        ),
        # ... or in the second one.
        (
            {"one/a": [LOST, TransientError("500")], "two/c": [LOST, "pong"]},
            ["one/a", "two/c", "one/a", "two/c"],
        ),
    ],
    ids=["in the first phase", "in the second phase"],
)
def test_any_other_failure_shows_that_there_is_a_connection(
    script: Mapping[str, Sequence[BaseException | str]], asked: list[str]
) -> None:
    """Fails if one host that cannot be reached is taken for a lost connection."""
    world = World(script)

    model, _, _ = world.run(A, C, retries=0)

    assert model == "two/c"
    assert world.asked == asked


def test_a_request_that_was_never_tried_says_nothing_of_the_connection() -> None:
    """Fails if a kind of its own, such as a missing library, passes for a lost host."""

    class LibraryMissingError(TransientError):
        kind = "library missing"

    missing = LibraryMissingError("no library", connection=True, timed_out=True)
    world = World({"one/a": [LOST] * 2, "two/c": [missing], "three/d": [LOST, "pong"]})

    model, _, _ = world.run(A, C, D, retries=0)

    assert model == "three/d"
    assert world.asked == ["one/a", "two/c", "three/d", "one/a", "three/d"]


def test_a_host_that_only_asked_for_a_pause_is_still_waited_for() -> None:
    """Fails if one unreachable provider ends a call that another could answer.

    ``two/c`` rests for a rate limit of an earlier run, for longer than ``one/a``.
    """
    world = World({"one/a": [LOST] * 2, "two/c": ["pong"]})
    world.cooldowns.cool_model("two/c", 45.0, "rate limited", "slow down")

    model, _, _ = world.run(A, C, retries=0)

    assert model == "two/c"
    assert world.asked == ["one/a", "one/a", "two/c"]


def test_the_next_run_without_the_internet_is_short_too() -> None:
    """Fails if a call that finds every host resting goes through them one by one.

    A host whose key was refused is not waited for, so it is no reason to go on.
    """
    world = World({"one/a": [LOST], "two/c": [LOST] * 2, "three/d": [LOST]})
    world.cooldowns.cool_host("four", 600.0, "account refused", "bad key")
    everyone = (A, B, C, D, ("four/e", "four"))
    with pytest.raises(FailoverError):
        world.run(*everyone, retries=0, max_wait=SHORT)
    world.asked.clear()
    world.cooldowns.cool_host("one", 40.0, "temporary failure", "could not connect")

    with pytest.raises(FailoverError):
        world.run(*everyone)

    assert world.asked == ["two/c"]
    assert world.slept == [28.0]


def test_the_second_phase_is_prepared_like_the_first() -> None:
    """Fails if the check before each request is left out after a wait."""
    refusal = PermissionError("not cleared")
    world = World({"one/a": [TransientError("500"), "pong"]})

    def prepare(model: str, may_wait: float) -> float:
        if world.slept:
            raise refusal
        return 0.0

    with pytest.raises(PermissionError) as caught:
        world.run(A, retries=0, prepare=prepare)

    assert caught.value is refusal
    assert refusal.__context__ is None
    assert world.asked == ["one/a"]


# --- No call ends without a request while a model might answer ---


def _rest(world: World, name: str, seconds: float, kind: str) -> None:
    """Let a model rest since an earlier run.

    Args:
        world: Where it is.
        name: The model.
        seconds: For how long.
        kind: Why.
    """
    world.cooldowns.cool_model(name, seconds, kind, "earlier")


@pytest.mark.parametrize(
    ("seconds", "kind"),
    [
        (160.0, "temporary failure"),
        (60.5, "temporary failure"),
        (60.0, "request rejected"),
        (5.0, "request rejected"),
    ],
)
@pytest.mark.parametrize("whole_host", [False, True], ids=["model", "host"])
def test_the_only_model_is_asked_before_its_rest_is_over(
    seconds: float, kind: str, whole_host: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a program with one model loses each prompt until the model is back.

    The longest wait is 60 s, and a rejected request is not waited for at all.
    """
    world = World({"one/a": ["pong"]})
    cool = world.cooldowns.cool_host if whole_host else world.cooldowns.cool_model
    cool("one" if whole_host else "one/a", seconds, kind, "earlier")

    model, reply, attempts = world.run(A)

    assert (model, reply.text) == ("one/a", "pong")
    assert _outcomes(attempts) == [("one/a", "ok")]
    assert world.slept == []
    [warning] = caplog.messages
    assert "one/a" in warning and "before its rest is over" in warning


def test_only_the_model_that_is_back_first_is_asked_early() -> None:
    """Fails if the best-ranked one is asked, if a second one is, or if it is retried.

    ``one/a`` rests for 90 s itself, and ``two/c`` for 100 s with its host, which hides
    behind its own 70 s. ``three/d`` is back after 80 s.
    """
    world = World({"three/d": [TransientError("503")]})
    _rest(world, "one/a", 90.0, "temporary failure")
    _rest(world, "two/c", 70.0, "request rejected")
    world.cooldowns.cool_host("two", 100.0, "temporary failure", "down")
    _rest(world, "three/d", 80.0, "temporary failure")

    with pytest.raises(FailoverError) as caught:
        world.run(A, C, D)

    assert world.asked == ["three/d"]
    assert world.slept == []
    assert _outcomes(caught.value.attempts) == [("three/d", "temporary failure")]
    assert str(caught.value).startswith(
        "No model answered: three/d: temporary failure (503). Left alone: one/a for 88 s"
    )


def test_early_requests_take_turns() -> None:
    """Fails if the model that is always back first is the only one that is ever asked.

    ``one/a`` rejects everything and rests for 60 s each time, ``two/c`` for 160 s and
    then for 30 s, and ``three/d`` for 200 s. Each has a turn, the one that is back
    first going first. After that it is the turn of the one that had its turn longest
    ago, although ``two/c`` is back before it by then.
    """
    no = RequestRejectedError("no")
    late = TransientError("late", timed_out=True)
    world = World({"one/a": [no] * 2, "two/c": [late] * 2, "three/d": [no]})
    _rest(world, "one/a", 60.0, "request rejected")
    _rest(world, "two/c", 160.0, "temporary failure")
    _rest(world, "three/d", 200.0, "temporary failure")

    for _ in range(5):
        with pytest.raises(FailoverError) as caught:
            world.run(A, C, D, max_wait=SHORT)
        assert len(caught.value.attempts) == 1

    assert world.asked == ["one/a", "two/c", "three/d", "one/a", "two/c"]


def test_a_model_that_answers_early_does_not_lose_its_turn() -> None:
    """Fails if a model that works goes behind one that never had a turn, and may hang.

    ``one/a`` answers early, then rejects one prompt in the normal way, which rests it
    for 60 s, and is well again. ``two/c`` rests for a time-out all along.
    """
    world = World({"one/a": ["pong", RequestRejectedError("no"), "pong"], "two/c": []})
    _rest(world, "one/a", 60.0, "request rejected")
    _rest(world, "two/c", 160.0, "temporary failure")
    world.run(A, C)
    with pytest.raises(FailoverError):
        world.run(A, C)

    model, _, attempts = world.run(A, C)

    assert model == "one/a"
    assert _outcomes(attempts) == [("one/a", "ok")]


@pytest.mark.parametrize(
    ("seconds", "kind"),
    [
        (61.0, "rate limited"),
        (600.0, "account refused"),
        (math.inf, "model unavailable"),
        (61.0, "library missing"),
    ],
)
@pytest.mark.parametrize("whole_host", [False, True], ids=["model", "host"])
def test_a_model_that_is_to_be_left_alone_is_not_asked_early(
    seconds: float, kind: str, whole_host: bool
) -> None:
    """Fails if a key that was refused, or a provider that wants a pause, is asked.

    The model or its host also rests for a temporary failure, for longer or for less
    long; that does not make the other reason go away.
    """
    world = World({})
    if whole_host:
        world.cooldowns.cool_host("one", seconds, kind, "earlier")
        world.cooldowns.cool_model("one/a", 70.0, "temporary failure", "503")
    else:
        world.cooldowns.cool_model("one/a", seconds, kind, "earlier")
        world.cooldowns.cool_host("one", 70.0, "temporary failure", "503")

    with pytest.raises(FailoverError, match="No model was tried") as caught:
        world.run(A)

    assert world.asked == []
    assert world.slept == []
    assert caught.value.attempts == ()


def test_a_run_that_made_a_request_asks_no_model_early() -> None:
    """Fails if a call with a healthy stand-in also asks one that is known to hang."""
    world = World({"two/c": [RequestRejectedError("no")]})
    _rest(world, "one/a", 160.0, "temporary failure")

    with pytest.raises(FailoverError):
        world.run(A, C)

    assert world.asked == ["two/c"]


def test_a_run_that_waited_for_a_model_asks_no_other_one_early() -> None:
    """Fails if the second phase counts as a run without a request."""
    world = World({"one/a": [TransientError("503")]})
    _rest(world, "one/a", 20.0, "temporary failure")
    _rest(world, "two/c", 160.0, "temporary failure")

    with pytest.raises(FailoverError):
        world.run(A, C)

    assert world.asked == ["one/a"]
    assert world.slept == [20.0]


@pytest.mark.parametrize("waited", [0.0, 20.0], ids=["first phase", "second phase"])
def test_a_request_that_was_never_sent_does_not_count_as_one(waited: float) -> None:
    """Fails if a stand-in without its library keeps the only usable model unasked.

    With a single place, the second phase ends after it has looked at one model.
    """

    class LibraryMissingError(TransientError):
        kind = "library missing"

    missing = LibraryMissingError("no library", connection=True, timed_out=True)
    world = World({"one/a": ["pong"], "two/c": [missing]})
    _rest(world, "one/a", 160.0, "temporary failure")
    if waited:
        _rest(world, "two/c", waited, "temporary failure")

    model, _, _ = world.run(A, C, max_candidates=1)

    assert model == "one/a"
    assert world.asked == ["two/c", "one/a"]


@pytest.mark.parametrize(
    ("error", "wait"),
    [
        (RateLimitedError("slow", retry_after=20.0), 20.0),
        (TransientError("could not connect", connection=True), 30.0),
        (ContextTooLongError("long"), 0.0),
    ],
    ids=lambda value: getattr(value, "kind", None),
)
def test_a_model_asked_early_rests_for_what_came_of_that(
    error: TransportError, wait: float
) -> None:
    """Fails if the longer, older rest hides the new one from the next call.

    The next call would then ask early again, at once: a provider that wants a pause of
    20 s, or a server that is about to be back. A loop would burn through its prompts.
    """
    world = World({"one/a": [error, "pong"]})
    _rest(world, "one/a", 160.0, "temporary failure")
    with pytest.raises(FailoverError):
        world.run(A)

    assert world.run(A)[0] == "one/a"

    assert world.slept == ([wait] if wait else [])


def test_a_model_that_answers_early_is_used_as_usual_again() -> None:
    """Fails if the rest goes on, so that the next calls get no retries.

    Its host rests as well, and was to be asked last, as after a time-out.
    """
    world = World({"one/a": ["pong", TransientError("503"), "pong"], "one/b": ["pong"]})
    _rest(world, "one/a", 160.0, "temporary failure")
    world.cooldowns.cool_host("one", 160.0, "temporary failure", "down")
    world.cooldowns.ask_host_last("one", 160.0)
    world.run(A)

    assert world.cooldowns.model_rest("one/a") is None
    assert world.cooldowns.host_rest("one") is None
    assert not world.cooldowns.is_asked_last("one")
    assert _outcomes(world.run(A)[2]) == [
        ("one/a", "temporary failure"),
        ("one/a", "ok"),
    ]


def test_an_early_request_waits_for_the_throttle_like_any_other() -> None:
    """Fails if a stand-in may wait without limit, or the requested model may not.

    ``one/a`` is back first, but as a stand-in it may take 60 s and needs 70. The model
    that was asked for is next, and may wait for as long as it needs.
    """
    world = World({"two/c": ["pong"]})
    _rest(world, "two/c", 160.0, "temporary failure")
    _rest(world, "one/a", 80.0, "request rejected")
    told: list[tuple[str, float]] = []
    not_ready = _not_ready(world, a=world.now + 70.0)

    def prepare(model: str, may_wait: float) -> float:
        told.append((model, may_wait))
        return not_ready(model, may_wait)

    model, _, attempts = world.run(C, A, prepare=prepare)

    assert model == "two/c"
    assert told == [("one/a", 60.0), ("two/c", math.inf)]
    assert _outcomes(attempts) == [("two/c", "ok")]


def test_stand_ins_share_the_time_to_wait_before_an_early_request() -> None:
    """Fails if each busy stand-in is given a whole minute, one after another.

    The work before a request can use up 45 s and then decline.
    """
    world = World({})
    names = ("one/b", "two/c", "three/d")
    for seconds, name in enumerate(names, start=200):
        _rest(world, name, seconds, "request rejected")
    world.cooldowns.cool_model("one/a", 500.0, "rate limited", "slow down")
    told: list[tuple[str, float]] = []

    def prepare(model: str, may_wait: float) -> float:
        told.append((model, may_wait))
        world.now += 45.0
        raise NotReadyError("no room", 100.0)

    with pytest.raises(FailoverError, match="No model was tried"):
        world.run(A, B, C, D, prepare=prepare)

    assert told == [("one/b", 60.0), ("two/c", 15.0), ("three/d", 0.0)]
    assert world.asked == []


def test_an_early_request_has_only_the_time_that_the_second_phase_left() -> None:
    """Fails if a call can wait for the longest time twice, or prepares in vain.

    ``two/c`` is back after 20 s, but is not free for another 70. So 40 s are left for
    ``three/d``, and ``two/c`` does not get a second look.
    """
    world = World({"three/d": ["pong"]})
    _rest(world, "one/a", math.inf, "model unavailable")
    _rest(world, "two/c", 20.0, "temporary failure")
    _rest(world, "three/d", 200.0, "temporary failure")
    told: list[tuple[str, float]] = []
    not_ready = _not_ready(world, c=world.now + 90.0)

    def prepare(model: str, may_wait: float) -> float:
        told.append((model, may_wait))
        return not_ready(model, may_wait)

    model, _, _ = world.run(A, C, D, prepare=prepare)

    assert model == "three/d"
    assert told == [("two/c", 0.0), ("three/d", 40.0)]


def test_a_model_that_only_the_throttle_keeps_out_is_prepared_once() -> None:
    """Fails if a stand-in that is not free in time is tried again with the same limit."""
    world = World({})
    world.cooldowns.cool_host("one", 600.0, "account refused", "bad key")
    told: list[tuple[str, float]] = []

    def prepare(model: str, may_wait: float) -> float:
        told.append((model, may_wait))
        raise NotReadyError("no room", 70.0)

    with pytest.raises(FailoverError, match="No model was tried"):
        world.run(A, C, prepare=prepare)

    assert told == [("two/c", 60.0)]


def test_an_early_request_is_checked_like_any_other() -> None:
    """Fails if a refusal, as in strict mode, is passed over or comes too late."""
    refusal = PermissionError("not cleared")
    world = World({})
    _rest(world, "one/a", 160.0, "temporary failure")
    _rest(world, "two/c", 170.0, "temporary failure")

    def prepare(model: str, may_wait: float) -> float:
        raise refusal

    with pytest.raises(PermissionError) as caught:
        world.run(A, C, prepare=prepare)

    assert caught.value is refusal
    assert world.asked == []


# --- Work before a request ---


def test_each_request_is_prepared_after_the_wait() -> None:
    """Fails if a retry is not prepared, or if the work is done before the wait."""
    world = World({"one/a": [TransientError("500")] * 2, "two/c": ["pong"]})
    world.cooldowns.cool_model("one/b", 500.0)
    prepared: list[tuple[str, int, int]] = []

    def prepare(model: str, may_wait: float) -> float:
        prepared.append((model, len(world.asked), len(world.slept)))
        return 0.0

    world.run(A, B, C, retries=1, prepare=prepare)

    # The model, and how many requests and waits there had been.
    assert prepared == [("one/a", 0, 0), ("one/a", 1, 1), ("two/c", 2, 1)]


def test_the_work_before_a_request_learns_how_long_it_may_wait() -> None:
    """Fails if a retry or a stand-in may hold a call up, or the first request may not.

    The backoffs are 1 s and 2 s.
    """
    world = World({"one/a": [TransientError("500")] * 3, "two/c": ["pong"]})
    told: list[tuple[str, float]] = []

    def prepare(model: str, may_wait: float) -> float:
        told.append((model, may_wait))
        return 0.0

    world.run(A, C, max_wait=60.0, prepare=prepare)

    assert told == [
        ("one/a", math.inf),
        ("one/a", 59.0),
        ("one/a", 57.0),
        ("two/c", 60.0),
    ]


def test_a_stand_in_for_a_resting_model_may_not_wait_without_limit() -> None:
    """Fails if the first model that is asked counts as the one that was asked for."""
    world = World({"two/c": ["pong"]})
    world.cooldowns.cool_model("one/a", 500.0)
    told: list[tuple[str, float]] = []

    def prepare(model: str, may_wait: float) -> float:
        told.append((model, may_wait))
        return 0.0

    world.run(A, C, max_wait=60.0, prepare=prepare)

    assert told == [("two/c", 60.0)]


@pytest.mark.parametrize(
    ("model", "retried"), [("one/a", True), ("two/c", False)], ids=["first", "other"]
)
def test_what_the_work_waited_counts_like_a_wait_for_a_retry(
    model: str, retried: bool
) -> None:
    """Fails if a model can be waited for twice as long as the setting says.

    The work before the first request waits 50 s, and the provider then asks for 11 s
    more. Only the first request to the first model may wait for free.
    """
    limited = RateLimitedError("slow", retry_after=11.0)
    world = World(
        {
            "one/a": [limited if model == "one/a" else RequestRejectedError("no")]
            + ["pong"],
            "two/c": [limited, "pong"],
            "three/d": ["pong"],
        }
    )

    def prepare(name: str, may_wait: float) -> float:
        return 50.0 if name == model and world.asked.count(name) == 0 else 0.0

    answered, _, _ = world.run(
        A, C, ("three/d", "three"), max_wait=60.0, prepare=prepare
    )

    assert answered == (model if retried else "three/d")
    assert world.slept == ([11.0] if retried else [])


def _not_ready(world: World, **free_at: float) -> Callable[[str, float], float]:
    """Make the work before a request, for models that are not free at once.

    Args:
        world: Its clock counts.
        **free_at: The part of the model's name after the slash -> when it is free.

    Returns:
        The function. It waits only as long as it may.
    """

    def prepare(model: str, may_wait: float) -> float:
        needed = free_at.get(model.partition("/")[2], 0.0) - world.now
        if needed > may_wait:
            raise NotReadyError("no room", needed)
        if needed > 0:
            world.sleep(needed)
        return max(needed, 0.0)

    return prepare


def test_a_stand_in_that_is_not_free_in_time_is_passed_over(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if it is asked, waited for, counted, rested or reported as a failure."""
    world = World({"one/a": [RequestRejectedError("no")], "three/d": ["pong"]})

    model, _, attempts = world.run(
        A,
        C,
        ("three/d", "three"),
        max_candidates=2,
        prepare=_not_ready(world, c=world.now + 100.0),
    )

    assert model == "three/d"
    assert _outcomes(attempts) == [("one/a", "request rejected"), ("three/d", "ok")]
    assert world.slept == []
    assert world.cooldowns.model_left("two/c") == 0.0
    assert world.cooldowns.host_left("two") == 0.0
    assert "two/c" not in caplog.text


def test_a_retry_that_is_not_free_in_time_is_not_made() -> None:
    """Fails if it is waited for, or if the failure before it is forgotten.

    ``one/a`` failed 1 s before its retry is given up, and ``two/c`` takes 2 s.
    """
    world = World({"one/a": [TransientError("500")], "two/c": ["pong"]})

    def prepare(model: str, may_wait: float) -> float:
        if model == "one/a" and world.asked:
            raise NotReadyError("no room", 60.0)
        return 0.0

    model, _, attempts = world.run(A, C, prepare=prepare)

    assert model == "two/c"
    assert _outcomes(attempts) == [("one/a", "temporary failure"), ("two/c", "ok")]
    assert world.slept == [1.0]
    assert world.cooldowns.model_left("one/a") == 30.0 - TOOK


def test_a_model_whose_retry_was_not_made_has_used_its_place() -> None:
    """Fails if a busy moment makes one call go through, and pay for, every model."""
    models = [(f"h{n}/m", f"h{n}") for n in range(9)]
    world = World({model: [TransientError("500")] for model, _ in models})

    def prepare(model: str, may_wait: float) -> float:
        if model in world.asked:
            raise NotReadyError("no room", 60.0)
        return 0.0

    with pytest.raises(FailoverError):
        world.run(*models, max_candidates=3, max_wait=SHORT, prepare=prepare)

    assert world.asked == ["h0/m", "h1/m", "h2/m"]


@pytest.mark.parametrize(
    ("free_in", "slept", "answer"), [(45.0, [45.0], "pong"), (61.0, [], None)]
)
def test_the_second_phase_waits_for_a_model_that_was_not_free(
    free_in: float, slept: list[float], answer: str | None
) -> None:
    """Fails if it is given up although it is free within the time to wait.

    ``one/a`` was refused, so only ``two/c`` is left. The work before its request may
    not wait then, as the engine looks for the model that is free first.
    """
    world = World({"one/a": [AccountError("bad key")], "two/c": ["pong"]})
    told: list[tuple[str, float]] = []
    ready_at = world.now + TOOK + free_in

    def prepare(model: str, may_wait: float) -> float:
        told.append((model, may_wait))
        if model == "two/c" and (needed := ready_at - world.now) > min(may_wait, 1.0):
            raise NotReadyError("no room", needed)
        return 0.0

    if answer is None:
        with pytest.raises(FailoverError, match="two/c for 61 s"):
            world.run(A, C, prepare=prepare)
    else:
        assert world.run(A, C, prepare=prepare)[1].text == answer
        assert told[-1] == ("two/c", 0.0)
    assert world.slept == slept


def test_the_second_phase_goes_to_another_model_if_one_is_still_not_free() -> None:
    """Fails if it insists on a model that has become busy, or never asks it.

    Both rest for 5 s. Then ``one/a`` turns out to be free 20 s later, and ``two/c`` at
    once; it fails, and 18 s are left to wait for ``one/a``.
    """
    world = World({"one/a": ["pong"], "two/c": [TransientError("500")]})
    for name in ("one/a", "two/c"):
        world.cooldowns.cool_model(name, 5.0, "temporary failure", "500")

    model, _, attempts = world.run(A, C, prepare=_not_ready(world, a=world.now + 25.0))

    assert model == "one/a"
    assert [made.model for made in attempts] == ["two/c", "one/a"]
    assert world.slept == [5.0, 18.0]


def test_the_work_before_a_request_is_not_timed() -> None:
    """Fails if a wait for the throttle counts as time of the request."""
    world = World({"one/a": [TransientError("500"), "pong"]})

    def prepare(model: str, may_wait: float) -> float:
        world.now += 17.0
        return 17.0

    _, _, attempts = world.run(A, prepare=prepare)

    assert [attempt.seconds for attempt in attempts] == [TOOK, TOOK]


@pytest.mark.parametrize(
    "error",
    [ValueError("too long"), RateLimitedError("slow", retry_after=1.0)],
    ids=["other", "transport"],
)
def test_an_error_before_a_request_ends_the_run_unchanged(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if it is taken for a failure of the model, even if it looks like one."""
    world = World({"one/a": [ContextTooLongError("long")], "one/b": ["pong"]})

    def prepare(model: str, may_wait: float) -> float:
        if model == "one/b":
            raise error
        return 0.0

    with pytest.raises(type(error)) as caught:
        world.run(A, B, C, prepare=prepare)

    assert caught.value is error
    assert error.__context__ is None
    assert world.asked == ["one/a"]
    assert world.offered == ["one/a", "one/b"]
    assert world.slept == []
    assert world.cooldowns.model_left("one/b") == 0.0
    assert "one/b" not in caplog.text


# --- What is reported ---


def test_an_attempt_is_timed_without_the_waits() -> None:
    """Fails if the time of a request includes the backoff before it."""
    world = World({"one/a": [TransientError("500"), "pong"]})

    _, _, attempts = world.run(A)

    assert world.slept == [1.0]
    assert attempts == (
        Attempt("one/a", "temporary failure", TOOK, "500"),
        Attempt("one/a", "ok", TOOK, ""),
    )


def test_another_exception_ends_the_run_unchanged() -> None:
    """Fails if a refused policy is taken for a failure of the model, or wrapped."""
    refusal = PermissionError("not cleared")
    world = World({"one/a": [ContextTooLongError("long")], "one/b": [refusal]})

    with pytest.raises(PermissionError) as caught:
        world.run(A, B, C)

    assert caught.value is refusal
    # Otherwise a traceback of the refusal would show the provider's error too.
    assert refusal.__context__ is None
    assert world.asked == ["one/a", "one/b"]
    assert world.cooldowns.model_left("one/b") == 0.0


def test_the_error_lists_every_model_and_why() -> None:
    """Fails if a model, its outcome, or the number of its failures is missing."""
    world = World(
        {
            "one/a": [
                TransientError("first"),
                RateLimitedError("slow down"),
                TransientError("bad gateway"),
            ],
            "one/b": [ModelUnavailableError("")],
            "two/c": [AccountError("bad key")],
        }
    )

    with pytest.raises(RuntimeError) as caught:
        world.run(A, B, C, max_wait=SHORT)

    error = caught.value
    assert isinstance(error, FailoverError)
    assert str(error) == (
        "No model answered: "
        "one/a: temporary failure (bad gateway), 2 times; "
        "one/a: rate limited (slow down); "
        "two/c: account refused (bad key); "
        "one/b: model unavailable"
    )
    assert _outcomes(error.attempts) == [
        ("one/a", "temporary failure"),
        ("one/a", "rate limited"),
        ("one/a", "temporary failure"),
        ("two/c", "account refused"),
        ("one/b", "model unavailable"),
    ]


def test_the_error_says_what_was_left_alone_and_why() -> None:
    """Fails if the user cannot tell why, say, the local model was not asked."""
    world = World({"one/a": [TransientError("down", connection=True)]})
    world.cooldowns.cool_model("two/c", 20.0, "rate limited", "slow down")

    with pytest.raises(FailoverError) as caught:
        world.run(A, C, B, C, A, retries=0, max_wait=SHORT)

    # ``one/b`` was not asked, as its host was found unreachable during this run.
    assert str(caught.value) == (
        "No model answered: one/a: temporary failure (down). "
        "Left alone: two/c for 18 s (rate limited: slow down); "
        "one for 30 s (temporary failure: down). A new LLMs object starts afresh"
    )


def test_a_model_that_was_asked_after_all_was_not_left_alone() -> None:
    """Fails if a model that was offered twice is reported both ways."""
    no = RequestRejectedError("no")
    world = World({"one/a": [no], "one/b": [no]})
    world.cooldowns.cool_model("one/b", TOOK)
    world.cooldowns.cool_model("two/c", 20.0)

    with pytest.raises(FailoverError) as caught:
        world.run(B, C, A, B)

    assert str(caught.value) == (
        "No model answered: one/a: request rejected (no); "
        "one/b: request rejected (no). "
        "Left alone: two/c for 16 s. A new LLMs object starts afresh"
    )


def test_a_model_that_was_not_free_is_not_blamed_on_an_earlier_failure() -> None:
    """Fails if the caller is sent looking for a fault, or to a new object, in vain."""
    world = World({"one/a": [RequestRejectedError("no")]})

    with pytest.raises(FailoverError) as caught:
        world.run(A, C, max_wait=SHORT, prepare=_not_ready(world, c=world.now + 47.0))

    assert str(caught.value) == (
        "No model answered: one/a: request rejected (no). "
        "Left alone: two/c for 45 s (not ready: no room)"
    )


def test_a_long_detail_is_cut(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if a provider's page of text goes into the attempt, message or log."""
    world = World({"one/a": [RequestRejectedError("x" * 299 + "yz")]})

    with pytest.raises(FailoverError) as caught:
        world.run(A)

    (attempt,) = caught.value.attempts
    assert attempt.detail == "x" * 299 + "y"
    described = f"one/a: request rejected ({attempt.detail})"
    assert str(caught.value) == f"No model answered: {described}"
    assert caplog.messages == [described]


def test_the_error_says_why_each_model_and_host_rests() -> None:
    """Fails if a caller with a wrong key learns only that everything is resting.

    The one that is back first comes first. A host is named once for all its models,
    unless a model rests for longer than its host. The time is rounded up.
    """
    world = World({})
    world.cooldowns.cool_model("one/a", 10.0, "temporary failure", "503")
    world.cooldowns.cool_host("one", 600.0, "account refused", "HTTP 401: bad key")
    world.cooldowns.cool_host("two", 5.0, "temporary failure", "down")
    world.cooldowns.cool_model("two/c", 61.2, "rate limited")
    world.cooldowns.cool_model("two/d", math.inf, "model unavailable", "gone")

    with pytest.raises(FailoverError) as caught:
        world.run(A, B, C, ("two/d", "two"))

    assert str(caught.value) == (
        "No model was tried, as every candidate is left alone: "
        "two/c for 62 s (rate limited); "
        "one for 600 s (account refused: HTTP 401: bad key); "
        "two/d for the rest of this session (model unavailable: gone). "
        "A new LLMs object starts afresh"
    )
    assert caught.value.attempts == ()
    assert world.asked == []


def test_models_that_rest_alike_share_an_entry() -> None:
    """Fails if a firewall that refused forty models makes a message of forty parts."""
    refused = ModelUnavailableError("blocked")
    world = World({"one/a": [refused], "one/b": [refused]})
    with pytest.raises(FailoverError):
        world.run(B, A)

    with pytest.raises(FailoverError) as caught:
        world.run(B, A)

    assert str(caught.value) == (
        "No model was tried, as every candidate is left alone: one/b, one/a "
        "for the rest of this session (model unavailable: blocked). "
        "A new LLMs object starts afresh"
    )


def test_the_error_says_when_there_was_nothing_to_try() -> None:
    """Fails if an empty list of candidates is reported as cooling down."""
    with pytest.raises(FailoverError) as caught:
        World({}).run()

    assert str(caught.value) == "No model was tried, as there were no candidates"
    assert caught.value.attempts == ()


def test_each_failure_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if a retry goes unlogged, or if a good answer raises a warning."""
    world = World({"one/a": [TransientError("500")] * 2 + ["pong"]})

    with caplog.at_level(logging.DEBUG, logger="emmykit.llm.failover"):
        world.run(A)

    assert [(record.levelname, record.getMessage()) for record in caplog.records] == [
        ("WARNING", "one/a: temporary failure (500)")
    ] * 2


def test_the_providers_own_error_is_not_shown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if the log or a traceback shows the cause, which can hold the prompt."""
    error = RequestRejectedError("bad request")
    error.__cause__ = ValueError(PROMPT)
    world = World({"one/a": [error]})

    with caplog.at_level(logging.DEBUG), pytest.raises(FailoverError) as caught:
        world.run(A)

    assert PROMPT not in caplog.text
    assert PROMPT not in "".join(traceback.format_exception(caught.value))
    assert caught.value.__context__ is None
    assert caught.value.__suppress_context__


def test_the_error_survives_pickling() -> None:
    """Fails if a worker process cannot hand the error to the one that waits."""
    attempts = (Attempt("one/a", "rate limited", 2.0, "slow"),)

    copy = pickle.loads(pickle.dumps(FailoverError("No model answered", attempts)))

    assert (str(copy), copy.attempts) == ("No model answered", attempts)


def test_the_defaults_really_wait_and_measure() -> None:
    """Fails if, without fakes, retries follow at once or no time is measured."""
    answers: list[Reply | TransportError] = [TransientError("500"), Reply(text="pong")]

    def attempt(model: str) -> Reply:
        time.sleep(0.01)
        answer = answers.pop(0)
        if isinstance(answer, TransportError):
            raise answer
        return answer

    began = time.monotonic()
    _, reply, attempts = run_failover(
        [A],
        attempt,
        cooldowns=Cooldowns(),
        max_candidates=1,
        retries=1,
        max_wait=0.04,
    )

    # Two requests, and a wait of at least half of ``max_wait``. No upper limit:
    # a busy machine can make everything slower.
    assert time.monotonic() - began >= 0.01 + 0.02 + 0.01
    assert reply.text == "pong"
    assert [made.outcome for made in attempts] == ["temporary failure", "ok"]
    assert all(made.seconds >= 0.01 for made in attempts)


# --- Cooldowns ---


def test_a_cooldown_is_never_shortened() -> None:
    """Fails if a later, shorter one replaces it, or if a longer one does not."""
    world = World({})
    for cool, left in (
        (world.cooldowns.cool_model, world.cooldowns.model_left),
        (world.cooldowns.cool_host, world.cooldowns.host_left),
    ):
        cool("x", 100.0)
        cool("x", 30.0)
        assert left("x") == 100.0
        cool("x", 200.0)
        assert left("x") == 200.0
        cool("x", math.inf)
        cool("x", 30.0)
        assert left("x") == math.inf


def test_only_the_rests_of_one_model_and_its_host_are_ended() -> None:
    """Fails if what one model did is held to be true of others, or ends a rest twice."""
    world = World({})
    for name in ("one/a", "one/b"):
        world.cooldowns.cool_model(name, 10.0)
    for name in ("one", "two"):
        world.cooldowns.cool_host(name, 20.0)
        world.cooldowns.ask_host_last(name, 30.0)

    for _ in range(2):  # the second time there is nothing left to end
        world.now += 1.0
        world.cooldowns.end("one/a", "one", answered=False)

    left = world.cooldowns
    assert (left.model_left("one/a"), left.model_left("one/b")) == (0.0, 8.0)
    assert (left.host_left("one"), left.host_left("two")) == (0.0, 18.0)
    assert (left.is_asked_last("one"), left.is_asked_last("two")) == (False, True)


def test_only_a_turn_without_an_answer_is_noted() -> None:
    """Fails if a turn is lost, or if an answer does not wipe out an earlier one."""
    world = World({})
    cooldowns = world.cooldowns
    assert cooldowns.last_turn("one/a") == -math.inf
    cooldowns.end("one/a", "one", answered=False)
    first = world.now
    world.now += 1.0
    cooldowns.end("one/b", "one", answered=False)
    assert (cooldowns.last_turn("one/a"), cooldowns.last_turn("one/b")) == (
        first,
        world.now,
    )

    cooldowns.end("one/a", "one", answered=True)

    assert (cooldowns.last_turn("one/a"), cooldowns.last_turn("one/b")) == (
        -math.inf,
        world.now,
    )


def test_a_model_and_a_host_of_the_same_name_are_kept_apart() -> None:
    """Fails if both kinds of cooldown share one table."""
    world = World({})
    world.cooldowns.cool_model("x", 10.0)
    assert (world.cooldowns.model_left("x"), world.cooldowns.host_left("x")) == (10, 0)

    world.cooldowns.cool_host("y", 20.0)
    assert (world.cooldowns.model_left("y"), world.cooldowns.host_left("y")) == (0, 20)


def test_time_left_runs_down_to_zero() -> None:
    """Fails if a past cooldown gives a negative time."""
    world = World({})
    world.cooldowns.cool_model("x", 10.0)

    world.now += 4.0
    assert world.cooldowns.model_left("x") == 6.0
    world.now += 6.0
    assert world.cooldowns.model_left("x") == 0.0
    world.now += 1.0
    assert world.cooldowns.model_left("x") == 0.0


def test_a_cooldown_remembers_why() -> None:
    """Fails if the reason is lost, or is not that of the rest that lasts longest."""
    world = World({})
    for cool, rest in (
        (world.cooldowns.cool_model, world.cooldowns.model_rest),
        (world.cooldowns.cool_host, world.cooldowns.host_rest),
    ):
        assert rest("x") is None
        cool("x", 100.0, "rate limited", "slow down")
        cool("x", 30.0, "temporary failure", "503")
        assert rest("x") == Rest(100.0, "rate limited", "slow down")
        cool("x", 200.0, "account refused", "no credit")
        assert rest("x") == Rest(200.0, "account refused", "no credit")
    world.now += 200.0
    assert world.cooldowns.model_rest("x") is None
    world.cooldowns.cool_model("x", 5.0, "temporary failure", "502")
    assert world.cooldowns.model_rest("x") == Rest(5.0, "temporary failure", "502")
