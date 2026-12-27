"""Trying one model after another until one answers.

The engine is given candidates in order and a function that makes one request.
What it does about a failure depends on its kind alone, that is, on the class of
the :class:`~emmykit.llm.transport.TransportError`. It knows no transport and no
policy: any other exception ends the run.

A run has two phases. In the first, each candidate that may be asked has its turn.
If none answers, the second one waits for those that will soon be usable again.
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass

from emmykit.llm.transport import (
    AccountError,
    ContextTooLongError,
    ModelUnavailableError,
    RateLimitedError,
    Reply,
    TransientError,
    TransportError,
)

_log = logging.getLogger(__name__)

# Seconds to leave a model or a host alone after a failure.
_AFTER_RATE_LIMIT = 60.0  # if the provider stated no delay
_AFTER_REFUSED_ACCOUNT = 600.0
_AFTER_TEMPORARY_FAILURE = 30.0
_AFTER_REJECTED_REQUEST = 60.0

# The kinds of failure that end by themselves, so that waiting is of use.
_PASSING = frozenset({RateLimitedError.kind, TransientError.kind})

_MAX_DETAIL = 300


@dataclass(frozen=True)
class Attempt:
    """One request and what came of it.

    Attributes:
        model: The model that was asked.
        outcome: ``"ok"``, or the ``kind`` of the error.
        seconds: How long the request took, without any wait before it.
        detail: What the provider said, at most 300 characters.
    """

    model: str
    outcome: str
    seconds: float
    detail: str = ""


class FailoverError(RuntimeError):
    """No model answered.

    Attributes:
        attempts: Every request that was made, in order.
    """

    attempts: tuple[Attempt, ...]

    def __init__(self, message: str, attempts: tuple[Attempt, ...] = ()) -> None:
        """Describe a run without an answer.

        Args:
            message: What was tried, or why nothing was.
            attempts: Every request that was made. Optional because unpickling
                passes only the message, then restores the attributes.
        """
        super().__init__(message)
        self.attempts = attempts


@dataclass(frozen=True)
class Rest:
    """For how long to leave a model or a host alone, and why.

    Attributes:
        seconds: The time that is left; ``math.inf`` means for the session.
        kind: The ``kind`` of the failure that caused it; ``""`` if not stated.
        detail: What the provider said.
    """

    seconds: float
    kind: str = ""
    detail: str = ""


class Cooldowns:
    """Models and hosts to leave alone for a while.

    Each cooldown ends by itself. None is ended early or shortened. Of two that
    overlap, the one that lasts longer is kept, with its reason.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Start without any cooldown.

        Args:
            clock: Gives the time in seconds; must never go backwards.
        """
        self._clock = clock
        # Name -> when it is usable again, and why it rests.
        self._models: dict[str, tuple[float, str, str]] = {}
        self._hosts: dict[str, tuple[float, str, str]] = {}

    def cool_model(
        self, model: str, seconds: float, kind: str = "", detail: str = ""
    ) -> None:
        """Leave a model alone.

        Args:
            model: The model.
            seconds: For how long; ``math.inf`` means for the session.
            kind: The ``kind`` of the failure.
            detail: What the provider said.
        """
        self._cool(self._models, model, seconds, kind, detail)

    def cool_host(
        self, host: str, seconds: float, kind: str = "", detail: str = ""
    ) -> None:
        """Leave all models of a host alone.

        Args:
            host: The host.
            seconds: For how long; ``math.inf`` means for the session.
            kind: The ``kind`` of the failure.
            detail: What the provider said.
        """
        self._cool(self._hosts, host, seconds, kind, detail)

    def model_left(self, model: str) -> float:
        """Say how long a model is still to be left alone.

        Args:
            model: The model. Its host's cooldown is not looked at.

        Returns:
            Seconds; ``0.0`` if it is usable.
        """
        rest = self.model_rest(model)
        return rest.seconds if rest is not None else 0.0

    def host_left(self, host: str) -> float:
        """Say how long a host is still to be left alone.

        Args:
            host: The host.

        Returns:
            Seconds; ``0.0`` if it is usable.
        """
        rest = self.host_rest(host)
        return rest.seconds if rest is not None else 0.0

    def model_rest(self, model: str) -> Rest | None:
        """Say for how long and why a model is still to be left alone.

        Args:
            model: The model. Its host's cooldown is not looked at.

        Returns:
            The rest; ``None`` if the model is usable.
        """
        return self._rest(self._models, model)

    def host_rest(self, host: str) -> Rest | None:
        """Say for how long and why a host is still to be left alone.

        Args:
            host: The host.

        Returns:
            The rest; ``None`` if the host is usable.
        """
        return self._rest(self._hosts, host)

    def _cool(
        self,
        rests: dict[str, tuple[float, str, str]],
        name: str,
        seconds: float,
        kind: str,
        detail: str,
    ) -> None:
        """Start a cooldown, or lengthen the one that is running.

        Args:
            rests: When each cooldown ends and why, for models or for hosts.
            name: The model or the host.
            seconds: For how long.
            kind: The kind of the failure.
            detail: What the provider said.
        """
        end = self._clock() + seconds
        if name not in rests or end >= rests[name][0]:
            rests[name] = (end, kind, detail)

    def _rest(self, rests: dict[str, tuple[float, str, str]], name: str) -> Rest | None:
        """Say how much of a cooldown is left, and why it is there.

        Args:
            rests: When each cooldown ends and why, for models or for hosts.
            name: The model or the host.

        Returns:
            The rest; ``None`` if there is none any more.
        """
        end, kind, detail = rests.get(name, (-math.inf, "", ""))
        left = end - self._clock()
        return Rest(left, kind, detail) if left > 0 else None


def run_failover(
    candidates: Iterable[tuple[str, str]],
    attempt: Callable[[str], Reply],
    *,
    cooldowns: Cooldowns,
    max_candidates: int,
    retries: int,
    max_wait: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
    prepare: Callable[[str], None] | None = None,
) -> tuple[str, Reply, tuple[Attempt, ...]]:
    """Ask one model after another until one answers.

    A candidate that is cooling down, or was tried already, is passed over. After
    any failure but a prompt that is too long, the other candidates of the same
    host are put off until no others are left, so that one provider in trouble
    does not use up every place.

    If none answers, the run waits for the candidates that rest because of a rate
    limit or a temporary failure: those that were tried, and those that were passed
    over. The one that is usable again first is asked first, once and without
    retries, then the next one.

    Args:
        candidates: Model and host of each candidate, best first. Read one at a
            time, and no further than needed.
        attempt: Makes one request to a model.
        cooldowns: What to leave alone. Failures are added to it.
        max_candidates: Most models to ask in each of the two phases; less than 1
            counts as 1. In the first, a model whose host could not be reached at
            its last request is not counted.
        retries: Most further requests to a model after its first.
        max_wait: Longest time to wait for one model, all its retries together,
            in seconds; a negative one or NaN counts as 0. It is also the longest
            time to wait in the second phase, for all models together.
        sleep: Waits for some seconds.
        clock: Gives the time in seconds, to time the requests.
        rng: Gives a random number from 0 to 1, to spread the retries.
        prepare: Called with the model before each request, retries included:
            after any wait, and before the request is timed.

    Returns:
        The model that answered, its reply, and every request that was made; the
        last one is ``"ok"``.

    Raises:
        FailoverError: No model answered. Any exception of ``attempt`` that is
            not a ``TransportError`` is passed on as it is. So is every
            exception of ``prepare``, a ``TransportError`` included.
    """
    run = _Run(
        attempt,
        cooldowns=cooldowns,
        places=max(max_candidates, 1),
        retries=retries,
        max_wait=max_wait if max_wait > 0 else 0.0,
        sleep=sleep,
        clock=clock,
        rng=rng,
        prepare=prepare,
    )
    answer = run.take_turns(candidates) or run.wait_for_one()
    if answer is None:
        raise FailoverError(run.summary(), tuple(run.attempts)) from None
    return *answer, tuple(run.attempts)


class _Run:
    """One call of :func:`run_failover`, and what it has found out so far.

    Attributes:
        attempts: Every request that was made, in order.
    """

    def __init__(
        self,
        attempt: Callable[[str], Reply],
        *,
        cooldowns: Cooldowns,
        places: int,
        retries: int,
        max_wait: float,
        sleep: Callable[[float], None],
        clock: Callable[[], float],
        rng: Callable[[], float],
        prepare: Callable[[str], None] | None,
    ) -> None:
        """Start a run. See :func:`run_failover` for the arguments.

        Args:
            attempt: Makes one request to a model.
            cooldowns: What to leave alone.
            places: Most models to ask in each phase.
            retries: Most further requests to a model after its first.
            max_wait: Longest time to wait, in seconds.
            sleep: Waits for some seconds.
            clock: Gives the time in seconds.
            rng: Gives a random number from 0 to 1.
            prepare: Called with the model before each request.
        """
        self.attempts: list[Attempt] = []
        self._attempt = attempt
        self._cooldowns = cooldowns
        self._places = places
        self._retries = retries
        self._max_wait = max_wait
        self._sleep = sleep
        self._clock = clock
        self._rng = rng
        self._prepare = prepare
        self._tried: set[str] = set()
        self._counted = 0  # of those tried, how many use up a place
        self._struggling: set[str] = set()  # hosts
        # Model -> host: passed over because one of the two was cooling, or failed
        # in a way that passes. Such a model may be of use later.
        self._later: dict[str, str] = {}

    def take_turns(
        self, candidates: Iterable[tuple[str, str]]
    ) -> tuple[str, Reply] | None:
        """Go through the first phase: ask the candidates that are usable now.

        Args:
            candidates: Model and host of each candidate, best first.

        Returns:
            The model that answered and its reply; ``None`` if none did.
        """
        for model, host in self._in_turn(candidates):
            reply = self._turn(model, host)
            if reply is not None:
                return model, reply
            if self._counted >= self._places:
                break
        return None

    def wait_for_one(self) -> tuple[str, Reply] | None:
        """Go through the second phase: wait for the models that are back soon.

        Returns:
            The model that answered and its reply; ``None`` if none did.
        """
        left = self._max_wait
        for _ in range(self._places):
            soonest = self._back_first()
            if soonest is None or soonest[0] > left:
                return None
            wait, model = soonest
            if wait > 0:
                _log.warning(
                    "No model answered; waiting %d s until %s can be asked again",
                    math.ceil(wait),
                    model,
                )
                self._sleep(wait)
                left -= wait
            host = self._later.pop(model)
            result = self._ask(model)
            if not isinstance(result, TransportError):
                return model, result
            self._failed(model, host, result, _stated(result))
        return None

    def summary(self) -> str:
        """Say why there is no answer.

        Returns:
            What was tried, or why nothing was.
        """
        asked = {made.model for made in self.attempts}
        cooling = {
            model: max(
                self._cooldowns.model_left(model), self._cooldowns.host_left(host)
            )
            for model, host in self._later.items()
            if model not in asked
        }
        return _summary(self.attempts, cooling)

    def _in_turn(
        self, candidates: Iterable[tuple[str, str]]
    ) -> Iterator[tuple[str, str]]:
        """Put off the candidates of struggling hosts until no others are left.

        Args:
            candidates: Model and host of each candidate, read one at a time.

        Yields:
            Model and host of the next candidate to ask. Those that may not be
            asked are dropped; those put off are looked at again in their turn.
        """
        put_off: list[tuple[str, str]] = []
        for model, host in candidates:
            if not self._usable(model, host):
                continue
            if host in self._struggling:
                put_off.append((model, host))
            else:
                yield model, host
        for model, host in put_off:
            if self._usable(model, host):
                yield model, host

    def _usable(self, model: str, host: str) -> bool:
        """Say whether a candidate may be asked now, and note it if it is cooling.

        Args:
            model: The model.
            host: Its host.

        Returns:
            Whether it was not tried yet and neither of the two is cooling.
        """
        if model in self._tried:
            return False
        if self._rests(model, host):
            self._later[model] = host
            return False
        return True

    def _turn(self, model: str, host: str) -> Reply | None:
        """Ask a model, and ask it again after a failure that may pass.

        Args:
            model: The model.
            host: Its host.

        Returns:
            Its reply, or ``None``; the failure is noted then.
        """
        self._tried.add(model)
        self._later.pop(model, None)
        stated: float | None = None
        slept = 0.0
        retry = 0
        while True:
            result = self._ask(model)
            if not isinstance(result, TransportError):
                return result
            stated = _stated(result, stated)
            wait = (
                _wait(result, retry, self._max_wait, self._rng)
                if retry < self._retries
                else None
            )
            if wait is None or slept + wait > self._max_wait:
                break
            self._sleep(wait)
            slept += wait
            retry += 1
        self._failed(model, host, result, stated)
        if result.kind in _PASSING:
            self._later[model] = host
        if not (isinstance(result, TransientError) and result.connection):
            self._counted += 1
        return None

    def _ask(self, model: str) -> Reply | TransportError:
        """Make one request, and note it.

        Args:
            model: The model to ask.

        Returns:
            The reply or the error.
        """
        if self._prepare is not None:
            self._prepare(model)
        made, result = _request(model, self._attempt, self._clock)
        self.attempts.append(made)
        if isinstance(result, TransportError):
            _log.warning("%s", _describe(made))
        return result

    def _failed(
        self, model: str, host: str, error: TransportError, stated: float | None
    ) -> None:
        """Draw the consequences of a model's last failure.

        Args:
            model: The model.
            host: Its host.
            error: Why its last request failed.
            stated: The last delay that the provider asked for, if any.
        """
        _cool(self._cooldowns, model, host, error, stated)
        if not isinstance(error, ContextTooLongError):
            self._struggling.add(host)

    def _rests(self, model: str, host: str) -> list[Rest]:
        """Find what keeps a model from being asked now.

        Args:
            model: The model.
            host: Its host.

        Returns:
            Its own rest and its host's, as far as they are in force.
        """
        both = (self._cooldowns.model_rest(model), self._cooldowns.host_rest(host))
        return [rest for rest in both if rest is not None]

    def _back_first(self) -> tuple[float, str] | None:
        """Find the model that is usable again first.

        Returns:
            Seconds until then, and the model; ``None`` if there is none that rests
            only for a reason that passes.
        """
        waits = []
        for model, host in self._later.items():
            rests = self._rests(model, host)
            if all(rest.kind in _PASSING for rest in rests):
                waits.append(
                    (max((rest.seconds for rest in rests), default=0.0), model)
                )
        return min(waits, key=lambda wait: wait[0], default=None)  # the first if equal


def _request(
    model: str, attempt: Callable[[str], Reply], clock: Callable[[], float]
) -> tuple[Attempt, Reply | TransportError]:
    """Make one request.

    The error is returned, so that nothing the engine does next, such as raising
    an error of its own, is linked to it: its traceback can hold the prompt.

    Args:
        model: The model to ask.
        attempt: Makes the request.
        clock: Gives the time in seconds.

    Returns:
        The record of the request, and the reply or the error.
    """
    began = clock()
    try:
        reply = attempt(model)
    except TransportError as error:
        seconds = clock() - began
        return Attempt(model, error.kind, seconds, str(error)[:_MAX_DETAIL]), error
    return Attempt(model, "ok", clock() - began), reply


def _stated(error: TransportError, earlier: float | None = None) -> float | None:
    """Find the delay that a provider asked for.

    Args:
        error: Why the last request failed.
        earlier: The delay that was asked for before.

    Returns:
        The delay of this error if it states one, else the earlier one.
    """
    if isinstance(error, RateLimitedError) and error.retry_after is not None:
        return error.retry_after
    return earlier


def _wait(
    error: TransportError, retry: int, max_wait: float, rng: Callable[[], float]
) -> float | None:
    """Decide how long to wait before asking the same model again.

    Args:
        error: Why the last request failed.
        retry: Number of the retry, from 0.
        max_wait: Longest backoff, in seconds. A stated delay can be longer.
        rng: Gives a random number from 0 to 1.

    Returns:
        Seconds, or ``None`` to not ask it again.
    """
    if isinstance(error, RateLimitedError):
        if error.retry_after is not None:
            return error.retry_after
    elif not isinstance(error, TransientError) or error.timed_out:
        return None
    return min(max_wait, 2**retry) * (1 + rng()) / 2


def _cool(
    cooldowns: Cooldowns,
    model: str,
    host: str,
    error: TransportError,
    stated: float | None,
) -> None:
    """Leave a model, or its host, alone after its last failure.

    Args:
        cooldowns: Where to note it.
        model: The model.
        host: Its host.
        error: Why the last request failed.
        stated: The last delay that the provider asked for, if any.
    """
    why = (error.kind, str(error)[:_MAX_DETAIL])
    if isinstance(error, RateLimitedError):
        seconds = _AFTER_RATE_LIMIT if stated is None else stated
        cooldowns.cool_model(model, seconds, *why)
    elif isinstance(error, AccountError):
        cooldowns.cool_host(host, _AFTER_REFUSED_ACCOUNT, *why)
    elif isinstance(error, ModelUnavailableError):
        cooldowns.cool_model(model, math.inf, *why)
    elif isinstance(error, TransientError):
        cooldowns.cool_model(model, _AFTER_TEMPORARY_FAILURE, *why)
        if error.connection:
            cooldowns.cool_host(host, _AFTER_TEMPORARY_FAILURE, *why)
    elif not isinstance(error, ContextTooLongError):  # a shorter prompt may fit
        cooldowns.cool_model(model, _AFTER_REJECTED_REQUEST, *why)


def _describe(attempt: Attempt) -> str:
    """Put a failed attempt into words.

    Args:
        attempt: The attempt.

    Returns:
        The model, the kind of failure and, if there is one, the detail.
    """
    detail = f" ({attempt.detail})" if attempt.detail else ""
    return f"{attempt.model}: {attempt.outcome}{detail}"


def _summary(attempts: Sequence[Attempt], cooling: Mapping[str, float]) -> str:
    """Say why there is no answer.

    Args:
        attempts: The requests that were made.
        cooling: Seconds left for each model that was passed over because it was
            cooling down.

    Returns:
        One entry for each model and kind of failure, with the last detail, and
        how many models were cooling; or, if no request was made, the reason.
    """
    if attempts:
        alike: dict[tuple[str, str], list[Attempt]] = {}
        for made in attempts:
            alike.setdefault((made.model, made.outcome), []).append(made)
        parts = [
            _describe(group[-1]) + (f", {len(group)} times" if len(group) > 1 else "")
            for group in alike.values()
        ]
        if cooling:
            were = "was" if len(cooling) == 1 else "were"
            parts.append(f"{len(cooling)} more {were} cooling down")
        return "No model answered: " + "; ".join(parts)
    if not cooling:
        return "No model was tried, as there were no candidates"
    model = min(cooling, key=cooling.__getitem__)  # the first if equal
    left = cooling[model]
    if math.isinf(left):
        return (
            f"No model was tried, as every candidate, such as {model}, "
            "is out for this session"
        )
    return (
        "No model was tried, as every candidate is cooling down. "
        f"The first to be usable again is {model}, in {math.ceil(left)} s"
    )
