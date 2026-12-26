"""Trying one model after another until one answers.

The engine is given candidates in order and a function that makes one request.
What it does about a failure depends on its kind alone, that is, on the class of
the :class:`~emmykit.llm.transport.TransportError`. It knows no transport and no
policy: any other exception ends the run.
"""

from __future__ import annotations

import itertools
import logging
import math
import random
import time
from collections.abc import (
    Callable,
    Container,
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


class Cooldowns:
    """Models and hosts to leave alone for a while.

    Each cooldown ends by itself. None is ended early or shortened.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Start without any cooldown.

        Args:
            clock: Gives the time in seconds; must never go backwards.
        """
        self._clock = clock
        self._models: dict[str, float] = {}  # name -> when it is usable again
        self._hosts: dict[str, float] = {}

    def cool_model(self, model: str, seconds: float) -> None:
        """Leave a model alone.

        Args:
            model: The model.
            seconds: For how long; ``math.inf`` means for the session.
        """
        self._cool(self._models, model, seconds)

    def cool_host(self, host: str, seconds: float) -> None:
        """Leave all models of a host alone.

        Args:
            host: The host.
            seconds: For how long; ``math.inf`` means for the session.
        """
        self._cool(self._hosts, host, seconds)

    def model_left(self, model: str) -> float:
        """Say how long a model is still to be left alone.

        Args:
            model: The model. Its host's cooldown is not looked at.

        Returns:
            Seconds; ``0.0`` if it is usable.
        """
        return self._left(self._models, model)

    def host_left(self, host: str) -> float:
        """Say how long a host is still to be left alone.

        Args:
            host: The host.

        Returns:
            Seconds; ``0.0`` if it is usable.
        """
        return self._left(self._hosts, host)

    def _cool(self, ends: dict[str, float], name: str, seconds: float) -> None:
        """Start a cooldown, or lengthen the one that is running.

        Args:
            ends: When each cooldown ends, for models or for hosts.
            name: The model or the host.
            seconds: For how long.
        """
        ends[name] = max(self._clock() + seconds, ends.get(name, -math.inf))

    def _left(self, ends: dict[str, float], name: str) -> float:
        """Say how much of a cooldown is left.

        Args:
            ends: When each cooldown ends, for models or for hosts.
            name: The model or the host.

        Returns:
            Seconds; ``0.0`` if there is none.
        """
        return max(ends.get(name, -math.inf) - self._clock(), 0.0)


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
    a rate limit or a temporary failure, the other candidates of the same host
    are put off until no others are left, so that one provider in trouble does
    not use up every place.

    Args:
        candidates: Model and host of each candidate, best first. Read one at a
            time, and no further than needed.
        attempt: Makes one request to a model.
        cooldowns: What to leave alone. Failures are added to it.
        max_candidates: Most models to ask; less than 1 counts as 1. A model
            whose host could not be reached at its last request is not counted.
        retries: Most further requests to a model after its first.
        max_wait: Longest time to wait for one model, all its retries together,
            in seconds; a negative one or NaN counts as 0.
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
    max_wait = max_wait if max_wait > 0 else 0.0
    attempts: list[Attempt] = []
    tried: set[str] = set()
    counted = 0  # of those tried, how many use up a place
    cooling: dict[str, float] = {}  # passed over -> seconds left
    struggling: set[str] = set()  # hosts

    def usable(model: str, host: str) -> bool:
        """Say whether a candidate may be asked now, and note it if it is cooling.

        Args:
            model: The model.
            host: Its host.

        Returns:
            Whether it was not tried yet and neither of the two is cooling.
        """
        if model in tried:
            return False
        left = max(cooldowns.model_left(model), cooldowns.host_left(host))
        if left > 0:
            cooling[model] = left
        return left <= 0

    for model, host in _in_turn(candidates, usable, struggling):
        tried.add(model)
        cooling.pop(model, None)
        stated: float | None = None
        slept = 0.0
        for retry in itertools.count():
            if prepare is not None:
                prepare(model)
            made, result = _request(model, attempt, clock)
            attempts.append(made)
            if not isinstance(result, TransportError):
                return model, result, tuple(attempts)
            _log.warning("%s", _describe(made))
            if isinstance(result, RateLimitedError) and result.retry_after is not None:
                stated = result.retry_after
            wait = _wait(result, retry, max_wait, rng) if retry < retries else None
            if wait is None or slept + wait > max_wait:
                _cool(cooldowns, model, host, result, stated)
                break
            sleep(wait)
            slept += wait
        if isinstance(result, (RateLimitedError, TransientError)):
            struggling.add(host)
        if not (isinstance(result, TransientError) and result.connection):
            counted += 1
        if counted >= max(max_candidates, 1):
            break
    raise FailoverError(_summary(attempts, cooling), tuple(attempts)) from None


def _in_turn(
    candidates: Iterable[tuple[str, str]],
    usable: Callable[[str, str], bool],
    struggling: Container[str],
) -> Iterator[tuple[str, str]]:
    """Put off the candidates of struggling hosts until no others are left.

    Args:
        candidates: Model and host of each candidate, read one at a time.
        usable: Says whether a candidate may be asked. Those that may not are
            dropped; those put off are looked at again when their turn comes.
        struggling: The hosts; the caller adds to them between two candidates.

    Yields:
        Model and host of the next candidate to ask.
    """
    put_off: list[tuple[str, str]] = []
    for model, host in candidates:
        if not usable(model, host):
            continue
        if host in struggling:
            put_off.append((model, host))
        else:
            yield model, host
    for model, host in put_off:
        if usable(model, host):
            yield model, host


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
    if isinstance(error, RateLimitedError):
        cooldowns.cool_model(model, _AFTER_RATE_LIMIT if stated is None else stated)
    elif isinstance(error, AccountError):
        cooldowns.cool_host(host, _AFTER_REFUSED_ACCOUNT)
    elif isinstance(error, ModelUnavailableError):
        cooldowns.cool_model(model, math.inf)
    elif isinstance(error, TransientError):
        cooldowns.cool_model(model, _AFTER_TEMPORARY_FAILURE)
        if error.connection:
            cooldowns.cool_host(host, _AFTER_TEMPORARY_FAILURE)
    elif not isinstance(error, ContextTooLongError):  # a shorter prompt may fit
        cooldowns.cool_model(model, _AFTER_REJECTED_REQUEST)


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
