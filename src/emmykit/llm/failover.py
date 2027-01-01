"""Trying one model after another until one answers.

The engine is given candidates in order and a function that makes one request.
What it does about a failure depends on its kind alone, that is, on the class of
the :class:`~emmykit.llm.transport.TransportError`. It knows no transport and no
policy: any other exception ends the run.

A run has two phases. In the first, each candidate that may be asked has its turn.
If none answers, the second one waits for those that will soon be usable again. If
there was nobody to ask in either, one candidate is asked before its rest is over.
"""

from __future__ import annotations

import itertools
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
    RequestRejectedError,
    TransientError,
    TransportError,
)

_log = logging.getLogger(__name__)

# Seconds to leave a model or a host alone after a failure.
_AFTER_RATE_LIMIT = 60.0  # if the provider stated no delay
_AFTER_REFUSED_ACCOUNT = 600.0
_AFTER_TEMPORARY_FAILURE = 30.0  # after a time-out: as long as it took, if longer
_LONGEST_AFTER_TIMEOUT = 600.0
_AFTER_REJECTED_REQUEST = 60.0

_NOT_READY = "not ready"  # the ``kind`` of what keeps a model from being asked

# What ends by itself, so that waiting is of use.
_PASSING = frozenset({RateLimitedError.kind, TransientError.kind, _NOT_READY})

# For how long to rest after these is a guess of ours, so a model may be usable before.
_GUESSED = frozenset({TransientError.kind, RequestRejectedError.kind})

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


class NotReadyError(Exception):
    """A request cannot be made within the time that it may be waited for.

    The function that prepares a request raises this to decline. It is no failure of
    the model.

    Attributes:
        seconds: How long it takes until the request could be made; more than 0.
    """

    def __init__(self, message: str, seconds: float) -> None:
        """Say what is in the way, and for how long.

        Args:
            message: What is in the way.
            seconds: How long it takes until the request could be made.
        """
        super().__init__(message)
        self.seconds = seconds


@dataclass(frozen=True)
class Rest:
    """For how long to leave a model or a host alone, and why.

    Attributes:
        seconds: The time that is left; ``math.inf`` means for the session.
        kind: The ``kind`` of the failure that caused it; ``""`` if not stated.
        detail: What the provider said, or what else is in the way.
    """

    seconds: float
    kind: str = ""
    detail: str = ""


class Cooldowns:
    """Models and hosts to leave alone for a while.

    Each cooldown ends by itself, unless :meth:`end` ends it. None is shortened. Of two
    that overlap, the one that lasts longer is kept, with its reason.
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
        self._hanging: dict[str, float] = {}  # host -> until when to ask it last
        self._turns: dict[str, float] = {}  # model -> when it last had one in vain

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

    def end(self, model: str, host: str, *, answered: bool) -> None:
        """Forget why a model and its host were left alone, as the model was asked.

        That was its turn among the models that rest, which is noted only if it did not
        answer. A model that answers has not had a turn, now or before, so that it does
        not go behind one that has yet to show that it works.

        Args:
            model: The model.
            host: Its host. It is no longer asked last either.
            answered: Whether the model answered.
        """
        self._models.pop(model, None)
        self._hosts.pop(host, None)
        self._hanging.pop(host, None)
        if answered:
            self._turns.pop(model, None)
        else:
            self._turns[model] = self._clock()

    def last_turn(self, model: str) -> float:
        """Say when a model last was asked before its rest was over, and did not answer.

        Args:
            model: The model.

        Returns:
            The time on the clock; ``-math.inf`` if it never was, or has answered such a
            request since.
        """
        return self._turns.get(model, -math.inf)

    def ask_host_last(self, host: str, seconds: float) -> None:
        """Prefer other hosts for a while, but leave this one in use.

        Args:
            host: The host.
            seconds: For how long.
        """
        until = self._clock() + seconds
        self._hanging[host] = max(until, self._hanging.get(host, until))

    def is_asked_last(self, host: str) -> bool:
        """Say whether other hosts are to be preferred to a host.

        Args:
            host: The host.

        Returns:
            Whether they are.
        """
        return self._hanging.get(host, -math.inf) > self._clock()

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
    prepare: Callable[[str, float], float] | None = None,
    last_resort: Iterable[tuple[str, str]] = (),
) -> tuple[str, Reply, tuple[Attempt, ...]]:
    """Ask one model after another until one answers.

    A candidate that is cooling down, or was tried already, is passed over. After
    any failure but a prompt that is too long, the other candidates of the same
    host are put off until no others are left, so that one provider in trouble
    does not use up every place. After a time-out of more than 30 s, later runs put
    them off too, for as long as the model rests: each run could hang on another of
    them. The first candidate is never put off for that.

    The last resort has its turn when the other candidates have run out, before those
    that were put off, or earlier if a single place is left of three or more. So
    providers in trouble, however many, do not keep it from its turn.

    A request has to be prepared, which can take a wait of its own. If a retry, or a
    request to any candidate but the first one, would have to wait for longer than the
    model may be waited for, it is not made, and the next candidate is asked. That
    alone neither lets the model rest nor takes a place; a failure before it does.

    If none answers, the run waits for the candidates that rest because of a rate
    limit or a temporary failure, or whose request could not be made: those that were
    tried, and those that were passed over. The one that is usable again first is
    asked first, once and without retries, then the next one. A model that hung in this
    run is not asked again in it. And the run ends if there seems to be no connection
    at all: if no request reached its host, one after a wait included, and the models
    that could still be waited for rest for that reason too.

    If no request was sent by then, one candidate is asked before its rest is over,
    once and without retries. It is one of those that rest only for a temporary failure,
    a time-out included, or for a rejected request: the one that was asked like this in
    vain longest ago, or never, and of several such the one that is back first. An
    answer to such a request wipes out the earlier ones of that model. A candidate
    that rests for a rate limit, that does not exist, or whose host refused the key is
    left alone. What comes of the request replaces the old rest.

    Args:
        candidates: Model and host of each candidate, best first. Read one at a
            time, and no further than needed.
        attempt: Makes one request to a model.
        cooldowns: What to leave alone. Failures are added to it, and a request that is
            made before a rest is over ends that rest.
        max_candidates: Most models to ask in each of the two phases; less than 1
            counts as 1. In the first, a model whose host could not be reached at
            its last request is not counted.
        retries: Most further requests to a model after its first.
        max_wait: Longest time to wait for one model, all its waits together, in
            seconds; a negative one or NaN counts as 0. What ``prepare`` waits
            counts too, except before the first request to the first candidate,
            which has no limit. ``max_wait`` is also the longest time to wait in the
            second phase, for all models together, and what is left of it goes for
            the request that is made before a rest is over.
        sleep: Waits for some seconds.
        clock: Gives the time in seconds, to time the requests.
        rng: Gives a random number from 0 to 1, to spread the retries.
        prepare: Called before each request, retries included: after any wait, and
            before the request is timed. It is given the model and the seconds that
            it may wait, ``math.inf`` for no limit, and returns how many it waited.
            It raises :class:`NotReadyError` if that is not enough.
        last_resort: More candidates, best first. Nothing is read from it until its
            turn.

    Returns:
        The model that answered, its reply, and every request that was made; the
        last one is ``"ok"``.

    Raises:
        FailoverError: No model answered. Any exception of ``attempt`` that is
            not a ``TransportError`` is passed on as it is. So is every other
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
    answer = run.take_turns(candidates, last_resort) or run.wait_for_one()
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
        prepare: Callable[[str, float], float] | None,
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
            prepare: Called before each request.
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
        self._unreached: set[str] = set()  # hosts, now or in an earlier run
        self._had_a_way = False  # whether a request that failed could be sent at all
        self._failed_otherwise = False  # than by not reaching the host
        self._asked_for: str | None = None  # the first candidate
        # Model -> host: passed over because one of the two was cooling, failed in a
        # way that passes, or not ready. Such a model may be of use later.
        self._later: dict[str, str] = {}
        # Model -> when its request can be made, and what is in the way until then.
        self._ready_at: dict[str, tuple[float, str]] = {}

    def take_turns(
        self,
        candidates: Iterable[tuple[str, str]],
        last_resort: Iterable[tuple[str, str]],
    ) -> tuple[str, Reply] | None:
        """Go through the first phase: ask the candidates that are usable now.

        Args:
            candidates: Model and host of each candidate, best first.
            last_resort: The same, for those that have their turn last.

        Returns:
            The model that answered and its reply; ``None`` if none did.
        """
        source = iter(candidates)
        in_order = itertools.chain(self._all_but_one(source), last_resort, source)
        for model, host in self._in_turn(in_order):
            reply = self._turn(model, host)
            if reply is not None:
                return model, reply
            if self._counted >= self._places:
                break
        return None

    def wait_for_one(self) -> tuple[str, Reply] | None:
        """Go through the second phase: wait for the models that are back soon.

        If there was no request to send by its end, one model is asked early.

        Returns:
            The model that answered and its reply; ``None`` if none did.
        """
        left = self._max_wait
        asked = 0
        while asked < self._places:
            waits = self._waits(_PASSING)
            if not waits or waits[0][0] > left:
                break
            wait, model = waits[0]
            if wait > 0:
                _log.warning(
                    "No model answered; waiting %d s until %s can be asked again",
                    math.ceil(wait),
                    model,
                )
                self._sleep(wait)
                left -= wait
            # No time to wait here: another model may be ready before this one.
            waited = self._get_ready(model, 0.0)
            if waited is None:
                continue
            left -= waited
            asked += 1
            host = self._later.pop(model)
            result = self._ask(model)
            if not isinstance(result, TransportError):
                return model, result
            self._failed(host, result, _stated(result))
            if self._seems_offline():
                break
        return self._ask_early(left)

    def _ask_early(self, left: float) -> tuple[str, Reply] | None:
        """Ask one model before its rest is over, if no request was sent in this run.

        The models take turns, from run to run. One that answers keeps its place.

        Args:
            left: How long a stand-in may be waited for, in seconds. If the request to
                one cannot be made in that time, the next one is looked at.

        Returns:
            The model that answered and its reply; ``None`` if it did not, or if there
            was no model to ask.
        """
        if self._had_a_way:
            return None
        end = self._clock() + left
        # In turn, or a model that fails each time would be back first, and asked, on
        # every call. Those that are equal, as they never had a turn, stay in order.
        for _, model in sorted(
            self._waits(_GUESSED), key=lambda wait: self._cooldowns.last_turn(wait[1])
        ):
            no_limit = model == self._asked_for
            may_wait = math.inf if no_limit else max(end - self._clock(), 0.0)
            if self._get_ready(model, may_wait) is None:
                continue
            _log.warning(
                "No model is usable, or back soon enough; asking %s once, before its "
                "rest is over",
                model,
            )
            host = self._later.pop(model)
            result = self._ask(model)
            # First, as a longer old rest would hide the new one from the next run.
            self._cooldowns.end(
                model, host, answered=not isinstance(result, TransportError)
            )
            if not isinstance(result, TransportError):
                return model, result
            self._failed(host, result, _stated(result))
            return None
        return None

    def summary(self) -> str:
        """Say why there is no answer.

        Returns:
            What was tried, or why nothing was.
        """
        asked = {made.model for made in self.attempts}
        left_alone: dict[str, Rest] = {}  # by model or host, whichever rests longest
        for model, host in self._later.items():
            rests = self._rests(model, host)
            if model not in asked and rests:
                name, rest = max(rests, key=lambda named: named[1].seconds)
                left_alone[name] = rest
        return _summary(self.attempts, left_alone)

    def _all_but_one(
        self, candidates: Iterator[tuple[str, str]]
    ) -> Iterator[tuple[str, str]]:
        """Hand out candidates until a single place is left.

        Args:
            candidates: Model and host of each candidate.

        Yields:
            Model and host of the next candidate. All of them, if there are only one
            or two places: the best stand-in is to have the second.
        """
        for candidate in candidates:
            yield candidate
            if self._places > 2 and self._places - self._counted <= 1:
                return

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
            if self._asked_for is None:
                self._asked_for = model
            if not self._usable(model, host):
                continue
            if host in self._struggling or (
                model != self._asked_for and self._cooldowns.is_asked_last(host)
            ):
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
            rest = self._cooldowns.host_rest(host)
            if rest is not None and rest.kind == TransientError.kind:
                self._unreached.add(host)  # nothing else lets a host rest like that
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
        error: TransportError | None = None  # of the last request
        stated: float | None = None
        waited = 0.0
        retry = 0
        while True:
            no_limit = error is None and model == self._asked_for
            may_wait = math.inf if no_limit else self._max_wait - waited
            spent = self._get_ready(model, may_wait)
            if spent is None:
                break
            waited += 0.0 if no_limit else spent
            result = self._ask(model)
            if not isinstance(result, TransportError):
                return result
            error = result
            stated = _stated(error, stated)
            wait = (
                _wait(error, retry, self._max_wait, self._rng)
                if retry < self._retries
                else None
            )
            if wait is None or waited + wait > self._max_wait:
                break
            self._sleep(wait)
            waited += wait
            retry += 1
        if spent is None or (
            error is not None and error.kind in _PASSING and not _hung(error)
        ):
            self._later[model] = host
        if error is not None:
            self._failed(host, error, stated)
            if not _is_unreached(error):
                self._counted += 1
        return None

    def _get_ready(self, model: str, may_wait: float) -> float | None:
        """Prepare a request.

        Args:
            model: The model to ask.
            may_wait: How long that may take, in seconds.

        Returns:
            How long was waited; ``None`` if the request cannot be made in time.
        """
        if self._prepare is None:
            return 0.0
        try:
            return self._prepare(model, may_wait)
        except NotReadyError as error:
            self._ready_at[model] = (self._clock() + error.seconds, str(error))
            return None

    def _ask(self, model: str) -> Reply | TransportError:
        """Make one request, and note it.

        Args:
            model: The model to ask.

        Returns:
            The reply or the error.
        """
        made, result = _request(model, self._attempt, self._clock)
        self.attempts.append(made)
        if isinstance(result, TransportError):
            _log.warning("%s", _describe(made))
            if _had_no_way(result) or not _is_unreached(result):
                self._failed_otherwise = True
            if not _had_no_way(result):
                self._had_a_way = True
        return result

    def _failed(self, host: str, error: TransportError, stated: float | None) -> None:
        """Draw the consequences of the last request, after which a model is given up.

        Args:
            host: The model's host.
            error: Why the request failed.
            stated: The last delay that the provider asked for, if any.
        """
        _cool(self._cooldowns, self.attempts[-1], host, error, stated)
        if not isinstance(error, ContextTooLongError):
            self._struggling.add(host)
        if _is_unreached(error):
            self._unreached.add(host)

    def _rests(self, model: str, host: str) -> list[tuple[str, Rest]]:
        """Find what keeps a model from being asked now.

        Args:
            model: The model.
            host: Its host.

        Returns:
            Its host's rest, its own, and the time until its request can be made, as
            far as they are in force, each with the name of who rests.
        """
        ready_at, reason = self._ready_at.get(model, (-math.inf, ""))
        left = ready_at - self._clock()
        found = (
            (host, self._cooldowns.host_rest(host)),
            (model, self._cooldowns.model_rest(model)),
            (model, Rest(left, _NOT_READY, reason) if left > 0 else None),
        )
        return [(name, rest) for name, rest in found if rest is not None]

    def _waits(self, reasons: frozenset[str]) -> list[tuple[float, str]]:
        """List the models that rest for certain reasons only.

        Args:
            reasons: The kinds of failure.

        Returns:
            Seconds until a model is usable again, and the model; the one that is back
            first comes first.
        """
        waits = [
            (wait, model)
            for model, host in self._later.items()
            if (wait := self._time_until(model, host, reasons)) is not None
        ]
        return sorted(waits, key=lambda wait: wait[0])  # those that are equal stay put

    def _time_until(
        self, model: str, host: str, reasons: frozenset[str] = _PASSING
    ) -> float | None:
        """Say when a model is usable again.

        Args:
            model: The model.
            host: Its host.
            reasons: Kinds of failure; by default those for which waiting is of use.

        Returns:
            Seconds; ``None`` if it, or its host, rests for any other reason.
        """
        rests = [rest for _, rest in self._rests(model, host)]
        if any(rest.kind not in reasons for rest in rests):
            return None
        return max((rest.seconds for rest in rests), default=0.0)

    def _seems_offline(self) -> bool:
        """Say whether all that is known points to a connection that is gone.

        Returns:
            Whether every request of this run failed because its host could not be
            reached, and there is no model to wait for that rests for another reason.
        """
        return not self._failed_otherwise and all(
            host in self._unreached
            for model, host in self._later.items()
            if self._time_until(model, host) is not None
        )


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


def _is_unreached(error: TransportError) -> bool:
    """Say whether a request did not get to its host.

    Args:
        error: Why it failed.

    Returns:
        Whether no connection was made.
    """
    return isinstance(error, TransientError) and error.connection


def _had_no_way(error: TransportError) -> bool:
    """Say whether there was no way to send a request, so that nobody was asked.

    Args:
        error: Why it failed.

    Returns:
        Whether no connection was made for a reason of its own, such as a library that
        is missing.
    """
    return _is_unreached(error) and error.kind != TransientError.kind


def _hung(error: TransportError) -> bool:
    """Say whether a host took a request and then did not answer in time.

    Args:
        error: Why the request failed.

    Returns:
        Whether it did. A connection that was not made in time is another matter.
    """
    return (
        isinstance(error, TransientError) and error.timed_out and not error.connection
    )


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
    made: Attempt,
    host: str,
    error: TransportError,
    stated: float | None,
) -> None:
    """Leave a model, or its host, alone after its last failure.

    Args:
        cooldowns: Where to note it.
        made: The last request to the model.
        host: The model's host.
        error: Why the request failed.
        stated: The last delay that the provider asked for, if any.
    """
    why = (made.outcome, made.detail)
    if isinstance(error, RateLimitedError):
        seconds = _AFTER_RATE_LIMIT if stated is None else stated
        cooldowns.cool_model(made.model, seconds, *why)
    elif isinstance(error, AccountError):
        cooldowns.cool_host(host, _AFTER_REFUSED_ACCOUNT, *why)
    elif isinstance(error, ModelUnavailableError):
        cooldowns.cool_model(made.model, math.inf, *why)
    elif isinstance(error, TransientError):
        seconds = _AFTER_TEMPORARY_FAILURE
        if error.timed_out and made.seconds > seconds:
            seconds = min(made.seconds, _LONGEST_AFTER_TIMEOUT)
            cooldowns.ask_host_last(host, seconds)  # its other models may hang too
        cooldowns.cool_model(made.model, seconds, *why)
        if error.connection:
            cooldowns.cool_host(host, seconds, *why)
    elif not isinstance(error, ContextTooLongError):  # a shorter prompt may fit
        cooldowns.cool_model(made.model, _AFTER_REJECTED_REQUEST, *why)


def _describe(attempt: Attempt) -> str:
    """Put a failed attempt into words.

    Args:
        attempt: The attempt.

    Returns:
        The model, the kind of failure and, if there is one, the detail.
    """
    detail = f" ({attempt.detail})" if attempt.detail else ""
    return f"{attempt.model}: {attempt.outcome}{detail}"


def _summary(attempts: Sequence[Attempt], left_alone: Mapping[str, Rest]) -> str:
    """Say why there is no answer.

    Args:
        attempts: The requests that were made.
        left_alone: The models that were not asked, or their hosts, and why.

    Returns:
        One entry for each model and kind of failure, with the last detail, and
        what was left alone; or, if no request was made, the reason.
    """
    if attempts:
        alike: dict[tuple[str, str], list[Attempt]] = {}
        for made in attempts:
            alike.setdefault((made.model, made.outcome), []).append(made)
        text = "No model answered: " + "; ".join(
            _describe(group[-1]) + (f", {len(group)} times" if len(group) > 1 else "")
            for group in alike.values()
        )
        if left_alone:
            text += ". Left alone: "
    elif left_alone:
        text = "No model was tried, as every candidate is left alone: "
    else:
        return "No model was tried, as there were no candidates"
    text += _describe_rests(left_alone)
    if any(rest.kind != _NOT_READY for rest in left_alone.values()):
        text += ". A new LLMs object starts afresh"
    return text


def _describe_rests(left_alone: Mapping[str, Rest]) -> str:
    """Put into words who is left alone, for how long and why.

    Args:
        left_alone: The models or hosts.

    Returns:
        One entry for all that rest alike, the one that is back first first.
    """
    alike: dict[str, list[str]] = {}
    for name, rest in sorted(left_alone.items(), key=lambda named: named[1].seconds):
        period = (
            "for the rest of this session"
            if math.isinf(rest.seconds)
            else f"for {math.ceil(rest.seconds)} s"
        )
        why = ": ".join(filter(None, (rest.kind, rest.detail)))
        alike.setdefault(period + (f" ({why})" if why else ""), []).append(name)
    return "; ".join(f"{', '.join(names)} {text}" for text, names in alike.items())
