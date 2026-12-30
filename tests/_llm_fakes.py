"""A transport that answers by script and a rate log with measured speeds, shared by the LLM tests."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from emmykit.llm.catalogue import HostInfo
from emmykit.llm.rate_log import RateLog
from emmykit.llm.transport import Reply, Request

# The text of a reply, a whole reply, an error to raise, or a function that is
# called with the request and gives one of these.
type Outcome = str | Reply | BaseException | Callable[[Request], Outcome]

# Headers of an OpenAI response that state 600 requests and 70,000 tokens, in and
# out together, a minute. The figures are made up.
OPENAI_LIMITS = {
    "x-ratelimit-limit-requests": "600",
    "x-ratelimit-remaining-requests": "599",
    "x-ratelimit-reset-requests": "100ms",
    "x-ratelimit-limit-tokens": "70000",
}


def measured_speeds(log: Path, speeds: Mapping[str, int]) -> Path:
    """Write a rate log in which each model has replied once, in 2 s.

    Args:
        log: Where to write the rate log.
        speeds: Model -> the tokens a second of its one reply.

    Returns:
        ``log``.
    """
    for model, rate in speeds.items():
        RateLog(log).finish(model, None, tokens_out=2 * rate, seconds=2.0)
    return log


class ScriptedTransport:
    """Answers or fails by script, and sends nothing.

    Attributes:
        requests: Every request it was to send, in order.
        counted: Every request whose prompt it was to count, in order.
        otherwise: What comes of every request after the script; a test may
            change it between requests.
    """

    def __init__(
        self,
        *script: Outcome,
        otherwise: Outcome = "ok",
        tokens: int | Callable[[Request], int | None] | None = None,
    ) -> None:
        """Set the script.

        Args:
            *script: What comes of each request, in order.
            otherwise: What comes of every request after those.
            tokens: How long every prompt is, or a function that says it;
                ``None`` means that it cannot say.
        """
        self.requests: list[Request] = []
        self.counted: list[Request] = []
        self._script = list(script)
        self.otherwise = otherwise
        self._tokens = tokens

    @property
    def models(self) -> list[str]:
        """The model of each request, in order."""
        return [request.model for request in self.requests]

    def handles(self, host: HostInfo | None) -> bool:
        """Take every host.

        Args:
            host: Ignored.

        Returns:
            ``True``.
        """
        return True

    def send(self, request: Request) -> Reply:
        """Keep a request, and answer or fail as the script says.

        Args:
            request: The request.

        Returns:
            The scripted reply.

        Raises:
            BaseException: The scripted error.
        """
        self.requests.append(request)
        outcome = self._script.pop(0) if self._script else self.otherwise
        while callable(outcome):
            outcome = outcome(request)
        if isinstance(outcome, BaseException):
            raise outcome
        return Reply(outcome) if isinstance(outcome, str) else outcome

    def count_tokens(self, request: Request) -> int | None:
        """Keep a request to measure, and give the scripted length.

        Args:
            request: The request.

        Returns:
            The length of its prompt.
        """
        self.counted.append(request)
        return self._tokens(request) if callable(self._tokens) else self._tokens
