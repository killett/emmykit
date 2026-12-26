"""What every LLM transport shares.

A *transport* is one way of sending one request. This module holds what it is
given, what it returns, the errors it raises and two helpers. The errors say what
went wrong; what to do about each is the caller's business.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, ClassVar, Protocol

from emmykit.llm.catalogue import CatalogueEntry, HostInfo

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Request:
    """One prompt for one model.

    Attributes:
        model: Canonical name, or a name as the caller gave it.
        messages: Chat messages. Left out of ``repr``.
        max_tokens: Longest reply allowed, in tokens.
        temperature: Sampling temperature; ``None`` means send none.
        timeout: Seconds to wait.
        row: The model's catalogue row; ``None`` if it is not in the catalogue.
        host: The host to send to, when known. Left out of ``repr``, as a
            server's address can hold a password.
        api_key: Key for a local server. Left out of ``repr``.
        pin_address: Whether only the host's own address will do (strict mode).
    """

    model: str
    messages: tuple[Mapping[str, str], ...] = field(repr=False)
    max_tokens: int
    temperature: float | None
    timeout: float
    row: CatalogueEntry | None = None
    host: HostInfo | None = field(default=None, repr=False)
    api_key: str | None = field(default=None, repr=False)
    pin_address: bool = False


@dataclass(frozen=True)
class Reply:
    """A model's answer.

    Attributes:
        text: The reply text. Left out of ``repr``.
        finish_reason: Why the model stopped, if stated.
        tokens_in: Tokens in the prompt, if stated.
        tokens_out: Tokens in the reply, if stated.
        headers: Response headers, under lower-case names.
    """

    text: str = field(repr=False)
    finish_reason: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    headers: Mapping[str, str] = field(default_factory=dict)


class TransportError(RuntimeError):
    """A request that failed. Each subclass is one kind of failure.

    Attributes:
        kind: Short name of the kind of failure.
        headers: Headers of the refusal, under lower-case names; may be empty.
    """

    kind: ClassVar[str]
    headers: Mapping[str, str]

    def __init__(
        self, message: str, *, headers: Mapping[str, str] | None = None
    ) -> None:
        """Describe a failure.

        Args:
            message: What went wrong, without keys, prompt or reply text.
            headers: Headers of the refusal.
        """
        super().__init__(message)
        self.headers = {name.lower(): value for name, value in (headers or {}).items()}


class RateLimitedError(TransportError):
    """Too many requests.

    Attributes:
        retry_after: Seconds the provider asks to wait, if stated.
    """

    kind: ClassVar[str] = "rate limited"

    def __init__(
        self,
        message: str,
        *,
        headers: Mapping[str, str] | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Describe a rate limit.

        Args:
            message: What went wrong, without keys, prompt or reply text.
            headers: Headers of the refusal.
            retry_after: Seconds the provider asks to wait.
        """
        super().__init__(message, headers=headers)
        self.retry_after = retry_after


class AccountError(TransportError):
    """The account was refused: a bad key, or a used-up quota or credit."""

    kind: ClassVar[str] = "account refused"


class ModelUnavailableError(TransportError):
    """The model cannot be used."""

    kind: ClassVar[str] = "model unavailable"


class ContextTooLongError(TransportError):
    """The prompt is too long for the model."""

    kind: ClassVar[str] = "prompt too long"


class TransientError(TransportError):
    """A failure that may pass.

    Attributes:
        connection: Whether the host was not reached at all.
        timed_out: Whether the request timed out.
    """

    kind: ClassVar[str] = "temporary failure"

    def __init__(
        self,
        message: str,
        *,
        headers: Mapping[str, str] | None = None,
        connection: bool = False,
        timed_out: bool = False,
    ) -> None:
        """Describe a temporary failure.

        Args:
            message: What went wrong, without keys, prompt or reply text.
            headers: Headers of the refusal.
            connection: Whether the host was not reached at all.
            timed_out: Whether the request timed out.
        """
        super().__init__(message, headers=headers)
        self.connection = connection
        self.timed_out = timed_out


class RequestRejectedError(TransportError):
    """The request was refused, or its answer could not be used."""

    kind: ClassVar[str] = "request rejected"


class Transport(Protocol):
    """A way of sending requests."""

    def handles(self, host: HostInfo | None) -> bool:
        """Say whether this transport sends to a host.

        Args:
            host: The host, or ``None`` when it is not known.

        Returns:
            Whether :meth:`send` can be used for the host.
        """
        ...

    def send(self, request: Request) -> Reply:
        """Send one request, once.

        Args:
            request: What to send.

        Returns:
            The model's answer.

        Raises:
            TransportError: The request failed.
            ImportError: The library the transport needs is missing.
        """
        ...

    def count_tokens(self, request: Request) -> int | None:
        """Count the tokens of a request's prompt.

        Args:
            request: The request to measure.

        Returns:
            The number of tokens, or ``None`` if the transport cannot say.
        """
        ...


def retry_delay(headers: Mapping[str, str], *, now: datetime) -> float | None:
    """Read how long a provider asks to wait before the next request.

    ``retry-after-ms`` (milliseconds) is preferred to ``retry-after``, which
    holds seconds or an HTTP date.

    Args:
        headers: Response headers, under lower-case names.
        now: The current time, with a time zone.

    Returns:
        Seconds to wait, zero for a date that has passed; ``None`` if neither
        header holds a usable value.
    """
    for name, per_second in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        value = headers.get(name)
        if not isinstance(value, str):
            continue
        try:
            number = float(value)
        except ValueError:
            continue
        if math.isfinite(number) and number >= 0:
            return number / per_second
    date = headers.get("retry-after")
    if not isinstance(date, str):
        return None
    try:
        when = parsedate_to_datetime(date)
        if when.tzinfo is None:  # "-0000": UTC, from an unstated zone
            when = when.replace(tzinfo=UTC)
        return max((when - now).total_seconds(), 0.0)
    except (TypeError, ValueError, OverflowError, IndexError):
        return None


def _as_text(content: Any) -> str:
    """Turn message content into text.

    Args:
        content: A string, a list of segments, ``None`` or anything else.

    Returns:
        The text segments joined; ``""`` for ``None``.
    """
    if content is None:
        return ""
    if isinstance(content, list):  # Anthropic / segment-style content
        parts = []
        for segment in content:
            if isinstance(segment, dict):
                if isinstance(segment.get("text"), str):
                    parts.append(segment["text"])
                elif segment.get("type") == "output_text" and isinstance(
                    segment.get("content"), str
                ):
                    parts.append(segment["content"])
        return "".join(parts)
    return content if isinstance(content, str) else str(content)


def _delta_text(response: Any) -> Any:
    """Read a streaming fragment (best effort).

    Args:
        response: A dict-like response.

    Returns:
        The first choice's ``content``, or else ``text``, as found.

    Raises:
        KeyError: The fragment has neither field.
    """
    delta = response["choices"][0]["delta"]
    found = [delta[key] for key in ("content", "text") if key in delta]
    if not found:
        raise KeyError("content")
    return next((value for value in found if value is not None), None)


def _field(owner: Any, name: str) -> Any:
    """Read a field of a mapping or of an object.

    Args:
        owner: The mapping or the object.
        name: The field.

    Returns:
        Its value.
    """
    return owner[name] if isinstance(owner, Mapping) else getattr(owner, name)


def _no_content(response: Any) -> str:
    """Read an answer whose message has no ``content``.

    A model that spends its whole limit on reasoning can answer like that.

    Args:
        response: A response, in dict or object form.

    Returns:
        ``""``.

    Raises:
        TypeError: There is no message.
        ValueError: The message has content after all, which no reader found.
    """
    message = _field(_field(response, "choices")[0], "message")
    if message is None or isinstance(message, (str, bytes, int, float, list, tuple)):
        raise TypeError("message")
    if (
        "content" in message
        if isinstance(message, Mapping)
        else hasattr(message, "content")
    ):
        raise ValueError("content")
    return ""


# Where the shapes of a response keep their text, in the order they are tried.
_READERS: tuple[tuple[str, Callable[[Any], Any]], ...] = (
    ("pydantic-like", lambda r: r.choices[0].message.content),
    ("dict-like", lambda r: r["choices"][0]["message"]["content"]),
    ("object-like", lambda r: r.choices[0].message["content"]),
    # Completion style, with no chat message wrapper.
    ("completion-style dict", lambda r: r["choices"][0]["text"]),
    ("completion-style object", lambda r: r.choices[0].text),
    ("delta", _delta_text),
    ("no content", _no_content),
)


def reply_text(response: Any) -> str:
    """Find the text of a chat or completion response, in dict or object form.

    Args:
        response: What a provider's library or server returned.

    Returns:
        The reply text: ``""`` if the field holds ``None`` or the message has no
        such field, and the segments joined if it holds a list.

    Raises:
        RequestRejectedError: The response has no choice, or its first choice has
            neither a message nor a text.
    """
    for shape, read in _READERS:
        try:
            return _as_text(read(response))
        except Exception as error:  # noqa: BLE001 - any shape may fail
            # Only the error's type: its message can quote the reply.
            _log.debug("%s extraction failed: %s", shape, type(error).__name__)
    raise RequestRejectedError("unreadable answer")
