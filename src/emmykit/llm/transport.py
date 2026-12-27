"""What every LLM transport shares.

A *transport* is one way of sending one request. This module holds what it is
given, what it returns, the errors it raises, and what the transports need to read
an answer and to word an error. The errors say what went wrong; what to do about each
is the caller's business.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, ClassVar, Final, Protocol

from emmykit.llm.catalogue import CatalogueEntry, HostInfo

_log = logging.getLogger(__name__)

CONNECT_TIMEOUT: Final = 10.0  # seconds; the answer may take longer
MAX_MESSAGE: Final = 300  # characters of an error message
_PIECE: Final = 20  # characters that show that a text repeats a prompt
_MAX_PLACES: Final = 20  # places of one phrase that are looked at

# What providers write in a refusal, in lower case.
SPENT_QUOTA: Final = "exceeded your current quota"
ACCOUNT_WORDS: Final = (
    "insufficient_quota",
    SPENT_QUOTA,
    "credit balance",
    "billing_not_active",
    "account is not active",
    "billing_hard_limit_reached",
    "billing hard limit",
    "used all available credits",
    "monthly spending limit",
    "specified api usage limits",
    "api key not valid",
    "incorrect api key provided",
)
TOO_LONG_WORDS: Final = (
    "context_length_exceeded",
    "contextwindowexceeded",
    "prompt is too long",
    "prompt_too_long",
    "maximum context length",
    "maximum prompt length",
    "exceed the configured limit",
    "exceeds the maximum number of tokens allowed",
)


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
        sent: Whether the request was sent. A transport that refuses before it
            sends says ``False``, so that nothing stays counted against the
            rate limits. An error whose class does not set it counts as sent.
    """

    kind: ClassVar[str]
    headers: Mapping[str, str]
    sent: bool = True  # for a caller's subclass that does not call __init__

    def __init__(
        self,
        message: str,
        *,
        headers: Mapping[str, str] | None = None,
        sent: bool = True,
    ) -> None:
        """Describe a failure.

        Args:
            message: What went wrong, without keys, prompt or reply text.
            headers: Headers of the refusal.
            sent: Whether the request was sent.
        """
        super().__init__(message)
        self.headers = {name.lower(): value for name, value in (headers or {}).items()}
        self.sent = sent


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
        sent: bool = True,
    ) -> None:
        """Describe a rate limit.

        Args:
            message: What went wrong, without keys, prompt or reply text.
            headers: Headers of the refusal.
            retry_after: Seconds the provider asks to wait.
            sent: Whether the request was sent.
        """
        super().__init__(message, headers=headers, sent=sent)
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
        sent: bool | None = None,
    ) -> None:
        """Describe a temporary failure.

        Args:
            message: What went wrong, without keys, prompt or reply text.
            headers: Headers of the refusal.
            connection: Whether the host was not reached at all.
            timed_out: Whether the request timed out.
            sent: Whether the request was sent. ``None``, the default, means that
                it was, unless the host was not reached.
        """
        sent = not connection if sent is None else sent
        super().__init__(message, headers=headers, sent=sent)
        self.connection = connection
        self.timed_out = timed_out


class RequestRejectedError(TransportError):
    """The request was refused, or its answer could not be used."""

    kind: ClassVar[str] = "request rejected"


class Transport(Protocol):
    """A way of sending requests.

    In strict mode, a request has ``pin_address`` set, and the transport has to keep
    it to ``request.host``. It sends the request to that host's own address with that
    host's own key, whatever a variable or a setting of its library says, and adds no
    other service's credential. If it cannot be sure of that, it sends nothing and
    raises a :class:`TransportError` with ``sent=False``, as for any failure before
    it sends. ``LLMs`` relies on this: it checks what is known
    to be in LiteLLM's way, and not what another transport does.
    """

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


def whole_number(value: Any) -> int | None:
    """Accept a whole number that is not negative.

    Args:
        value: Anything.

    Returns:
        The number, or ``None`` for anything else, ``True`` included.
    """
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def no_answer(
    links: Iterable[BaseException],
    *,
    connection: bool = False,
    timed_out: bool = False,
    timeout: float | None = None,
) -> str:
    """Word a failure that no server explained, without quoting any answer.

    Args:
        links: The exception and its causes, the root last.
        connection: Whether the host was not reached at all.
        timed_out: Whether the request timed out.
        timeout: Seconds that the answer had, if known.

    Returns:
        What happened, then what the system said if it was the cause, and the names
        of the exceptions last; at most 300 characters.
    """
    chain = list(links)
    if connection:
        what = "could not connect in time" if timed_out else "could not connect"
    elif timed_out:
        what = "timed out" if timeout is None else f"timed out after {timeout:g} s"
    else:
        what = "No usable answer"
    root = chain[-1]
    reason = f": {root}" if isinstance(root, OSError) and not timed_out else ""
    names = ", ".join(dict.fromkeys(type(link).__name__ for link in chain))
    return f"{what}{reason} ({names})"[:MAX_MESSAGE]


def repeats_prompt(text: str, messages: Iterable[Mapping[str, str]]) -> bool:
    """Say whether an error text repeats some of the prompt.

    A short message counts when the text holds all of it, as a word of its own. A
    provider may cut a longer one, so that counts when 20 characters in a row, of
    those that may be shown, occur in it.

    Args:
        text: The whole error text, with its white space reduced.
        messages: The messages of the request.

    Returns:
        Whether it does.
    """
    shown = text[: MAX_MESSAGE + _PIECE]
    pieces = {shown[at : at + _PIECE] for at in range(len(shown) - _PIECE + 1)}
    for message in messages:
        content = str(message.get("content") or "").strip()
        escaped = (  # as Python or JSON does
            repr(content)[1:-1],
            json.dumps(content)[1:-1],
            json.dumps(content, ensure_ascii=False)[1:-1],
        )
        for form in {" ".join(form.split()) for form in (content, *escaped)} - {""}:
            if len(form) < _PIECE:
                if re.search(rf"(?<!\w){re.escape(form)}(?!\w)", text):
                    return True
            elif any(piece in form for piece in pieces):
                return True
    return False


def account_words(words: str, messages: Iterable[Mapping[str, str]]) -> list[str]:
    """Find what a refusal says about the account, leaving out a quoted prompt.

    A phrase of :data:`ACCOUNT_WORDS` that the prompt holds does not count where
    the refusal repeats the prompt around it. It still counts if it also stands
    elsewhere in the refusal. To bound the work, only its first 20 places are
    looked at.

    Args:
        words: What the refusal says, in lower case.
        messages: The messages of the request.

    Returns:
        The phrases that count, in the order of :data:`ACCOUNT_WORDS`.
    """
    found = [phrase for phrase in ACCOUNT_WORDS if phrase in words]
    if not found:
        return found
    # Lower case only: repeats_prompt() needs the line breaks to know their escapes.
    prompt = [
        {"content": str(message.get("content") or "").lower()} for message in messages
    ]
    reduced = [" ".join(message["content"].split()) for message in prompt]
    # A response body escapes a quote's backslashes once more.
    text = " ".join(words.replace("\\\\", "\\").split())
    counted = []
    for phrase in found:
        places = itertools.islice(re.finditer(re.escape(phrase), text), _MAX_PLACES)
        if not any(phrase in content for content in reduced) or not all(
            _is_quoted(text, at.start(), len(phrase), prompt) for at in places
        ):
            counted.append(phrase)
    return counted


def _is_quoted(
    text: str, at: int, length: int, messages: Iterable[Mapping[str, str]]
) -> bool:
    """Say whether one part of an error text stands in a repetition of the prompt.

    :func:`repeats_prompt` reads only the start of a text, so it is given each
    short stretch that holds the whole part.

    Args:
        text: The error text, with its white space reduced.
        at: Where the part starts.
        length: Its length.
        messages: The messages of the request.

    Returns:
        Whether one of the stretches repeats the prompt.
    """
    width = max(_PIECE, length)
    first = max(0, at + length - width)
    return any(
        repeats_prompt(text[start : start + width], messages)
        for start in range(first, at + 1)
    )
