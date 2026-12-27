"""Local model servers, called directly with the standard library.

llama.cpp, vLLM and others speak OpenAI's chat format. LiteLLM would send such a
request, with the prompt and the server's key, through whatever proxy the
environment names. Here no proxy is used and no redirect is followed, so both
reach the configured server only.

The timeout is for the whole exchange: a server that sends a byte now and then
does not get a new timeout with each one. Connecting has a shorter limit of its own.
"""

from __future__ import annotations

import http.client
import io
import json
import socket
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from email.message import Message
from functools import partial
from typing import Any, Final
from urllib import error as urlerror
from urllib import request as urlrequest

from emmykit.llm.catalogue import HostInfo
from emmykit.llm.transport import (
    CONNECT_TIMEOUT,
    MAX_MESSAGE,
    TOO_LONG_WORDS,
    AccountError,
    ContextTooLongError,
    ModelUnavailableError,
    RateLimitedError,
    Reply,
    Request,
    RequestRejectedError,
    TransientError,
    TransportError,
    account_words,
    no_answer,
    repeats_prompt,
    reply_text,
    retry_delay,
    whole_number,
)

_MAX_ANSWER: Final = 64 * 1024 * 1024  # bytes read of an answer
_MAX_REFUSAL: Final = 64 * 1024  # bytes read of an error's body
_CHUNK: Final = 64 * 1024

# llama.cpp's own name for a prompt that does not fit, besides the usual words.
_LOCAL_TOO_LONG_WORDS: Final = (*TOO_LONG_WORDS, "exceed_context_size_error")


class _DeadlineReader(io.RawIOBase):
    """Reads a socket, giving each wait only the time left until a deadline.

    Every byte of an answer passes here: status line, headers and body.
    """

    def __init__(self, sock: socket.socket, deadline: float) -> None:
        """Read from a socket.

        Args:
            sock: The connected socket.
            deadline: When to give up, on the clock of ``time.monotonic``.
        """
        super().__init__()
        self._sock = sock
        # Holds the socket open after the connection lets go of it.
        self._raw = sock.makefile("rb", buffering=0)
        self._deadline = deadline

    def readable(self) -> bool:
        """Say that the stream can be read.

        Returns:
            ``True``.
        """
        return True

    def readinto(self, buffer: Any) -> int | None:
        """Read what has arrived, waiting if nothing has.

        Args:
            buffer: Where to put it.

        Returns:
            The number of bytes read; 0 at the end.

        Raises:
            TimeoutError: The deadline has passed.
        """
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("timed out")
        self._sock.settimeout(left)
        return self._raw.readinto(buffer)

    def close(self) -> None:
        """Close the stream and let go of the socket."""
        self._raw.close()
        super().close()


class _Response(http.client.HTTPResponse):
    """A response that must arrive before a deadline."""

    def __init__(
        self, sock: socket.socket, *args: Any, deadline: float, **kwargs: Any
    ) -> None:
        """Prepare to read a response.

        Args:
            sock: The connected socket.
            *args: Passed on to ``HTTPResponse``.
            deadline: When to give up, on the clock of ``time.monotonic``.
            **kwargs: Passed on to ``HTTPResponse``.
        """
        super().__init__(sock, *args, **kwargs)
        self.fp.close()
        self.fp = io.BufferedReader(_DeadlineReader(sock, deadline))


class _Exchange(urlrequest.HTTPHandler, urlrequest.HTTPSHandler):
    """Opens the connection of one request and notes whether it was made.

    Attributes:
        connected: Whether the server was reached.
    """

    def __init__(self, deadline: float) -> None:
        """Set the time by which the answer must be there.

        Args:
            deadline: On the clock of ``time.monotonic``.
        """
        super().__init__()
        self.connected = False
        self._deadline = deadline

    def http_open(self, req: urlrequest.Request) -> http.client.HTTPResponse:
        """Send a request over HTTP.

        Args:
            req: The request.

        Returns:
            The response.
        """
        return self.do_open(partial(self._connect, http.client.HTTPConnection), req)

    def https_open(self, req: urlrequest.Request) -> http.client.HTTPResponse:
        """Send a request over HTTPS, checking the server's certificate.

        Args:
            req: The request.

        Returns:
            The response.
        """
        return self.do_open(partial(self._connect, http.client.HTTPSConnection), req)

    def _connect(
        self, kind: type[http.client.HTTPConnection], host: str, **options: Any
    ) -> http.client.HTTPConnection:
        """Make a connection that keeps to the deadline.

        Args:
            kind: The connection's class.
            host: Host and port.
            **options: Passed on to the class.

        Returns:
            The connection, not yet open.
        """
        connection = kind(host, **options)
        connection.response_class = partial(  # type: ignore[assignment]
            _Response, deadline=self._deadline
        )
        connect = connection.connect

        def noted() -> None:
            connect()
            self.connected = True
            # Connecting had a limit of its own. Zero would mean not to wait at all.
            left = max(self._deadline - time.monotonic(), 0.001)
            connection.sock.settimeout(left)

        connection.connect = noted  # type: ignore[method-assign]
        return connection


class _NoRedirect(urlrequest.HTTPRedirectHandler):
    """Leaves a redirect as the error it arrived as."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        """Refuse to follow.

        Args:
            *args: Ignored.
            **kwargs: Ignored.
        """


class LocalTransport:
    """Sends to a server that the user runs, and nowhere else."""

    def handles(self, host: HostInfo | None) -> bool:
        """Say whether this transport sends to a host.

        Args:
            host: The host, or ``None`` when it is not known.

        Returns:
            ``True`` for a local server only.
        """
        return host is not None and host.is_local

    def send(self, request: Request) -> Reply:
        """Send one request, once.

        Args:
            request: What to send.

        Returns:
            The model's answer; its text may be empty.

        Raises:
            TransportError: The request failed.
        """
        if request.host is None or not request.host.api:
            raise RequestRejectedError(
                "The server's address is not known; nothing was sent", sent=False
            )
        exchange = _Exchange(time.monotonic() + request.timeout)
        # An empty ProxyHandler replaces the one that reads the environment.
        opener = urlrequest.build_opener(
            urlrequest.ProxyHandler({}), _NoRedirect(), exchange
        )
        # Errors are raised "from None": the library's own can quote the key,
        # the address's password or a line of the answer.
        try:
            post = _post(request, request.host.api)
            # The time for connecting; the exchange sets the rest once it is made.
            limit = min(request.timeout, CONNECT_TIMEOUT)
            with opener.open(post, timeout=limit) as response:
                headers = _lower(response.headers)
                body = _read(response, headers)
        except urlerror.HTTPError as error:
            raise _refusal(error, request) from None
        except (OSError, http.client.HTTPException) as error:
            raise _broken(error, exchange.connected, request.timeout) from None
        except ValueError as error:
            raise RequestRejectedError(
                f"The request could not be made ({type(error).__name__})",
                sent=exchange.connected,  # nothing goes out before the connection
            ) from None
        return _reply(body, headers)

    def count_tokens(self, request: Request) -> int | None:
        """Count the tokens of a request's prompt.

        Args:
            request: The request to measure.

        Returns:
            ``None``: there is no tokenizer here.
        """
        return None


def _post(request: Request, api: str) -> urlrequest.Request:
    """Build the HTTP request.

    Args:
        request: What to send.
        api: The server's base address, ending in ``/v1``.

    Returns:
        The POST to ``<api>/chat/completions``.
    """
    body: dict[str, Any] = {
        "model": request.model if request.row is None else request.row.model_id,
        "messages": [dict(message) for message in request.messages],
        "max_tokens": request.max_tokens,
    }
    if request.temperature is not None:
        body["temperature"] = request.temperature
    body["stream"] = False
    post = urlrequest.Request(
        f"{api.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    if request.api_key:
        post.add_unredirected_header("Authorization", f"Bearer {request.api_key}")
    return post


def _lower(headers: Mapping[str, str] | Message[str, str]) -> dict[str, str]:
    """Copy headers under lower-case names.

    Args:
        headers: Response headers.

    Returns:
        The copy.
    """
    return {name.lower(): value for name, value in headers.items()}


def _read(response: http.client.HTTPResponse, headers: Mapping[str, str]) -> bytes:
    """Read the body of an answer.

    Args:
        response: The open response.
        headers: Its headers.

    Returns:
        The whole body.

    Raises:
        RequestRejectedError: The body is too large.
        http.client.IncompleteRead: The connection ended before the body did.
    """
    body = bytearray()
    while len(body) < _MAX_ANSWER:
        piece = response.read1(min(_CHUNK, _MAX_ANSWER - len(body)))
        if not piece:
            # read1() does not say that an announced length was not reached.
            if response.length:
                raise http.client.IncompleteRead(b"", response.length)
            return bytes(body)
        body += piece
    raise RequestRejectedError("The answer is too large", headers=headers)


def _reply(body: bytes, headers: Mapping[str, str]) -> Reply:
    """Read a completion.

    Args:
        body: The body of a successful answer.
        headers: Its headers.

    Returns:
        The reply.

    Raises:
        RequestRejectedError: There is no reply in the body.
    """
    try:
        answer = json.loads(body)
    except (ValueError, RecursionError):
        raise RequestRejectedError("unreadable answer", headers=headers) from None
    text = reply_text(answer)  # refuses whatever has no first choice
    reason = answer["choices"][0].get("finish_reason")
    usage = answer.get("usage")
    if not isinstance(usage, Mapping):
        usage = {}
    return Reply(
        text=text,
        finish_reason=None if reason is None else str(reason),
        tokens_in=whole_number(usage.get("prompt_tokens")),
        tokens_out=whole_number(usage.get("completion_tokens")),
        headers=headers,
    )


def _refusal(error: urlerror.HTTPError, request: Request) -> TransportError:
    """Say what kind of failure an error status is.

    Args:
        error: The server's answer.
        request: The request that was refused.

    Returns:
        The failure.
    """
    status = error.code
    headers = _lower(error.headers)
    try:
        with error:
            raw = error.read(_MAX_REFUSAL).decode(errors="replace")
    except (OSError, http.client.HTTPException):
        raw = ""  # the status says enough
    message = _message(status, raw, request)

    if status in (401, 402, 403):
        return AccountError(message, headers=headers)
    if status == 404:
        return ModelUnavailableError(message, headers=headers)
    if status == 408:
        return TransientError(message, headers=headers, timed_out=True)
    if status in (400, 413, 422, 429):
        # The words are searched in the raw text: servers shape errors variously.
        words = raw.lower()
        if account_words(words, request.messages):
            return AccountError(message, headers=headers)
        if status == 429:
            delay = retry_delay(headers, now=datetime.now(UTC))
            return RateLimitedError(message, headers=headers, retry_after=delay)
        if status == 413 or any(phrase in words for phrase in _LOCAL_TOO_LONG_WORDS):
            return ContextTooLongError(message, headers=headers)
    if status >= 500:
        return TransientError(message, headers=headers)
    return RequestRejectedError(message, headers=headers)


def _message(status: int, text: str, request: Request) -> str:
    """Word a refusal without the key and without the prompt.

    Args:
        status: The status.
        text: The body.
        request: The request that was refused.

    Returns:
        One line of at most 300 characters.
    """
    key = (request.api_key or "").strip()
    if key:  # before the text is cut, which could split the key
        text = text.replace(key, "[key]")
    text = " ".join(text.split())
    if repeats_prompt(text, request.messages):
        text = "the server's text repeats the prompt"
    return f"HTTP {status}: {text}"[:MAX_MESSAGE]


def _broken(error: Exception, connected: bool, timeout: float) -> TransientError:
    """Say how an exchange without an answer failed.

    Args:
        error: What the library raised.
        connected: Whether the server was reached.
        timeout: Seconds that the exchange had.

    Returns:
        The failure.
    """
    cause = error
    if isinstance(error, urlerror.URLError) and isinstance(error.reason, Exception):
        cause = error.reason
    late = isinstance(cause, TimeoutError)
    # What the system says is safe to repeat; a line of the answer is not.
    message = no_answer(
        [cause], connection=not connected, timed_out=late, timeout=timeout
    )
    return TransientError(message, connection=not connected, timed_out=late)
