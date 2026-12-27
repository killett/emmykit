"""Tests of the transport that calls a local server itself."""

from __future__ import annotations

import dataclasses
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from emmykit.llm import local_transport
from emmykit.llm.catalogue import CatalogueEntry, HostInfo
from emmykit.llm.local_transport import LocalTransport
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
from tests._llm_server import Answer, Server, serve, unreachable

PROMPT = "Summarise the salinity record of the northern mooring."
KEY = "sk-local-secret-123456"

COMPLETION: dict[str, Any] = {
    "choices": [
        {"message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
}

OK_HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"


def _request(
    url: str,
    *,
    model_id: str = "served-model",
    timeout: float = 5.0,
    api_key: str | None = None,
    temperature: float | None = None,
    prompt: str = PROMPT,
) -> Request:
    """Build a request for a local server.

    Args:
        url: The server's address, without ``/v1``.
        model_id: The served id.
        timeout: Seconds to wait.
        api_key: The server's key.
        temperature: Sampling temperature.
        prompt: The user's message.

    Returns:
        The request.
    """
    host = HostInfo(id="local:box", name="box", api=f"{url}/v1", is_local=True)
    row = CatalogueEntry(
        host="local:box",
        model_id=model_id,
        display_name=model_id,
        family=None,
        canonical=None,
        lab=None,
        lab_source=None,
        is_local=True,
    )
    return Request(
        model=f"local:box/{model_id}",
        messages=({"role": "user", "content": prompt},),
        max_tokens=64,
        temperature=temperature,
        timeout=timeout,
        row=row,
        host=host,
        api_key=api_key,
    )


def _failure(request: Request) -> TransportError:
    """Send a request that must fail.

    Args:
        request: The request.

    Returns:
        The error raised.
    """
    with pytest.raises(TransportError) as caught:
        LocalTransport().send(request)
    return caught.value


@contextmanager
def _raw_server(
    start: bytes, *, drip: bytes = b"", close: bool = False, pause: float = 0.0
) -> Iterator[str]:
    """Run a server that writes bytes as they are, to one caller.

    Args:
        start: Sent at once, after the request has arrived.
        drip: Then sent over and over, one piece every 50 ms, for at most 3 s.
        close: Whether to close the connection after ``start``; otherwise it
            stays open, and silent unless ``drip`` is set.
        pause: Seconds to wait before reading the request.

    Yields:
        The server's address.
    """
    listener = socket.create_server(("127.0.0.1", 0))
    stopping = threading.Event()

    def run() -> None:
        connection, _ = listener.accept()
        with connection:
            stopping.wait(pause)
            received = b""
            # The whole request, so that closing does not reset the connection.
            while not received.endswith(b'"stream": false}'):
                piece = connection.recv(65536)
                if not piece:
                    return
                received = (received + piece)[-64:]
            connection.sendall(start)
            if close:
                return
            end = time.monotonic() + 3.0
            try:
                while drip and time.monotonic() < end and not stopping.wait(0.05):
                    connection.sendall(drip)
            except OSError:
                return
            if not drip:
                stopping.wait(3.0)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        stopping.set()
        thread.join(5.0)
        listener.close()


@pytest.mark.parametrize(
    "model_id", ["served-model", "responses/x", "openai/x", "a/b/c"]
)
def test_the_request_and_the_reply(model_id: str) -> None:
    """Fails if the path or the body is wrong, or the served id is rewritten."""
    with serve(Answer(body=COMPLETION, headers={"X-Served-By": "box"})) as server:
        reply = LocalTransport().send(_request(server.url, model_id=model_id))

    (received,) = server.received
    assert (received.method, received.path) == ("POST", "/v1/chat/completions")
    assert received.body == {
        "model": model_id,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 64,
        "stream": False,
    }
    assert received.headers["content-type"] == "application/json"
    assert "authorization" not in received.headers
    assert (reply.text, reply.finish_reason) == ("pong", "stop")
    assert (reply.tokens_in, reply.tokens_out) == (3, 2)
    assert reply.headers["x-served-by"] == "box"


def test_the_key_and_the_temperature_are_sent_when_set() -> None:
    """Fails if either is left out; a temperature of zero counts as set."""
    with serve(Answer(body=COMPLETION)) as server:
        LocalTransport().send(_request(server.url, api_key=KEY, temperature=0.0))

    (received,) = server.received
    assert received.headers["authorization"] == f"Bearer {KEY}"
    assert received.body["temperature"] == 0.0


def test_an_answer_without_usage() -> None:
    """Fails if unstated counts become zero or an error."""
    with serve(Answer(body={"choices": COMPLETION["choices"]})) as server:
        reply = LocalTransport().send(_request(server.url))

    assert reply.text == "pong"
    assert (reply.tokens_in, reply.tokens_out) == (None, None)


def test_a_message_that_holds_only_reasoning() -> None:
    """Fails if a reply cut off while reasoning is taken for an unreadable one."""
    message = {"role": "assistant", "reasoning_content": "hmm"}
    body = {"choices": [{"message": message, "finish_reason": "length"}]}
    with serve(Answer(body=body)) as server:
        reply = LocalTransport().send(_request(server.url))

    assert (reply.text, reply.finish_reason) == ("", "length")


@pytest.mark.parametrize(
    "body",
    [
        b"<html><body>It works!</body></html>",
        [1, 2],
        {},
        {"choices": []},
        b"\xff\xfe\x00",
        b"[" * 100_000,
    ],
    ids=["html", "list", "empty", "no choice", "not text", "too deep"],
)
def test_an_unreadable_answer(body: Any) -> None:
    """Fails if such an answer is passed off as a reply or escapes as is."""
    with serve(Answer(body=body)) as server:
        error = _failure(_request(server.url))

    assert type(error) is RequestRejectedError
    assert "It works" not in str(error)


def _llama_cpp(message: str, kind: str) -> dict[str, Any]:
    """Shape an error as llama.cpp does.

    Args:
        message: The message.
        kind: The type.

    Returns:
        The body.
    """
    return {"error": {"code": 400, "message": message, "type": kind}}


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (
            400,
            _llama_cpp("request is too large", "exceed_context_size_error"),
            ContextTooLongError,
        ),
        (
            400,
            {"message": "This model's maximum context length is 8 tokens."},
            ContextTooLongError,
        ),
        (422, {"detail": "maximum context length exceeded"}, ContextTooLongError),
        (413, b"<html>Payload Too Large</html>", ContextTooLongError),
        (400, {"message": "bad grammar", "type": "BadRequest"}, RequestRejectedError),
        (422, {"detail": "max_tokens must be positive"}, RequestRejectedError),
        (400, {"message": "insufficient_quota"}, AccountError),
        (429, {"message": "You exceeded your current quota"}, AccountError),
        (401, {"error": "Unauthorized"}, AccountError),
        (402, {"error": "Payment Required"}, AccountError),
        (403, b"Forbidden", AccountError),
        (404, {"message": "The model does not exist."}, ModelUnavailableError),
        (405, b"", RequestRejectedError),
        (500, b"Internal Server Error", TransientError),
        (503, _llama_cpp("Loading model", "unavailable_error"), TransientError),
    ],
)
def test_what_a_refusal_means(
    status: int, body: Any, expected: type[TransportError]
) -> None:
    """Fails if a status, or what the body says in any shape, is misread."""
    with serve(Answer(status=status, body=body)) as server:
        error = _failure(_request(server.url))

    assert type(error) is expected
    assert str(error).startswith(f"HTTP {status}")


@pytest.mark.parametrize(("status", "timed_out"), [(500, False), (408, True)])
def test_the_flags_of_a_temporary_refusal(status: int, timed_out: bool) -> None:
    """Fails if a server that answered counts as unreached, or 408 as untimed."""
    with serve(Answer(status=status, body=b"")) as server:
        error = _failure(_request(server.url))

    assert isinstance(error, TransientError)
    assert (error.connection, error.timed_out) == (False, timed_out)


@pytest.mark.parametrize(
    ("headers", "delay"), [({"Retry-After": "2"}, 2.0), ({}, None)]
)
def test_a_rate_limit(headers: dict[str, str], delay: float | None) -> None:
    """Fails if the stated delay, or the headers of the refusal, are lost."""
    with serve(Answer(status=429, body=b"slow down", headers=headers)) as server:
        error = _failure(_request(server.url))

    assert isinstance(error, RateLimitedError)
    assert error.retry_after == delay
    assert error.headers.get("retry-after") == headers.get("Retry-After")
    assert str(error) == "HTTP 429: slow down"


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_no_redirect_is_followed(status: int) -> None:
    """Fails if the key or the prompt follows a redirect to another server."""
    with serve(Answer(body=COMPLETION)) as other:
        location = {"Location": f"{other.url}/v1/chat/completions"}
        with serve(Answer(status=status, headers=location)) as server:
            error = _failure(_request(server.url, api_key=KEY))

    assert type(error) is RequestRejectedError
    assert len(server.received) == 1
    assert other.received == []


def test_proxy_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the request goes through a proxy set in the environment."""
    with serve(Answer(body=COMPLETION)) as proxy, serve(Answer(body=COMPLETION)) as box:
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            monkeypatch.setenv(name, proxy.url)
            monkeypatch.setenv(name.lower(), proxy.url)
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)
        LocalTransport().send(_request(box.url, api_key=KEY))

    assert proxy.received == []
    assert len(box.received) == 1


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_no_server_to_talk_to(scheme: str) -> None:
    """Fails if an unreached host is not flagged, so it is never cooled.

    For ``https``, nothing listens either, which also shows that such an address
    is connected to.
    """
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]

    error = _failure(_request(f"{scheme}://127.0.0.1:{port}"))

    assert isinstance(error, TransientError)
    assert (error.connection, error.timed_out) == (True, False)
    assert str(error).startswith("could not connect: ")
    assert "refused" in str(error)
    assert str(error).endswith(" (ConnectionRefusedError)")


@pytest.mark.parametrize(("timeout", "limit"), [(5.0, 0.2), (0.2, 5.0)])
def test_no_connection_in_time(
    timeout: float, limit: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a server that ignores us is waited for too long, or asked again."""
    monkeypatch.setattr(local_transport, "CONNECT_TIMEOUT", limit)
    with unreachable() as url:
        started = time.monotonic()
        error = _failure(_request(url, timeout=timeout))
        elapsed = time.monotonic() - started

    assert isinstance(error, TransientError)
    assert (error.connection, error.timed_out) == (True, True)
    assert str(error) == "could not connect in time (TimeoutError)"
    assert elapsed < 1.5


def test_a_slow_answer_is_waited_for(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if the limit for connecting also ends the wait for the answer."""
    monkeypatch.setattr(local_transport, "CONNECT_TIMEOUT", 0.2)
    answer = Answer(200, {"choices": [{"text": "at last"}]}, delay=0.6)
    with serve(answer) as server:
        assert LocalTransport().send(_request(server.url)).text == "at last"


def test_a_long_prompt_may_take_longer_than_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if the limit for connecting also ends the sending of the prompt."""
    monkeypatch.setattr(local_transport, "CONNECT_TIMEOUT", 0.2)
    body = b'{"choices": [{"text": "all read"}]}'
    head = OK_HEAD + f"Content-Length: {len(body)}\r\n\r\n".encode()
    # More than the system keeps in its buffers for a server that does not read.
    prompt = ({"role": "user", "content": "word " * 6_000_000},)
    with _raw_server(head + body, close=True, pause=0.6) as url:
        request = dataclasses.replace(_request(url), messages=prompt)
        assert LocalTransport().send(request).text == "all read"


def _assert_timed_out(url: str) -> None:
    """Send with a short timeout and expect it to end the exchange in time.

    Args:
        url: The server's address.
    """
    started = time.monotonic()
    error = _failure(_request(url, timeout=0.2))
    elapsed = time.monotonic() - started

    assert isinstance(error, TransientError)
    assert (error.connection, error.timed_out) == (False, True)
    assert str(error) == "timed out after 0.2 s (TimeoutError)"
    assert elapsed < 1.5


def test_silence_before_the_answer() -> None:
    """Fails if a silent server is not reported as a timeout."""
    with serve(Answer(silent=True)) as server:
        _assert_timed_out(server.url)


@pytest.mark.parametrize(
    ("start", "drip"),
    [
        (OK_HEAD + b"Content-Length: 1000\r\n\r\n", b""),
        (OK_HEAD + b"Content-Length: 1000\r\n\r\n", b" "),
        (OK_HEAD + b"Transfer-Encoding: chunked\r\n\r\n", b"1\r\n \r\n"),
        (b"HTTP/1.1 200 OK\r\nX-Slow: ", b"a"),
    ],
    ids=["silent body", "slow body", "slow chunks", "slow headers"],
)
def test_the_timeout_covers_the_whole_answer(start: bytes, drip: bytes) -> None:
    """Fails if each read gets the whole timeout: the drip lasts 3 seconds."""
    with _raw_server(start, drip=drip) as url:
        _assert_timed_out(url)


@pytest.mark.parametrize(
    "start",
    [
        b"",
        OK_HEAD + b'Content-Length: 1000\r\n\r\n{"choices": [',
        OK_HEAD + b'Transfer-Encoding: chunked\r\n\r\nff\r\n{"choices": [',
        # Complete JSON, but less than was announced.
        OK_HEAD + b'Content-Length: 1000\r\n\r\n{"choices": [{"text": "half"}]}',
    ],
    ids=["no answer", "short body", "short chunk", "short but readable"],
)
def test_a_connection_that_breaks(start: bytes) -> None:
    """Fails if a cut answer is read as whole, or blamed on the connection."""
    with _raw_server(start, close=True) as url:
        error = _failure(_request(url))

    assert isinstance(error, TransientError)
    assert (error.connection, error.timed_out) == (False, False)
    assert str(error).startswith("No usable answer")


def test_an_answer_without_a_length_ends_with_the_connection() -> None:
    """Fails if a whole answer without Content-Length counts as cut."""
    with _raw_server(
        OK_HEAD + b'\r\n{"choices": [{"text": "all"}]}', close=True
    ) as url:
        reply = LocalTransport().send(_request(url))

    assert reply == Reply(text="all", headers={"content-type": "application/json"})


def test_an_answer_is_not_read_without_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if reading goes past the limit: the server then keeps silent."""
    assert local_transport._MAX_ANSWER == 64 * 1024 * 1024
    monkeypatch.setattr(local_transport, "_MAX_ANSWER", 100_000)
    head = OK_HEAD + b"Content-Length: 200000\r\n\r\n"
    with _raw_server(head + b" " * 100_000) as url:
        error = _failure(_request(url, timeout=1.0))

    assert type(error) is RequestRejectedError
    assert "too large" in str(error)


@pytest.mark.parametrize("status", [400, 500])
def test_a_message_keeps_out_the_key_and_the_prompt(status: int) -> None:
    """Fails if an echoing server puts either into the error or its traceback."""
    echoed = f"header was Bearer {KEY}\n" + "x" * 400
    with serve(Answer(status=status, body={"detail": echoed})) as server:
        keyed = _failure(_request(server.url, api_key=KEY))
        server.answer = Answer(status=status, body={"detail": f"got: {PROMPT}"})
        prompted = _failure(_request(server.url))

    assert str(keyed).startswith(f'HTTP {status}: {{"detail": "header was Bearer [key]')
    assert len(str(keyed)) == 300
    assert KEY not in "".join(traceback.format_exception(keyed))
    assert PROMPT[:20] not in "".join(traceback.format_exception(prompted))


@pytest.mark.parametrize(
    ("url", "api_key"),
    [
        ("http://127.0.0.1:1", f"{KEY}\nsecond line"),
        (f"http://user:{KEY}@127.0.0.1:1", None),
        ("not an address", KEY),
    ],
    ids=["key of two lines", "password in the address", "no scheme"],
)
def test_a_request_that_cannot_be_made(url: str, api_key: str | None) -> None:
    """Fails if the library's error, which can quote the key, gets out."""
    error = _failure(_request(url, api_key=api_key))

    assert KEY not in "".join(traceback.format_exception(error))
    # Nothing was connected to, so nothing may stay counted.
    assert error.sent is False or getattr(error, "connection", False)


def test_a_key_that_cannot_go_in_a_header_means_that_nothing_was_sent() -> None:
    """Fails if a request that was not made looks like one that was refused."""
    with serve(Answer(200, {})) as server:
        error = _failure(_request(server.url, api_key=f"{KEY}\nsecond line"))

    assert (type(error), error.sent) == (RequestRejectedError, False)
    assert server.received == []


def test_a_servers_refusal_is_marked_as_sent() -> None:
    """Fails if a request that reached the server would be taken off the log."""
    with serve(Answer(400, {})) as server:
        assert _failure(_request(server.url)).sent is True


def test_an_answer_that_is_not_http() -> None:
    """Fails if the server's line, which can echo the prompt, is quoted."""
    with _raw_server(f"{PROMPT}\r\n".encode(), close=True) as url:
        error = _failure(_request(url))

    assert isinstance(error, TransientError)
    assert PROMPT not in "".join(traceback.format_exception(error))


@pytest.mark.parametrize("api", [None, ""])
def test_a_host_without_an_address(api: str | None) -> None:
    """Fails if a missing address raises anything but a transport error."""
    host = HostInfo(id="local:box", name="box", api=api, is_local=True)
    request = Request("m", (), 1, None, 1.0, host=host)

    error = _failure(request)

    assert (type(error), error.sent) == (RequestRejectedError, False)


def test_a_model_without_a_row_is_sent_by_its_name() -> None:
    """Fails if a request for a model outside the catalogue cannot be sent."""
    with serve(Answer(body=COMPLETION)) as server:
        host = HostInfo(id="local:box", name="box", api=f"{server.url}/v1")
        LocalTransport().send(Request("as-given", (), 1, None, 5.0, host=host))

    assert server.received[0].body["model"] == "as-given"


def test_which_hosts_it_handles() -> None:
    """Fails if remote or unknown hosts are claimed, or a count is made up."""
    transport = LocalTransport()
    local = HostInfo(id="local:box", name="box", is_local=True)

    assert transport.handles(local)
    assert not transport.handles(HostInfo(id="openai", name="OpenAI"))
    assert not transport.handles(None)
    assert transport.count_tokens(_request("http://127.0.0.1:1")) is None


def test_it_works_without_litellm(server_without_litellm: Server) -> None:
    """Fails if the module or a request needs LiteLLM."""
    code = (
        "import sys; sys.modules['litellm'] = None\n"
        "from emmykit.llm.catalogue import HostInfo\n"
        "from emmykit.llm.local_transport import LocalTransport\n"
        "from emmykit.llm.transport import Request\n"
        "host = HostInfo('local:box', 'box', api=sys.argv[1], is_local=True)\n"
        "request = Request('m', (), 1, None, 5.0, host=host)\n"
        "print(LocalTransport().send(request).text)\n"
    )
    source = Path(__file__).resolve().parents[1] / "src"
    done = subprocess.run(
        [sys.executable, "-c", code, f"{server_without_litellm.url}/v1"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(source)},
        timeout=60,
        check=False,
    )

    assert done.stdout == "pong\n", done.stderr


@pytest.fixture
def server_without_litellm() -> Iterator[Server]:
    """Give a server that answers with a completion.

    Yields:
        The running server.
    """
    with serve(Answer(body=COMPLETION)) as server:
        yield server


CREDIT_PROMPT = "Explain what a negative credit balance on a card statement means."
QUOTED = f"Invalid input: '{CREDIT_PROMPT}'"
OWN_WORDS = "Your credit balance is too low to access the API."


@pytest.mark.parametrize(
    ("prompt", "message", "expected"),
    [
        # The phrase is looked for in the whole body, quoted prompt and all.
        (CREDIT_PROMPT, QUOTED, RequestRejectedError),
        # A phrase is dropped because the prompt holds it, quoted or not.
        (CREDIT_PROMPT, OWN_WORDS, AccountError),
        # A phrase is dropped everywhere once it is quoted anywhere.
        (CREDIT_PROMPT, f"{QUOTED} {OWN_WORDS}", AccountError),
        # Only the start of the body is checked for a quote.
        (CREDIT_PROMPT, "x " * 300 + QUOTED, RequestRejectedError),
    ],
)
def test_a_quoted_prompt_is_not_about_the_account(
    prompt: str, message: str, expected: type[TransportError]
) -> None:
    """Fails if the prompt's own words, quoted back, rest the host."""
    with serve(Answer(status=400, body={"message": message})) as server:
        error = _failure(_request(server.url, prompt=prompt))

    assert type(error) is expected


@pytest.mark.parametrize(
    "prompt",
    [
        "Define:\ncredit balance\nThanks a lot.",
        "Please explain these terms:\n- credit balance\n- debit",
    ],
)
def test_a_quoted_prompt_of_several_lines_is_not_about_the_account(
    prompt: str,
) -> None:
    """Fails if a quote that the body writes with \\n is not seen as one."""
    body = {"message": f"Invalid input: {prompt}"}
    with serve(Answer(status=400, body=body)) as server:
        error = _failure(_request(server.url, prompt=prompt))

    assert type(error) is RequestRejectedError


@pytest.mark.parametrize("escape", [json.dumps, repr])
@pytest.mark.parametrize(
    "prompt",
    [
        "Define:\ncredit balance\nThanks a lot.",
        "Define:\tcredit balance\tThanks a lot.",
        "Define:\r\ncredit balance\r\nThanks a lot.",
    ],
)
def test_a_server_that_quotes_an_escaped_prompt(
    prompt: str, escape: Callable[[str], str]
) -> None:
    """Fails if a quote escaped again by the response body is not seen as one."""
    body = {"message": f"Invalid input: {escape(prompt)}"}
    with serve(Answer(status=400, body=body)) as server:
        error = _failure(_request(server.url, prompt=prompt))

    assert type(error) is RequestRejectedError
