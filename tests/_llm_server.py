"""A stand-in LLM provider on 127.0.0.1, shared by the transport tests.

The refusals are worded as the real providers word them, from recorded answers
or from their documentation. The figures in the headers are made up.
"""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Final

import pytest

PROVIDERS: Final = ("openai", "anthropic", "mistral")


@dataclass(frozen=True)
class Answer:
    """What the server sends back.

    Attributes:
        status: HTTP status.
        body: The body: bytes as they are, anything else as JSON.
        headers: Extra headers.
        delay: Seconds to wait before answering.
        silent: Whether to keep the caller waiting instead, until the server stops.
        hang_up: Whether to close the connection instead.
    """

    status: int = 200
    body: Any = None
    headers: Mapping[str, str] = field(default_factory=dict)
    delay: float = 0.0
    silent: bool = False
    hang_up: bool = False


@dataclass(frozen=True)
class Received:
    """One request that reached the server.

    Attributes:
        method: HTTP method.
        path: Path asked for.
        headers: Request headers, under lower-case names.
        body: The decoded JSON body; ``None`` if there was none.
    """

    method: str
    path: str
    headers: Mapping[str, str]
    body: Any


class Server(ThreadingHTTPServer):
    """A server that gives every request the same answer and keeps the requests.

    Attributes:
        answer: What to send back; may be changed between requests.
        at: What to send back instead for some paths.
        received: The requests so far.
        stopping: Set when the server stops, to release silent answers.
    """

    daemon_threads = True

    def __init__(self, answer: Answer) -> None:
        """Bind to a free port.

        Args:
            answer: What to send back.
        """
        super().__init__(("127.0.0.1", 0), _Handler)
        self.answer = answer
        self.at: dict[str, Answer] = {}
        self.received: list[Received] = []
        self.stopping = threading.Event()

    @property
    def url(self) -> str:
        """The server's address, without a path."""
        return f"http://127.0.0.1:{self.server_port}"

    def address(self, provider: str) -> str:
        """Give the address in the form LiteLLM wants for a provider.

        Args:
            provider: ``"openai"``, ``"anthropic"``, ``"mistral"`` or ``"google"``.

        Returns:
            The address, with ``/v1beta`` for Google and ``/v1`` for the others,
            except for Anthropic.
        """
        path = {"anthropic": "", "google": "/v1beta"}.get(provider, "/v1")
        return self.url + path


class _Handler(BaseHTTPRequestHandler):
    """Keeps a request and sends the server's answer."""

    server: Server

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the test output clean.

        Args:
            format: Ignored.
            *args: Ignored.
        """

    def _answer(self) -> None:
        """Record the request, then answer it."""
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        headers = {name.lower(): value for name, value in self.headers.items()}
        self.server.received.append(
            Received(self.command, self.path, headers, json.loads(raw) if raw else None)
        )
        answer = self.server.at.get(self.path, self.server.answer)
        self.close_connection = True
        if answer.silent or answer.delay:
            self.server.stopping.wait(None if answer.silent else answer.delay)
        if answer.silent or answer.hang_up:
            return
        body = answer.body
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(answer.status)
        for name, value in {
            "content-type": "application/json",
            "content-length": str(len(data)),
            **answer.headers,
        }.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_GET = do_CONNECT = _answer


@contextmanager
def serve(answer: Answer) -> Iterator[Server]:
    """Run a server for the length of a ``with`` block.

    Args:
        answer: What it sends back.

    Yields:
        The running server.
    """
    server = Server(answer)
    # The default poll interval would add up to half a second to every test.
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.stopping.set()
        server.shutdown()
        server.server_close()
        thread.join()


@contextmanager
def unreachable() -> Iterator[str]:
    """Hold an address that neither accepts nor refuses a connection.

    It is a listening socket whose queue is full: the system then ignores whoever
    connects. The test is skipped where the system does otherwise.

    Yields:
        The address, without a path.
    """
    waiting: list[socket.socket] = []
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        try:
            for _ in range(64):
                caller = socket.socket()
                waiting.append(caller)
                caller.settimeout(0.1)
                try:
                    caller.connect(listener.getsockname())
                except TimeoutError:
                    break
            else:
                pytest.skip("this system accepts connections beyond the queue")
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            for caller in waiting:
                caller.close()


def reply(provider: str, text: str = "pong", *, finish: str = "stop") -> Answer:
    """Build a successful answer: 3 tokens in, 2 out.

    Args:
        provider: Whose format to use.
        text: The reply text.
        finish: ``"stop"`` or ``"length"``.

    Returns:
        The answer, with one rate-limit header under the provider's own name, but
        for Google, which sends none.
    """
    if provider == "anthropic":
        return Answer(
            body={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude",
                "content": [{"type": "text", "text": text}],
                "stop_reason": {"stop": "end_turn", "length": "max_tokens"}[finish],
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
            headers={"Anthropic-RateLimit-Requests-Remaining": "41"},
        )
    if provider == "google":
        return Answer(
            body={
                "candidates": [
                    {
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": text}]},
                        "finishReason": {"stop": "STOP", "length": "MAX_TOKENS"}[
                            finish
                        ],
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 3,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 5,
                },
                "modelVersion": "gemini",
            }
        )
    name = "requests" if provider == "openai" else "req-minute"
    return Answer(
        body={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
        headers={f"X-RateLimit-Remaining-{name}": "41"},
    )


def responses_reply(text: str = "pong") -> Answer:
    """Build a successful answer of OpenAI's Responses API: 3 tokens in, 2 out.

    Args:
        text: The reply text.

    Returns:
        The answer. OpenAI gives it at ``/v1/responses``.
    """
    part = {"type": "output_text", "text": text, "annotations": []}
    return Answer(
        body={
            "id": "resp_1",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "metadata": {},
            "model": "m",
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [part],
                }
            ],
            "parallel_tool_calls": True,
            "temperature": 1.0,
            "tool_choice": "auto",
            "tools": [],
            "top_p": 1.0,
            "usage": {
                "input_tokens": 3,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 2,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 5,
            },
        }
    )


def _openai(message: str, kind: str, code: str | None = None) -> dict[str, Any]:
    """Word a refusal as OpenAI does.

    Args:
        message: What went wrong.
        kind: OpenAI's ``type``.
        code: OpenAI's ``code``.

    Returns:
        The body.
    """
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


def _anthropic(kind: str, message: str) -> dict[str, Any]:
    """Word a refusal as Anthropic does.

    Args:
        kind: Anthropic's ``type``.
        message: What went wrong.

    Returns:
        The body.
    """
    return {"type": "error", "error": {"type": kind, "message": message}}


def _mistral(message: str, kind: str, code: str) -> dict[str, Any]:
    """Word a refusal as Mistral does.

    Args:
        message: What went wrong.
        kind: Mistral's ``type``.
        code: Mistral's ``code``.

    Returns:
        The body.
    """
    return {
        "object": "error",
        "message": message,
        "type": kind,
        "param": None,
        "code": code,
    }


def _google(status: int, message: str, name: str) -> Answer:
    """Refuse as Google does.

    Args:
        status: HTTP status, which the body repeats.
        message: What went wrong.
        name: Google's name for the status.

    Returns:
        The answer.
    """
    body = {"error": {"code": status, "message": message, "status": name}}
    return Answer(status, body)


def _xai(status: int, message: str, code: str) -> Answer:
    """Refuse as xAI does: ``error`` holds the message itself.

    Args:
        status: HTTP status.
        message: What went wrong.
        code: xAI's ``code``.

    Returns:
        The answer.
    """
    return Answer(status, {"code": code, "error": message})


_WAIT: Final = {"retry-after": "7"}
_REQUEST: Final = "invalid_request_error"

# (case, provider) -> what the provider answers.
REFUSALS: Final[dict[tuple[str, str], Answer]] = {
    ("bad key", "openai"): Answer(
        401, _openai("Incorrect API key provided: x.", _REQUEST, "invalid_api_key")
    ),
    ("bad key", "anthropic"): Answer(
        401, _anthropic("authentication_error", "invalid x-api-key")
    ),
    ("bad key", "mistral"): Answer(401, {"detail": "Invalid API Key"}),
    ("no credit", "openai"): Answer(
        429,
        _openai(
            "You exceeded your current quota, please check your plan.",
            "insufficient_quota",
            "insufficient_quota",
        ),
        _WAIT,
    ),
    ("no credit", "anthropic"): Answer(
        400,
        _anthropic(_REQUEST, "Your credit balance is too low to access the API."),
    ),
    ("no access", "openai"): Answer(
        403, _openai("Project does not have access to the model.", _REQUEST)
    ),
    ("no access", "anthropic"): Answer(
        403, _anthropic("permission_error", "Your key may not use the model.")
    ),
    ("no access", "mistral"): Answer(403, {"detail": "Forbidden"}),
    ("unknown model", "openai"): Answer(
        404,
        _openai("The model `x` does not exist.", _REQUEST, "model_not_found"),
    ),
    ("unknown model", "anthropic"): Answer(
        404, _anthropic("not_found_error", "model: x")
    ),
    ("unknown model", "mistral"): Answer(
        400, _mistral("Invalid model: x", "invalid_model", "1500")
    ),
    ("too long", "openai"): Answer(
        400,
        _openai(
            "Input tokens exceed the configured limit of 922000 tokens.",
            _REQUEST,
            "context_length_exceeded",
        ),
    ),
    ("too long", "anthropic"): Answer(
        400,
        _anthropic(_REQUEST, "prompt is too long: 2200057 tokens > 1000000 maximum"),
    ),
    ("too long", "mistral"): Answer(
        400,
        _mistral(
            "Prompt 36047 > 32768 maximum context length",
            "invalid_request_prompt_too_long",
            "3059",
        ),
    ),
    ("bad value", "openai"): Answer(
        400, _openai("max_tokens is too large: 9.", _REQUEST, "invalid_value")
    ),
    ("bad value", "anthropic"): Answer(
        400, _anthropic(_REQUEST, "max_tokens: 9 > 5, which is the maximum")
    ),
    ("bad value", "mistral"): Answer(
        400, _mistral("max_tokens must be positive", "invalid_request", "3051")
    ),
    ("rate limit", "openai"): Answer(
        429, _openai("Rate limit reached.", "tokens", "rate_limit_exceeded"), _WAIT
    ),
    ("rate limit", "anthropic"): Answer(
        429,
        _anthropic("rate_limit_error", "This request would exceed your rate limit."),
        _WAIT,
    ),
    ("rate limit", "mistral"): Answer(
        429, {"message": "Requests rate limit exceeded"}, _WAIT
    ),
    ("error 500", "openai"): Answer(500, _openai("The server failed.", "server_error")),
    ("error 500", "anthropic"): Answer(
        500, _anthropic("api_error", "Internal server error")
    ),
    ("error 500", "mistral"): Answer(500, {"message": "Internal server error"}),
    ("error 503", "openai"): Answer(
        503, _openai("The engine is overloaded.", "server_error"), _WAIT
    ),
    ("error 503", "mistral"): Answer(503, {"message": "Service unavailable"}, _WAIT),
    ("error 529", "anthropic"): Answer(
        529, _anthropic("overloaded_error", "Overloaded"), _WAIT
    ),
    ("spending limit", "openai"): Answer(
        400,
        _openai(
            "Billing hard limit has been reached",
            _REQUEST,
            "billing_hard_limit_reached",
        ),
    ),
    ("spending limit", "anthropic"): Answer(
        400,
        _anthropic(
            _REQUEST,
            "You have reached your specified API usage limits. You will regain "
            "access on 2027-01-01 at 00:00 UTC.",
        ),
    ),
    ("spending limit", "xai"): _xai(
        429,
        "Your team has either used all available credits or reached its monthly "
        "spending limit.",
        "Some resource has been exhausted",
    ),
    ("inactive account", "openai"): Answer(
        429,
        _openai(
            "Your account is not active, please check your billing details.",
            "billing_not_active",
            "billing_not_active",
        ),
        _WAIT,
    ),
    ("bad key", "google"): _google(
        400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT"
    ),
    ("bad key", "xai"): _xai(
        400,
        "Incorrect API key provided: x.",
        "Client specified an invalid argument",
    ),
    ("too long", "google"): _google(
        400,
        "The input token count (1200000) exceeds the maximum number of tokens "
        "allowed (1048576).",
        "INVALID_ARGUMENT",
    ),
    ("too long", "xai"): _xai(
        400,
        "This model's maximum prompt length is 131072 but the request contains "
        "537812 tokens.",
        "Client specified an invalid argument",
    ),
    ("bad value", "xai"): _xai(
        400, "Invalid temperature: 9.", "Client specified an invalid argument"
    ),
}

# Google's limit per minute, in the words OpenAI uses for a used-up account.
GOOGLE_MINUTE_LIMIT: Final = _google(
    429,
    "You exceeded your current quota, please check your plan and billing details. "
    "For more information on this error, head to: "
    "https://ai.google.dev/gemini-api/docs/rate-limits.\n* Quota exceeded for "
    "metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
    "limit: 15\nPlease retry in 31.5s.",
    "RESOURCE_EXHAUSTED",
)

# A prompt about money, a refusal that quotes it, and what a provider says in its
# own words when an account has run out: the tests of both transports tell a
# quoted prompt from the provider's words with them.
CREDIT_PROMPT: Final = (
    "Explain what a negative credit balance on a card statement means."
)
QUOTED: Final = f"Invalid input: '{CREDIT_PROMPT}'"
OWN_WORDS: Final = "Your credit balance is too low to access the API."
