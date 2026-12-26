"""Tests for what every LLM transport shares."""

from __future__ import annotations

import logging
import types
from datetime import UTC, datetime

import pytest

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
    reply_text,
    retry_delay,
)

NOW = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("headers", "delay"),
    [
        ({"retry-after": "7"}, 7.0),
        ({"retry-after": "1.5"}, 1.5),
        ({"retry-after": "0"}, 0.0),
        ({"retry-after-ms": "250", "retry-after": "1"}, 0.25),
        ({"retry-after-ms": "soon", "retry-after": "1"}, 1.0),
        ({"retry-after-ms": "-250", "retry-after": "1"}, 1.0),
        ({"retry-after": "Sat, 26 Dec 2026 12:00:30 GMT"}, 30.0),
        ({"retry-after": "Sat, 26 Dec 2026 11:59:00 GMT"}, 0.0),
        ({"retry-after": "Sat, 26 Dec 2026 13:00:30 +0100"}, 30.0),
        ({"retry-after": "Sat, 26 Dec 2026 12:00:30 -0000"}, 30.0),
        ({}, None),
        ({"retry-after": ""}, None),
        ({"retry-after": "soon"}, None),
        ({"retry-after": "-5"}, None),
        ({"retry-after": "nan"}, None),
        ({"retry-after": "inf"}, None),
        ({"retry-after": "9" * 400}, None),
        ({"retry-after": "Sat, 26 Dec 99999999999999999999 12:00:00 GMT"}, None),
        ({"retry-after": "Sat, 26 Dec 2026 12:00:00 +99999999999999999999"}, None),
    ],
)
def test_retry_delay(headers: dict[str, str], delay: float | None) -> None:
    """Fails if a stated delay is misread, or an unusable header raises or counts."""
    assert retry_delay(headers, now=NOW) == delay


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (RateLimitedError, "rate limited"),
        (AccountError, "account refused"),
        (ModelUnavailableError, "model unavailable"),
        (ContextTooLongError, "prompt too long"),
        (TransientError, "temporary failure"),
        (RequestRejectedError, "request rejected"),
    ],
)
def test_every_error_has_its_kind(error: type[TransportError], kind: str) -> None:
    """Fails if a kind differs from the table or an error escapes the base class."""
    raised = error("the provider said no")
    assert isinstance(raised, TransportError)
    assert isinstance(raised, RuntimeError)
    assert (raised.kind, str(raised), raised.headers) == (
        kind,
        "the provider said no",
        {},
    )


def test_an_error_keeps_the_headers_under_lower_case_names() -> None:
    """Fails if a header is looked up under the provider's spelling and missed."""
    given = {"Retry-After": "7", "X-Request-ID": "AbC"}
    error = AccountError("no", headers=given)
    given.clear()
    assert error.headers == {"retry-after": "7", "x-request-id": "AbC"}


def test_what_a_rate_limit_and_a_temporary_failure_add() -> None:
    """Fails if a constructor drops an argument or has the wrong default."""
    limited = RateLimitedError("slow down", headers={"A": "1"}, retry_after=2.5)
    assert (limited.retry_after, limited.headers) == (2.5, {"a": "1"})
    assert RateLimitedError("slow down").retry_after is None
    lost = TransientError("gone", headers={"B": "2"}, connection=True)
    assert (lost.connection, lost.timed_out, lost.headers) == (True, False, {"b": "2"})
    late = TransientError("late", timed_out=True)
    assert (late.connection, late.timed_out) == (False, True)


def test_a_request_does_not_show_its_prompt_or_key() -> None:
    """Fails if printing or logging a request reveals the prompt or the key."""
    request = Request(
        model="openai/m",
        messages=({"role": "user", "content": "private prompt"},),
        max_tokens=5,
        temperature=None,
        timeout=1.0,
        api_key="private-key",
    )
    assert "openai/m" in repr(request)
    assert "private" not in repr(request)


def test_a_reply_does_not_show_its_text_and_has_its_own_headers() -> None:
    """Fails if printing a reply reveals it, or replies share one headers mapping."""
    first, second = Reply("private reply"), Reply("other")
    assert "private" not in repr(first)
    assert first.headers == {}
    assert first.headers is not second.headers


def _chat(content: object) -> dict[str, object]:
    """A dict-shaped chat completion whose first choice holds `content`."""
    return {"choices": [{"message": {"content": content}}]}


def _object(**choice: object) -> types.SimpleNamespace:
    """An object-shaped completion with one choice."""
    return types.SimpleNamespace(choices=[types.SimpleNamespace(**choice)])


@pytest.mark.parametrize(
    ("resp", "text"),
    [
        (_chat("hello"), "hello"),
        (
            _chat(
                [
                    {"type": "text", "text": "hel"},
                    {"type": "output_text", "content": "lo"},
                ]
            ),
            "hello",
        ),
        (_chat(None), ""),
        (_object(message=types.SimpleNamespace(content=None)), ""),
        ({"choices": [{"text": "completion"}]}, "completion"),
        (_chat(12), "12"),
        (_object(message=types.SimpleNamespace(content="attribute")), "attribute"),
        (_object(message={"content": "mixed"}), "mixed"),
        (_object(text="plain"), "plain"),
        ({"choices": [{"delta": {"content": "piece"}}]}, "piece"),
        ({"choices": [{"delta": {"text": "bit"}}]}, "bit"),
        ({"other": 1}, "{'other': 1}"),
        ({"choices": [{"delta": {}}]}, "{'choices': [{'delta': {}}]}"),
    ],
    ids=[
        "string",
        "segments",
        "none-dict",
        "none-object",
        "completion-style",
        "not-a-string",
        "attribute",
        "object-dict-message",
        "object-completion",
        "delta-content",
        "delta-text",
        "unknown-shape",
        "delta-without-text",
    ],
)
def test_reply_text_is_always_a_string(resp: object, text: str) -> None:
    """Segment lists are joined and a missing text is "", for every reply shape.

    Fails if the content is returned as found, or one of the shapes is dropped.
    """
    assert reply_text(resp) == text


class _Failing:
    """A response whose access fails with the reply in the error message."""

    @property
    def choices(self) -> object:
        """Fail, naming the reply."""
        raise ValueError("private reply")

    def __getitem__(self, key: str) -> object:
        """Fail, naming the reply."""
        raise ValueError("private reply")

    def __str__(self) -> str:
        return "private reply"


@pytest.mark.parametrize(
    "resp",
    [{"unexpected": "private reply"}, _Failing()],
    ids=["unknown-shape", "errors-quoting-the-reply"],
)
def test_reply_text_logs_no_part_of_the_response(
    resp: object, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a debug line holds the response or an error message quoting it."""
    with caplog.at_level(logging.DEBUG):
        reply_text(resp)
    assert "failed" in caplog.text
    assert "private" not in caplog.text
