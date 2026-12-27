"""Tests for what every LLM transport shares."""

from __future__ import annotations

import logging
import types
from datetime import UTC, datetime
from typing import Any

import pytest

from emmykit.llm.catalogue import HostInfo
from emmykit.llm.transport import (
    CONNECT_TIMEOUT,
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


def test_the_limit_for_connecting() -> None:
    """Fails if the limit that both transports share changes unnoticed."""
    assert CONNECT_TIMEOUT == 10.0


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
    ("headers", "delay"),
    [
        ({"retry-after": None}, None),
        ({"retry-after": 7}, None),
        ({"retry-after-ms": None, "retry-after": "1"}, 1.0),
        ({"retry-after-ms": 250, "retry-after": b"1"}, None),
    ],
)
def test_retry_delay_ignores_a_value_that_is_not_a_string(
    headers: dict[str, Any], delay: float | None
) -> None:
    """Fails if a library's odd header value raises or counts as a delay."""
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
    """Fails if printing a request reveals the prompt, the key or a password."""
    request = Request(
        model="openai/m",
        messages=({"role": "user", "content": "private prompt"},),
        max_tokens=5,
        temperature=None,
        timeout=1.0,
        api_key="private-key",
        host=HostInfo(
            id="local:box",
            name="box",
            api="http://user:private-password@127.0.0.1/v1",
            is_local=True,
        ),
    )
    assert "openai/m" in repr(request)
    assert "private" not in repr(request)


def test_a_reply_does_not_show_its_text_and_has_its_own_headers() -> None:
    """Fails if printing a reply reveals it, or replies share one headers mapping."""
    first, second = Reply("private reply"), Reply("other")
    assert "private" not in repr(first)
    assert first.headers == {}
    assert first.headers is not second.headers


def _chat(content: object) -> dict[str, list[object]]:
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
        ({"choices": [{"text": None}]}, ""),
        ({"choices": [{"text": 5}]}, "5"),
        ({"choices": [{"text": [{"text": "li"}, {"text": "st"}]}]}, "list"),
        (_object(text=None), ""),
        ({"choices": [{"delta": {"content": None}}]}, ""),
        ({"choices": [{"delta": {"content": None, "text": "after"}}]}, "after"),
        ({"choices": [{"delta": {"content": [{"text": "seg"}]}}]}, "seg"),
        ({"choices": [{"message": {"role": "assistant"}}]}, ""),
        ({"choices": [{"message": {}}]}, ""),
        (_object(message=types.SimpleNamespace(role="assistant")), ""),
        (_object(message={"role": "assistant"}), ""),
        ({"choices": [{"message": {"role": "assistant"}, "text": "told"}]}, "told"),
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
        "completion-none",
        "completion-number",
        "completion-segments",
        "object-completion-none",
        "delta-none",
        "delta-none-then-text",
        "delta-segments",
        "message-without-content",
        "message-empty",
        "object-message-without-content",
        "object-dict-message-without-content",
        "message-without-content-then-text",
    ],
)
def test_reply_text_is_always_a_string(resp: object, text: str) -> None:
    """Segment lists are joined and a missing text is "", for every reply shape.

    Fails if the content is returned as found, or one of the shapes is dropped.
    """
    assert reply_text(resp) == text


@pytest.mark.parametrize(
    "resp",
    [
        {},
        {"choices": []},
        {"other": "private reply"},
        {"choices": [{"delta": {}}]},
        {"choices": [{"finish_reason": "stop"}]},
        {"choices": [{"message": None}]},
        {"choices": [{"message": "private reply"}]},
        {"choices": [{"message": ["private reply"]}]},
        _object(message=None),
        _object(finish_reason="stop"),
        types.SimpleNamespace(choices=[_chat("private reply")["choices"][0]]),
        object(),
        None,
        "<html>private reply</html>",
    ],
    ids=[
        "empty",
        "no-choices",
        "unknown-shape",
        "delta-without-text",
        "no-message-and-no-text",
        "message-none",
        "message-string",
        "message-list",
        "object-message-none",
        "object-no-message-and-no-text",
        "content-in-an-unknown-shape",
        "plain-object",
        "none",
        "html",
    ],
)
def test_reply_text_refuses_an_answer_without_a_text_field(resp: object) -> None:
    """Fails if an unreadable answer is passed off as a reply, or quoted."""
    with pytest.raises(RequestRejectedError) as raised:
        reply_text(resp)
    assert str(raised.value) == "unreadable answer"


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
    with caplog.at_level(logging.DEBUG), pytest.raises(RequestRejectedError):
        reply_text(resp)
    assert "failed" in caplog.text
    assert "private" not in caplog.text


@pytest.mark.parametrize(
    "kind",
    [
        TransportError,
        RateLimitedError,
        AccountError,
        ModelUnavailableError,
        ContextTooLongError,
        TransientError,
        RequestRejectedError,
    ],
)
def test_every_failure_says_whether_the_request_was_sent(
    kind: type[TransportError],
) -> None:
    """Fails if a kind of failure cannot be marked as not sent, or is so by itself."""
    assert kind("x").sent is True
    assert kind("x", sent=False).sent is False


@pytest.mark.parametrize(
    ("given", "sent"),
    [
        ({}, True),
        ({"connection": True}, False),
        ({"connection": True, "sent": True}, True),
        ({"sent": False}, False),
    ],
    ids=["reached", "not reached", "the caller's word", "refused before sending"],
)
def test_a_failure_to_connect_was_not_sent(given: dict[str, Any], sent: bool) -> None:
    """Fails if a host that was not reached counts as sent to, or ``sent`` is overruled."""
    assert TransientError("x", **given).sent is sent
