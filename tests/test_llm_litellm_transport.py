"""Tests for sending through LiteLLM, against stand-in providers on 127.0.0.1."""

from __future__ import annotations

import itertools
import json
import logging
import os
import socket
import sys
import types
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from emmykit.llm.catalogue import CatalogueEntry, HostInfo
from emmykit.llm.litellm_transport import (
    HOST_ADDRESS,
    LiteLLMTransport,
    can_pin,
    classify,
    library_redirects,
    redirects,
    request_arguments,
)
from emmykit.llm.transport import (
    AccountError,
    ContextTooLongError,
    ModelUnavailableError,
    RateLimitedError,
    Request,
    RequestRejectedError,
    TransientError,
    TransportError,
)
from tests._llm_server import PROVIDERS, REFUSALS, Answer, Server, reply, serve

MODEL = {
    "openai": "gpt-6-luna",
    "anthropic": "claude-haiku-5-5",
    "mistral": "ministral-3b-2512",
    "google": "gemini-3-pro",
    "xai": "grok-4",
}
KEY_VARIABLE = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "google": "GEMINI_API_KEY",
    "xai": "XAI_API_KEY",
}
ADDRESS_VARIABLES = {
    "openai": ("OPENAI_BASE_URL",),
    "anthropic": ("ANTHROPIC_BASE_URL",),
    # LiteLLM 1.73.6 reads only the second for a chat.
    "mistral": ("MISTRAL_API_BASE", "MISTRAL_AZURE_API_BASE"),
}
KEY = "sk-test-0123456789abcdef"
PROMPT = "Why do the zonal jets in the abyssal Pacific\nalternate with latitude?"
EXPECTED = {
    "bad key": AccountError,
    "no credit": AccountError,
    "no access": ModelUnavailableError,
    "unknown model": ModelUnavailableError,
    "too long": ContextTooLongError,
    "bad value": RequestRejectedError,
    "rate limit": RateLimitedError,
    "error 500": TransientError,
    "error 503": TransientError,
    "error 529": TransientError,
}

Send = Callable[..., TransportError]


@pytest.fixture(autouse=True)
def surroundings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow no connection but to this machine, and start with no redirect set."""
    for name in list(os.environ):
        if name.upper().endswith(("_PROXY", "BASE_URL", "API_BASE")):
            monkeypatch.delenv(name)
    for variable in KEY_VARIABLE.values():
        monkeypatch.setenv(variable, KEY)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    look_up = socket.getaddrinfo

    def only_here(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in ("127.0.0.1", "localhost"):
            raise socket.gaierror(socket.EAI_NONAME, f"blocked in tests: {host}")
        return look_up(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", only_here)


@pytest.fixture
def litellm() -> Any:
    """Import LiteLLM, or skip the test."""
    return pytest.importorskip("litellm")


@pytest.fixture
def looked_up(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect the names of the hosts that are looked up; none is found."""
    names: list[str] = []

    def record(host: Any, *args: Any, **kwargs: Any) -> Any:
        names.append(host)
        raise socket.gaierror(socket.EAI_NONAME, "blocked in tests")

    monkeypatch.setattr(socket, "getaddrinfo", record)
    return names


@pytest.fixture
def elsewhere() -> Iterator[Server]:
    """Run a second server, which must see nothing."""
    with serve(reply("openai")) as server:
        yield server


def make_host(host: str) -> HostInfo:
    """Build a host with its key variable."""
    return HostInfo(id=host, name=host.title(), env=(KEY_VARIABLE[host],))


def make_request(name: str, /, **changes: Any) -> Request:
    """Build a request for a host's test model, pinned to the host's address."""
    values: dict[str, Any] = {
        "model": f"{name}/{MODEL[name]}",
        "messages": ({"role": "user", "content": PROMPT},),
        "max_tokens": 5,
        "temperature": None,
        "timeout": 5.0,
        "row": CatalogueEntry(
            host=name, model_id=MODEL[name], display_name=MODEL[name]
        ),
        "host": make_host(name),
        "pin_address": True,
    }
    return Request(**{**values, **changes})


def transport_to(server: Server) -> LiteLLMTransport:
    """Build a transport that takes a server for all three providers."""
    return LiteLLMTransport(
        addresses={provider: server.address(provider) for provider in PROVIDERS}
    )


def refusal(server: Server, provider: str, **changes: Any) -> TransportError:
    """Send a request that must fail, and return the error."""
    with pytest.raises(TransportError) as caught:
        transport_to(server).send(make_request(provider, **changes))
    return caught.value


# ---- what each failure becomes ----


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize(("case", "provider"), list(REFUSALS))
def test_refusals(case: str, provider: str) -> None:
    """Fails if a refusal gets the wrong class, or is retried behind our back."""
    with serve(REFUSALS[case, provider]) as server:
        error = refusal(server, provider)
    assert type(error) is EXPECTED[case]
    assert str(error).startswith(f"HTTP {REFUSALS[case, provider].status}: ")
    assert len(server.received) == 1
    assert error.__cause__ is not None
    if isinstance(error, RateLimitedError):
        assert error.retry_after == 7.0
    if isinstance(error, TransientError):
        assert (error.connection, error.timed_out) == (False, False)
    if case in ("error 503", "error 529"):
        assert error.headers["retry-after"] == "7"


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", PROVIDERS)
def test_nothing_listening(provider: str) -> None:
    """Fails if an unreachable host passes for a server error, as LiteLLM's 500 says."""
    with serve(Answer()) as server:
        pass  # its port is free again
    error = refusal(server, provider)
    assert isinstance(error, TransientError)
    assert (error.connection, error.timed_out) == (True, False)
    assert "HTTP" not in str(error)
    assert "Connection refused" in str(error)


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", PROVIDERS)
def test_no_answer_in_time(provider: str) -> None:
    """Fails if a timeout is not marked as one, or the request is sent again."""
    with serve(Answer(silent=True)) as server:
        error = refusal(server, provider, timeout=0.2)
    assert isinstance(error, TransientError)
    assert (error.connection, error.timed_out) == (False, True)
    assert len(server.received) == 1


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_dropped_connection_may_pass(provider: str) -> None:
    """Fails if a server that hangs up counts as unreachable or as an unreadable answer."""
    with serve(Answer(hang_up=True)) as server:
        error = refusal(server, provider)
    assert isinstance(error, TransientError)
    assert (error.connection, error.timed_out) == (False, False)
    assert len(server.received) == 1


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    "body",
    [
        b"<html>the secret reply</html>",
        b'{"content": [{"type": "text", "text": "the secret reply',
        {"the secret reply": 1},
        b"",
    ],
    ids=["html", "cut off", "another shape", "empty"],
)
def test_an_unreadable_answer_is_rejected(provider: str, body: Any) -> None:
    """Fails if LiteLLM's made-up status 500 is believed, or its text is passed on."""
    with serve(Answer(200, body)) as server:
        error = refusal(server, provider)
    assert type(error) is RequestRejectedError
    assert "secret reply" not in str(error)
    assert len(server.received) == 1


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    "body",
    [
        {"note": "429, rate limit, the secret reply"},
        {"note": "This model's maximum context length is the secret reply"},
        # The JSON error is then at column 429, and says so.
        b"[" + b" " * 427 + b'"the secret reply',
    ],
    ids=["429", "context length", "column 429"],
)
def test_a_status_guessed_from_the_text_is_not_believed(
    provider: str, body: Any
) -> None:
    """Fails if LiteLLM's guess from words in an unreadable answer sets the class."""
    with serve(Answer(200, body)) as server:
        error = refusal(server, provider)
    assert type(error) is RequestRejectedError
    assert "secret reply" not in str(error)


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", ["openai", "mistral"])
def test_an_answer_without_choices_is_rejected(provider: str) -> None:
    """Fails if an answer with no reply in it is returned as if it were one."""
    answer = reply(provider)
    answer.body["choices"] = []
    with serve(answer) as server:
        assert type(refusal(server, provider)) is RequestRejectedError


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (402, RequestRejectedError),
        (409, RequestRejectedError),
        (413, ContextTooLongError),
        (422, RequestRejectedError),
        (502, TransientError),
    ],
)
def test_other_statuses(
    provider: str, status: int, expected: type[TransportError]
) -> None:
    """Fails if LiteLLM's status is used where it differs from the server's."""
    with serve(Answer(status, {"error": {"message": "no"}})) as server:
        error = refusal(server, provider)
    assert type(error) is expected
    assert len(server.received) == 1


@pytest.mark.usefixtures("litellm")
def test_xai_is_sent_one_request() -> None:
    """Fails if LiteLLM 1.73.6 drops max_retries for xAI and sends three."""
    answer = Answer(500, {"error": {"message": "no"}})
    with serve(answer) as server:
        transport = LiteLLMTransport(addresses={"xai": server.address("xai")})
        with pytest.raises(TransientError):
            transport.send(make_request("xai"))
    assert len(server.received) == 1


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", PROVIDERS)
def test_no_retry_setting_reaches_the_provider(provider: str) -> None:
    """Fails if LiteLLM puts max_retries in the body, which a provider refuses."""
    with serve(reply(provider)) as server:
        transport_to(server).send(make_request(provider))
    assert "max_retries" not in server.received[0].body
    assert "num_retries" not in server.received[0].body


@pytest.mark.usefixtures("litellm")
def test_an_error_the_caller_is_handling_is_not_ours() -> None:
    """Fails if the caller's own ConnectionError is taken for the cause of a refusal."""
    try:
        raise ConnectionError("the caller's own trouble")
    except ConnectionError:
        with serve(REFUSALS["bad key", "openai"]) as server:
            refused = refusal(server, "openai")
        with serve(Answer(200, {"no": "choices"})) as server:
            unreadable = refusal(server, "mistral")
    assert type(refused) is AccountError
    assert type(unreadable) is RequestRejectedError


@pytest.mark.usefixtures("litellm")
def test_a_model_litellm_does_not_know() -> None:
    """Fails if a name LiteLLM cannot place counts as a bad request."""
    request = make_request(
        "openai", model="mystery-model", row=None, host=None, pin_address=False
    )
    with pytest.raises(ModelUnavailableError):
        LiteLLMTransport().send(request)


class Refused(Exception):
    """An error with a status, as LiteLLM raises them."""

    def __init__(self, status: Any, message: str = "no", **attributes: Any) -> None:
        """Set a status, a message and other attributes."""
        super().__init__(message)
        self.status_code = status
        self.__dict__.update(attributes)


def linked(*links: Exception) -> Exception:
    """Make each error the cause of the one before it; return the first."""
    for error, cause in itertools.pairwise(links):
        error.__cause__ = cause
    return links[0]


ACCOUNT_WORDS = [
    "insufficient_quota",
    "exceeded your current quota",
    "credit balance",
]
TOO_LONG_WORDS = [
    "context_length_exceeded",
    "ContextWindowExceeded",
    "prompt is too long",
    "prompt_too_long",
    "maximum context length",
    "exceed the configured limit",
]
NO_MODEL_WORDS = ["invalid_model", "Invalid model:", "LLM Provider NOT provided"]


@pytest.mark.parametrize("status", [400, 413, 422, 429])
@pytest.mark.parametrize(
    ("words", "expected"),
    [(words, AccountError) for words in ACCOUNT_WORDS]
    + [(words, ContextTooLongError) for words in TOO_LONG_WORDS]
    + [(words, ModelUnavailableError) for words in NO_MODEL_WORDS],
)
def test_the_providers_words_decide(
    status: int, words: str, expected: type[TransportError]
) -> None:
    """Fails if a phrase is not looked for, in any case, in message, code and type."""
    assert type(classify(Refused(status, f"Sorry, {words.upper()}."))) is expected
    assert type(classify(Refused(status, code=words))) is expected
    assert type(classify(Refused(status, type=words))) is expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, AccountError),
        (403, ModelUnavailableError),
        (404, ModelUnavailableError),
        (418, RequestRejectedError),
    ],
)
def test_other_statuses_need_no_words(
    status: int, expected: type[TransportError]
) -> None:
    """Fails if a phrase overrules a status that says enough by itself."""
    assert type(classify(Refused(status, "maximum context length"))) is expected


@pytest.mark.parametrize(
    "cause",
    [
        ConnectionResetError("reset"),
        socket.gaierror(-2, "unknown name"),
        type("ConnectError", (Exception,), {})("no route"),
        type("ConnectTimeout", (Exception,), {})("too slow"),
    ],
    ids=lambda cause: type(cause).__name__,
)
def test_no_connection_is_found_in_the_chain(cause: Exception) -> None:
    """Fails if a kind of failed connection is missed, or counts as a timeout."""
    outer = type("Timeout", (Refused,), {})(408)
    error = classify(linked(outer, Exception("between"), cause))
    assert isinstance(error, TransientError)
    assert (error.connection, error.timed_out) == (True, False)


def test_the_chain_is_followed_for_ten_links() -> None:
    """Fails if the tenth link is not read, the eleventh is, or a loop never ends."""
    tenth = [Refused(500), *(Exception(str(n)) for n in range(8)), ConnectionError()]
    found = classify(linked(*tenth))
    assert isinstance(found, TransientError) and found.connection
    assert len(tenth) == 10
    eleventh = [*(Refused(503) for _ in range(10)), ConnectionError()]
    missed = classify(linked(*eleventh))
    assert isinstance(missed, TransientError) and not missed.connection
    first, second = Refused(400), Exception("second")
    first.__cause__, second.__cause__ = second, first
    assert type(classify(first)) is RequestRejectedError


@pytest.mark.parametrize("status", [400, 401, 404, 429, 503])
def test_a_status_needs_someone_who_gave_it(status: int) -> None:
    """Fails if a status counts that the error at the root of the chain does not have."""
    guessed = classify(linked(Refused(status, "the reply"), Exception(), KeyError("x")))
    assert type(guessed) is RequestRejectedError
    assert "the reply" not in str(guessed)


def test_a_bare_500_is_an_unreadable_answer() -> None:
    """Fails if the 500 LiteLLM gives an answer without choices counts as a server's."""
    error = classify(Refused(500, "the reply"))
    assert type(error) is RequestRejectedError
    assert "the reply" not in str(error)
    assert type(classify(Refused(503))) is TransientError


def test_a_guessed_timeout_does_not_quote_the_answer() -> None:
    """Fails if the text is passed on when LiteLLM read "timed out" in an answer."""
    guess = type("Timeout", (Refused,), {})(408, "Request timed out, said the reply")
    assert "the reply" not in str(classify(linked(guess, KeyError("x"))))


def test_nothing_before_an_answer_counts() -> None:
    """Fails if the chain is followed past the server's answer, to an older error."""
    answer = type("HTTPStatusError", (Exception,), {})()
    answer.response = types.SimpleNamespace(status_code=401, headers={})
    error = classify(linked(Refused(500), answer, ConnectionError("an older one")))
    assert type(error) is AccountError


def test_an_implicit_cause_counts() -> None:
    """Fails if only ``raise ... from`` is followed, not an error raised in a handler."""
    error = Refused(500)
    error.__context__ = ConnectionRefusedError()
    found = classify(error)
    assert isinstance(found, TransientError) and found.connection


@pytest.mark.parametrize("error", [KeyError("the secret reply"), Refused("500")])
def test_an_unexpected_exception_is_rejected(error: Exception) -> None:
    """Fails if an error without a usable status raises, or its text is passed on."""
    result = classify(error)
    assert type(result) is RequestRejectedError
    assert "secret" not in str(result)
    assert type(error).__name__ in str(result)


# ---- what the message may hold ----


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("status", [400, 401, 422, 429, 500])
@pytest.mark.parametrize("provider", PROVIDERS)
def test_no_key_and_no_prompt_in_a_message(
    provider: str,
    status: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if what a provider repeats reaches the message or our log."""
    answers = [
        _message(f"Bad key {KEY}, is it yours?"),
        _message(PROMPT),
        {"detail": [{"msg": "Bad input", "input": PROMPT}]},
        _message("x" * 260 + PROMPT),
    ]
    for body in answers:
        with (
            caplog.at_level(logging.DEBUG, logger="emmykit"),
            serve(Answer(status, body)) as server,
        ):
            error = refusal(server, provider)
        for text in (str(error), caplog.text):
            assert KEY not in text and "sk-test" not in text
            assert "zonal jets" not in text and "Why do" not in text
        assert len(str(error)) <= 300


def _message(text: str) -> dict[str, Any]:
    """Word a refusal that says nothing but a text."""
    return {"error": {"message": text, "type": "x", "code": None}}


def test_keys_from_every_source_are_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a source is skipped, or a key is cut in two before it is replaced."""
    monkeypatch.setenv("HOST_TOKEN", "token-from-the-host\n")
    monkeypatch.setenv("SOME_API_KEY", "key-from-another-variable")
    monkeypatch.setenv("SOME_AUTH_TOKEN", "auth-from-a-third-one")
    host = HostInfo(id="h", name="H", env=("HOST_TOKEN", "UNSET_TOKEN"))
    request = make_request("openai", host=host, api_key="key-of-the-request")
    text = (
        "token-from-the-host key-from-another-variable auth-from-a-third-one "
        "key-of-the-request is bad"
    )
    message = str(classify(Refused(400, text), request))
    assert message.count("[key]") == 4
    assert "from-" not in message and "of-the" not in message
    assert message.endswith("is bad")
    cut = str(classify(Refused(400, "x" * 290 + "token-from-the-host"), request))
    assert "token" not in cut


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", ["openai", "mistral"])
def test_a_key_that_cannot_be_sent(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a key with a line end, which the HTTP library quotes, is shown."""
    monkeypatch.setenv(KEY_VARIABLE[provider], f"{KEY}\n")
    with serve(reply(provider)) as server:
        error = refusal(server, provider)
    assert type(error) is RequestRejectedError
    assert KEY not in str(error)
    assert server.received == []


@pytest.mark.parametrize(
    "prompt",
    [
        "The model is slow. " * 40,
        'Say "hi"\nand wave',
        "Где находится абиссаль?",
        "\n".join(str(depth) for depth in range(1000, 1040)),
        "for z in depths:\n        print(z)\n" * 10,
    ],
    ids=["long", "quoted", "not ascii", "a table", "code"],
)
def test_a_repeated_prompt_is_recognised(prompt: str) -> None:
    """Fails if a prompt is missed when a provider escapes it or cuts it short."""
    request = make_request("openai", messages=({"role": "user", "content": prompt},))
    for echo in (
        prompt,
        repr(prompt),
        json.dumps(prompt),
        json.dumps(prompt, ensure_ascii=False),
        prompt[: max(40, len(prompt) // 2)],
    ):
        message = str(classify(Refused(422, f"Bad input: {echo}"), request))
        assert "Bad input" not in message
        assert "repeats the prompt" in message


def test_a_short_prompt_does_not_hide_the_reason() -> None:
    """Fails if a prompt such as "hi" is found inside other words."""
    request = make_request("openai", messages=({"role": "user", "content": "hi"},))
    message = str(classify(Refused(400, "This machine\nis  off"), request))
    assert "This machine is off" in message


def test_a_long_reason_is_cut() -> None:
    """Fails if a message can be longer than 300 characters."""
    message = str(classify(Refused(400, "Bad value. " + "x" * 5000)))
    assert len(message) == 300
    assert "Bad value." in message


# ---- headers ----


@pytest.mark.parametrize(
    "attributes",
    [
        {"litellm_response_headers": {"Retry-After": "2.5"}},
        {
            "litellm_response_headers": None,
            "response": types.SimpleNamespace(headers={"Retry-After": "2.5"}),
        },
    ],
    ids=["LiteLLM's attribute", "the response"],
)
def test_headers_of_a_refusal(attributes: dict[str, Any]) -> None:
    """Fails if either place where LiteLLM keeps headers is not read."""
    error = classify(Refused(429, **attributes))
    assert isinstance(error, RateLimitedError)
    assert error.retry_after == 2.5
    assert error.headers == {"retry-after": "2.5"}


def test_a_rate_limit_without_headers() -> None:
    """Fails if a delay is made up where none is stated."""
    error = classify(Refused(429))
    assert isinstance(error, RateLimitedError)
    assert error.retry_after is None


# ---- replies ----


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize(
    ("provider", "header"),
    [
        ("openai", "x-ratelimit-remaining-requests"),
        ("anthropic", "anthropic-ratelimit-requests-remaining"),
        ("mistral", "x-ratelimit-remaining-req-minute"),
    ],
)
def test_a_reply(provider: str, header: str) -> None:
    """Fails if text, usage, reason or a header is lost or swapped for a provider."""
    with serve(reply(provider, "pong")) as server:
        result = transport_to(server).send(make_request(provider))
    assert (result.text, result.finish_reason) == ("pong", "stop")
    assert (result.tokens_in, result.tokens_out) == (3, 2)
    assert result.headers[header] == "41"
    assert len(server.received) == 1
    sent = server.received[0]
    assert sent.body["model"] == MODEL[provider]
    assert sent.body["messages"][0]["role"] == "user"
    assert KEY in (sent.headers.get("x-api-key") or sent.headers["authorization"])


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", PROVIDERS)
def test_an_empty_text_is_a_reply(provider: str) -> None:
    """Fails if a reply cut off before its first word is an error, or reads "None"."""
    with serve(reply(provider, "", finish="length")) as server:
        result = transport_to(server).send(make_request(provider))
    assert (result.text, result.finish_reason) == ("", "length")


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", ["openai", "mistral"])
def test_a_message_without_content_is_an_empty_reply(provider: str) -> None:
    """Fails if a model that only reasoned, up to its limit, seems to have failed."""
    answer = reply(provider, finish="length")
    del answer.body["choices"][0]["message"]["content"]
    with serve(answer) as server:
        result = transport_to(server).send(make_request(provider))
    assert (result.text, result.finish_reason, result.tokens_out) == ("", "length", 2)


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", ["openai", "mistral"])
def test_usage_that_is_not_stated_is_unknown(provider: str) -> None:
    """Fails if LiteLLM's zeros for a missing usage are reported as a count."""
    answer = reply(provider)
    del answer.body["usage"]
    with serve(answer) as server:
        result = transport_to(server).send(make_request(provider))
    assert (result.text, result.tokens_in, result.tokens_out) == ("pong", None, None)


# ---- addresses ----


def set_address(monkeypatch: pytest.MonkeyPatch, provider: str, to: Server) -> None:
    """Name a server in the variables that LiteLLM reads a provider's address from."""
    for variable in ADDRESS_VARIABLES[provider]:
        monkeypatch.setenv(variable, to.address(provider))


def redirect_everything(
    monkeypatch: pytest.MonkeyPatch, litellm: Any, how: str, to: str
) -> None:
    """Make LiteLLM send requests without an address somewhere else."""
    if how == "litellm.api_base":
        monkeypatch.setattr(litellm, "api_base", to)
    elif how == "litellm.use_litellm_proxy":
        monkeypatch.setattr(litellm, "use_litellm_proxy", True, raising=False)
        monkeypatch.setenv("LITELLM_PROXY_API_BASE", to)
        monkeypatch.setenv("LITELLM_PROXY_API_KEY", KEY)
    elif how == "USE_LITELLM_PROXY":
        monkeypatch.setenv(how, "True")
        monkeypatch.setenv("LITELLM_PROXY_API_BASE", to)
        monkeypatch.setenv("LITELLM_PROXY_API_KEY", KEY)
    else:
        monkeypatch.setenv(how, to)


@pytest.mark.parametrize("how", ["variable", "litellm.api_base"])
@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_pinned_request_goes_to_the_hosts_address(
    provider: str,
    how: str,
    litellm: Any,
    elsewhere: Server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a redirect takes a strict-mode request, prompt and key, elsewhere."""
    if how == "variable":
        set_address(monkeypatch, provider, elsewhere)
    else:
        redirect_everything(monkeypatch, litellm, how, elsewhere.address(provider))
    with serve(reply(provider)) as server:
        assert transport_to(server).send(make_request(provider)).text == "pong"
    assert len(server.received) == 1
    assert elsewhere.received == []


@pytest.mark.parametrize("how", ["USE_LITELLM_PROXY", "litellm.use_litellm_proxy"])
@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_proxy_switch_stops_a_pinned_request(
    provider: str,
    how: str,
    litellm: Any,
    elsewhere: Server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if LiteLLM may treat a provider as its proxy, and send it the proxy's key."""
    set_address(monkeypatch, provider, elsewhere)
    redirect_everything(monkeypatch, litellm, how, elsewhere.address(provider))
    with (
        serve(reply(provider)) as server,
        pytest.raises(RequestRejectedError) as caught,
    ):
        transport_to(server).send(make_request(provider))
    assert how in str(caught.value)
    # An address the request would have overruled is not what stopped it.
    assert "BASE" not in str(caught.value)
    assert server.received == []
    assert elsewhere.received == []


@pytest.mark.usefixtures("litellm")
def test_a_transport_goes_by_its_own_addresses(
    elsewhere: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a host is let through for an address that this transport lacks."""
    set_address(monkeypatch, "openai", elsewhere)
    with pytest.raises(RequestRejectedError, match="OPENAI_BASE_URL"):
        LiteLLMTransport(addresses={}).send(make_request("openai"))
    assert elsewhere.received == []


SWITCH = "USE_LITELLM_PROXY"
OWN = {"openai": "http://own"}


@pytest.mark.parametrize(
    ("host", "environ", "settings", "addresses", "expected"),
    [
        ("openai", {}, {}, OWN, True),
        ("openai", {"OPENAI_BASE_URL": "http://x"}, {}, OWN, True),
        ("openai", {}, {"api_base": "http://x"}, OWN, True),
        ("openai", {SWITCH: "True"}, {}, OWN, False),
        ("openai", {SWITCH: "false"}, {}, OWN, True),
        ("openai", {}, {"use_litellm_proxy": True}, OWN, False),
        ("openai", {"OPENAI_BASE_URL": "http://x"}, {}, {}, False),
        ("google", {}, {}, OWN, True),
        ("google", {"GEMINI_API_BASE": "http://x"}, {}, OWN, False),
        ("google", {"OPENAI_BASE_URL": "http://x"}, {}, OWN, True),
        ("google", {}, {"api_base": "http://x"}, OWN, False),
        ("google", {SWITCH: "True"}, {}, OWN, False),
        ("google", {}, {"use_litellm_proxy": True}, OWN, False),
    ],
)
def test_can_pin(
    host: str,
    environ: dict[str, str],
    settings: dict[str, Any],
    addresses: dict[str, str],
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a redirect that an address overrules counts, or another does not."""
    module = types.SimpleNamespace(**settings)
    monkeypatch.setitem(sys.modules, "litellm", module)  # type: ignore[arg-type]
    assert can_pin(make_host(host), environ, addresses) is expected


def test_can_pin_knows_the_providers_and_local_servers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if the default addresses are not used, or a local server is redirected."""
    module = types.SimpleNamespace(api_base="http://x", use_litellm_proxy=False)
    monkeypatch.setitem(sys.modules, "litellm", module)  # type: ignore[arg-type]
    assert all(can_pin(make_host(provider), {}) for provider in PROVIDERS)
    assert not can_pin(make_host("xai"), {})
    module.use_litellm_proxy = True
    box = HostInfo(id="local:box", name="box", is_local=True)
    assert can_pin(box, {SWITCH: "True"})


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize(
    ("provider", "name"),
    [
        ("openai", "api.openai.com"),
        ("anthropic", "api.anthropic.com"),
        ("mistral", "api.mistral.ai"),
    ],
)
def test_the_default_addresses_are_the_providers_own(
    provider: str,
    name: str,
    elsewhere: Server,
    looked_up: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a transport made without addresses does not pin the real ones."""
    set_address(monkeypatch, provider, elsewhere)
    with pytest.raises(TransientError) as caught:
        LiteLLMTransport().send(make_request(provider))
    assert caught.value.connection
    assert looked_up == [name]
    assert elsewhere.received == []


def test_host_addresses() -> None:
    """Fails if an address changes, such as a ``/v1`` that LiteLLM adds itself."""
    assert HOST_ADDRESS == {
        "openai": "https://api.openai.com/v1",
        "anthropic": "https://api.anthropic.com",
        "mistral": "https://api.mistral.ai/v1",
    }


@pytest.mark.parametrize(
    "how",
    [
        "GEMINI_API_BASE",
        "litellm.api_base",
        "USE_LITELLM_PROXY",
        "litellm.use_litellm_proxy",
    ],
)
def test_a_redirected_host_without_an_address_is_refused(
    how: str,
    litellm: Any,
    elsewhere: Server,
    looked_up: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if strict mode sends where a redirect points, or does not say why not."""
    redirect_everything(monkeypatch, litellm, how, elsewhere.url)
    with pytest.raises(RequestRejectedError) as caught:
        LiteLLMTransport().send(make_request("google"))
    assert how in str(caught.value)
    assert elsewhere.url not in str(caught.value)
    assert elsewhere.received == []
    assert looked_up == []


@pytest.mark.usefixtures("litellm")
def test_a_host_without_an_address_or_a_redirect_is_sent_to(
    looked_up: list[str],
) -> None:
    """Fails if strict mode refuses every host that has no address here."""
    with pytest.raises(TransientError):
        LiteLLMTransport().send(make_request("xai"))
    assert looked_up == ["api.x.ai"]


@pytest.mark.usefixtures("litellm")
def test_a_pinned_request_needs_a_known_host(looked_up: list[str]) -> None:
    """Fails if strict mode sends without knowing whose address is right."""
    with pytest.raises(RequestRejectedError):
        LiteLLMTransport().send(make_request("openai", host=None))
    assert looked_up == []


@pytest.mark.usefixtures("litellm")
@pytest.mark.parametrize("provider", PROVIDERS)
def test_an_unpinned_request_carries_no_address(
    provider: str, elsewhere: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if an address is sent outside strict mode, overruling the user's variable."""
    elsewhere.answer = reply(provider)
    set_address(monkeypatch, provider, elsewhere)
    with serve(reply(provider)) as server:
        transport_to(server).send(make_request(provider, pin_address=False))
    assert server.received == []
    assert len(elsewhere.received) == 1


def test_redirects_reads_the_prefix_too() -> None:
    """Fails if Gemini's variable, named after LiteLLM's prefix, is not counted."""
    google = make_host("google")
    assert redirects(google, {"GEMINI_API_BASE": "http://x"}) == ["GEMINI_API_BASE"]
    assert redirects(google, {"OPENAI_BASE_URL": "http://x"}) == []


def test_library_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if an attribute that is set is missed, or one that is not is listed."""
    module = types.SimpleNamespace(api_base=None)
    monkeypatch.setitem(sys.modules, "litellm", module)  # type: ignore[arg-type]
    assert library_redirects() == []
    module.api_base = "http://x"
    assert library_redirects() == ["litellm.api_base"]
    module.use_litellm_proxy = True
    assert library_redirects() == ["litellm.api_base", "litellm.use_litellm_proxy"]


def test_library_redirects_does_not_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if asking imports LiteLLM, which takes seconds."""
    monkeypatch.delitem(sys.modules, "litellm", raising=False)
    assert library_redirects() == []
    assert "litellm" not in sys.modules


# ---- arguments ----


def test_request_arguments() -> None:
    """Fails if an argument is missing, or a temperature is sent that was not given."""
    messages = [{"role": "user", "content": PROMPT}]
    assert request_arguments(make_request("openai")) == {
        "model": "openai/gpt-6-luna",
        "messages": messages,
        "max_tokens": 5,
        "timeout": 5.0,
        "num_retries": 0,
        "max_retries": 0,
    }
    warm = request_arguments(make_request("openai", temperature=0.0))
    assert (warm["temperature"], warm["drop_params"]) == (0.0, True)


def test_model_names() -> None:
    """Fails if a host's LiteLLM prefix is not used, or a name without a row changes."""
    assert request_arguments(make_request("google"))["model"] == "gemini/gemini-3-pro"
    given = make_request("google", model="as/given", row=None)
    assert request_arguments(given)["model"] == "as/given"


def test_handles() -> None:
    """Fails if a local server's requests go through LiteLLM, or others do not."""
    transport = LiteLLMTransport()
    assert transport.handles(make_host("xai"))
    assert transport.handles(None)
    assert not transport.handles(HostInfo(id="local:box", name="box", is_local=True))


# ---- without LiteLLM, and counting ----


def test_a_missing_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if a missing LiteLLM is not named with the command that installs it."""
    monkeypatch.setitem(sys.modules, "litellm", None)  # type: ignore[arg-type]
    with pytest.raises(ImportError, match=r"pip install 'emmykit\[llm\]'"):
        LiteLLMTransport().send(make_request("openai"))
    assert LiteLLMTransport().count_tokens(make_request("openai")) is None


@pytest.mark.usefixtures("litellm")
def test_count_tokens() -> None:
    """Fails if the prompt is not what is counted."""
    messages = ({"role": "user", "content": "word " * 1000},)
    count = LiteLLMTransport().count_tokens(make_request("openai", messages=messages))
    # About one token a word, and a few for the message around them.
    assert count is not None and 1000 <= count <= 1020


@pytest.mark.parametrize("result", [0, -1, None, True, "12", 3.5, ValueError("x")])
def test_a_useless_count_is_none(
    result: Any, litellm: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a count that is no positive whole number is passed on, or an error is."""

    def counter(**kwargs: Any) -> Any:
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(litellm, "token_counter", counter)
    assert LiteLLMTransport().count_tokens(make_request("openai")) is None
