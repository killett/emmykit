"""Tests for local OpenAI-compatible endpoints (``emmykit.llm.local``)."""

from __future__ import annotations

import io
import logging
import urllib.request
from collections.abc import Mapping
from email.message import Message
from http.client import IncompleteRead
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request
from urllib.response import addinfourl

import pytest

from emmykit.llm.catalogue import HostInfo
from emmykit.llm.local import LocalEndpoint, discover_local, http_get_json

VLLM: dict[str, Any] = {
    "object": "list",
    "data": [{"id": "meta-llama/Llama-3.1-8B", "max_model_len": 131072}],
}
LLAMACPP: dict[str, Any] = {
    "data": [
        {"id": "qwen-local", "meta": {"n_ctx_train": 32768, "n_params": 7615616512}},
        {"id": "granite-local", "meta": {}},
        {"no": "id"},
        "junk",
    ]
}


class _Get:
    """A fake fetcher that records what it was asked."""

    def __init__(self, answer: Any, props: Any = None) -> None:
        """Store the answers to give.

        Args:
            answer: Returned for the model list.
            props: Returned for ``/props``.
        """
        self.answer = answer
        self.props = props
        self.seen: list[str] = []
        self.timeouts: list[float] = []
        self.headers: list[Mapping[str, str] | None] = []

    def __call__(
        self, url: str, timeout: float, headers: Mapping[str, str] | None
    ) -> Any:
        """Record the request and return the answer.

        Args:
            url: Requested URL.
            timeout: Requested timeout in seconds.
            headers: Requested extra headers.

        Returns:
            The answer stored for this kind of URL.
        """
        self.seen.append(url)
        self.timeouts.append(timeout)
        self.headers.append(headers)
        return self.props if url.endswith("/props") else self.answer


class _Transport:
    """Stands in for the network below urllib's opener and handlers."""

    def __init__(self) -> None:
        """Start with an empty JSON object as every response."""
        self.requests: list[Request] = []
        self.bodies: dict[str, bytes] = {}
        self.redirects: dict[str, str] = {}
        self.error: Exception | None = None

    def open(self, request: Request) -> addinfourl:
        """Record a request at the point where it would leave the machine.

        Args:
            request: The request after all handlers have prepared it.

        Returns:
            The configured response.
        """
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        url = request.full_url
        headers = Message()
        code = 200
        if url in self.redirects:
            headers["Location"] = self.redirects[url]
            code = 302
        body = io.BytesIO(self.bodies.get(url, b"{}"))
        response = addinfourl(body, headers, url, code)
        response.msg = "stub"  # type: ignore[attr-defined]
        return response


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> _Transport:
    """Replace the HTTP and HTTPS transports, with no proxy settings.

    Args:
        monkeypatch: Pytest's patching fixture.

    Returns:
        The recording transport.
    """
    fake = _Transport()
    for name in ("http_proxy", "https_proxy", "no_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    # urlopen caches its opener, and with it the proxies of an earlier test.
    monkeypatch.setattr(urllib.request, "_opener", None)
    monkeypatch.setattr(
        urllib.request.HTTPHandler, "http_open", lambda _, r: fake.open(r)
    )
    monkeypatch.setattr(
        urllib.request.HTTPSHandler, "https_open", lambda _, r: fake.open(r)
    )
    return fake


def test_served_models_become_local_rows() -> None:
    """Fails if the URL gets two slashes or a field is read from the wrong key."""
    endpoint = LocalEndpoint(
        name="llamacpp",
        base_url="http://localhost:8080/",
        models={"granite-local": "ibm"},
    )
    get = _Get(LLAMACPP)
    host, rows = discover_local(endpoint, get_json=get)
    assert get.seen == ["http://localhost:8080/v1/models"]
    assert host == HostInfo(
        id="local:llamacpp",
        name="llamacpp",
        api="http://localhost:8080/v1",
        openai_compatible=True,
        is_local=True,
    )
    assert [r.name for r in rows] == [
        "local:llamacpp/qwen-local",
        "local:llamacpp/granite-local",
    ]
    qwen, granite = rows
    assert (
        qwen.context,
        qwen.parameters,
        qwen.lab,
        qwen.price_input,
        qwen.is_local,
    ) == (None, 7615616512.0, None, 0.0, True)
    assert qwen.price_output == 0.0
    assert (qwen.host, qwen.display_name) == ("local:llamacpp", "qwen-local")
    assert (granite.context, granite.parameters, granite.lab, granite.lab_source) == (
        None,
        None,
        "ibm",
        "declared",
    )
    assert qwen.lab_source is None


def test_an_id_containing_a_slash_survives() -> None:
    """Fails if the id is split at ``/`` or ``max_model_len`` is ignored."""
    _, rows = discover_local(
        LocalEndpoint(name="vllm", base_url="http://gpu:8000"), get_json=_Get(VLLM)
    )
    assert rows[0].model_id == "meta-llama/Llama-3.1-8B"
    assert rows[0].context == 131072


@pytest.mark.parametrize("answer", [None, [], {"data": "nope"}, {}, "junk"])
def test_a_dead_or_confused_server_yields_no_rows(answer: Any) -> None:
    """Fails if a malformed answer raises or produces rows."""
    endpoint = LocalEndpoint(name="x", base_url="http://x")
    assert discover_local(endpoint, get_json=_Get(answer))[1] == []


@pytest.mark.parametrize("name", ["", "a/b", "a:b"])
def test_an_endpoint_name_must_be_a_plain_token(name: str) -> None:
    """Fails if a name that would corrupt ``host/model_id`` is accepted."""
    with pytest.raises(ValueError, match="endpoint name"):
        LocalEndpoint(name=name, base_url="http://x")


@pytest.mark.parametrize("item_id", ["", 7, None, ["a"]])
def test_an_item_without_a_usable_id_is_skipped(item_id: Any) -> None:
    """Fails if an empty or non-string id becomes a row or stops later items."""
    answer = {"data": [{"id": item_id}, {"id": "good"}]}
    _, rows = discover_local(
        LocalEndpoint(name="x", base_url="http://x"), get_json=_Get(answer)
    )
    assert [r.model_id for r in rows] == ["good"]


@pytest.mark.parametrize(
    "value",
    [True, 0, -5, "4096", None, float("inf"), float("nan"), 10**400],
)
def test_unusable_numbers_are_unknown(value: Any) -> None:
    """Fails if a bool, non-positive, non-numeric or unbounded value is kept."""
    answer = {
        "data": [
            {
                "id": "m",
                "max_model_len": value,
                "meta": {"n_ctx_train": value, "n_params": value},
            }
        ]
    }
    _, rows = discover_local(
        LocalEndpoint(name="x", base_url="http://x"), get_json=_Get(answer)
    )
    assert (rows[0].context, rows[0].parameters) == (None, None)


def _props(n_ctx: Any) -> dict[str, Any]:
    """Build a llama.cpp ``/props`` answer.

    Args:
        n_ctx: The served context to report.

    Returns:
        The answer.
    """
    return {"default_generation_settings": {"n_ctx": n_ctx}}


def _trained(model_id: str) -> dict[str, Any]:
    """Build a llama.cpp model item with a large training context.

    Args:
        model_id: The served id.

    Returns:
        The item.
    """
    return {"id": model_id, "meta": {"n_ctx_train": 131072}}


@pytest.mark.parametrize(("props", "context"), [(_props(4096), 4096), (None, None)])
def test_a_single_llamacpp_model_takes_the_served_context(
    props: Any, context: int | None
) -> None:
    """Fails if the training context is reported as what the server accepts."""
    get = _Get({"data": [_trained("m")]}, props)
    _, rows = discover_local(
        LocalEndpoint(name="x", base_url="http://x/v1", api_key="k"),
        get_json=get,
        timeout=3.0,
    )
    assert rows[0].context == context
    assert get.seen == ["http://x/v1/models", "http://x/props"]
    assert get.headers == [{"Authorization": "Bearer k"}] * 2
    assert get.timeouts == [3.0, 3.0]


@pytest.mark.parametrize(
    "props",
    [
        _props(True),
        _props(0),
        _props(-1),
        _props(4096.0),
        _props("4096"),
        _props(10**400),
        {"default_generation_settings": 5},
        {},
        [],
        "junk",
    ],
)
def test_an_odd_props_answer_gives_no_context(props: Any) -> None:
    """Fails if a malformed ``/props`` raises or yields a context."""
    _, rows = discover_local(
        LocalEndpoint(name="x", base_url="http://x"),
        get_json=_Get({"data": [_trained("m")]}, props),
    )
    assert rows[0].context is None


@pytest.mark.parametrize(
    ("items", "contexts"),
    [
        ([], []),
        ([_trained("a"), _trained("b")], [None, None]),
        ([{"id": "a", "max_model_len": 100}], [100]),
        ([{"id": "a", "max_model_len": 100}, {"id": "b"}], [100, None]),
    ],
)
def test_props_is_not_asked_when_it_cannot_help(
    items: list[dict[str, Any]], contexts: list[int | None]
) -> None:
    """Fails if one server-wide limit is given to several models, or beats vLLM."""
    get = _Get({"data": items}, _props(4096))
    _, rows = discover_local(LocalEndpoint(name="x", base_url="http://x"), get_json=get)
    assert [r.context for r in rows] == contexts
    assert get.seen == ["http://x/v1/models"]


@pytest.mark.parametrize("limit", [0, 0.5, True])
def test_an_unusable_served_limit_falls_back_to_props(limit: Any) -> None:
    """Fails if a junk ``max_model_len`` hides the limit ``/props`` states."""
    _, rows = discover_local(
        LocalEndpoint(name="x", base_url="http://x"),
        get_json=_Get({"data": [{"id": "m", "max_model_len": limit}]}, _props(4096)),
    )
    assert rows[0].context == 4096


def test_a_repeated_id_yields_the_first_row_only() -> None:
    """Fails if a repeat adds a row, replaces the first, or blocks ``/props``."""
    answer = {
        "data": [
            {"id": "m", "meta": {"n_params": 1}},
            {"id": "m", "meta": {"n_params": 2}},
        ]
    }
    _, rows = discover_local(
        LocalEndpoint(name="x", base_url="http://x"),
        get_json=_Get(answer, _props(4096)),
    )
    assert [(r.model_id, r.parameters, r.context) for r in rows] == [("m", 1.0, 4096)]


def test_the_timeout_reaches_the_fetcher() -> None:
    """Fails if the caller's timeout is dropped or the default changes."""
    endpoint = LocalEndpoint(name="x", base_url="http://x")
    get = _Get(None)
    discover_local(endpoint, get_json=get)
    discover_local(endpoint, get_json=get, timeout=7.5)
    assert get.timeouts == [2.0, 7.5]


def test_the_default_fetcher_reads_json_over_http(transport: _Transport) -> None:
    """Fails if the default is not wired, or drops the header or timeout."""
    transport.bodies = {
        "http://x/v1/models": b'{"data": [{"id": "served"}]}',
        "http://x/props": b'{"default_generation_settings": {"n_ctx": 8}}',
    }
    _, rows = discover_local(LocalEndpoint(name="x", base_url="http://x"))
    assert [(r.model_id, r.context) for r in rows] == [("served", 8)]
    assert [r.full_url for r in transport.requests] == list(transport.bodies)
    for request in transport.requests:
        assert request.get_header("Accept") == "application/json"
        assert request.timeout == 2.0


@pytest.mark.parametrize("scheme", ["http", "https"])
@pytest.mark.parametrize("headers", [None, {"Authorization": "Bearer k"}])
def test_no_environment_proxy_is_used(
    scheme: str,
    headers: dict[str, str] | None,
    transport: _Transport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a proxy variable diverts the request, and the key, to a proxy."""
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:3128")
    monkeypatch.setenv("https_proxy", "http://proxy.invalid:3128")
    http_get_json(f"{scheme}://localhost:8080/v1/models", 1.0, headers)
    [request] = transport.requests
    assert request.host == "localhost:8080"
    assert not request.has_proxy()
    # A tunnelled https request keeps its host and records it here instead.
    assert getattr(request, "_tunnel_host", None) is None


@pytest.mark.parametrize(
    "error",
    [
        URLError("refused"),
        HTTPError("http://x", 401, "no", None, None),  # type: ignore[arg-type]
        TimeoutError(),
        ConnectionResetError(),
        IncompleteRead(b""),
    ],
)
def test_a_network_failure_returns_none(
    error: Exception, transport: _Transport
) -> None:
    """Fails if a network error escapes and crashes model discovery."""
    transport.error = error
    assert http_get_json("http://x", 1.0) is None
    assert len(transport.requests) == 1


@pytest.mark.parametrize("body", [b"<html>", b"\xff\xfe\xff", b""])
def test_an_unparseable_body_returns_none(body: bytes, transport: _Transport) -> None:
    """Fails if a decode or JSON error escapes."""
    transport.bodies["http://x"] = body
    assert http_get_json("http://x", 1.0) is None
    assert len(transport.requests) == 1


def test_a_url_without_a_scheme_returns_none() -> None:
    """Fails if a mistyped base URL raises instead of yielding nothing."""
    assert http_get_json("localhost-without-scheme", 1.0) is None


def test_the_api_key_stays_out_of_the_repr() -> None:
    """Fails if printing or logging an endpoint exposes its key."""
    endpoint = LocalEndpoint(name="x", base_url="http://x", api_key="sk-secret")
    assert "sk-secret" not in repr(endpoint)
    assert endpoint.api_key == "sk-secret"


@pytest.mark.parametrize(
    ("api_key", "headers"),
    [("secret", {"Authorization": "Bearer secret"}), (None, None), ("", None)],
)
def test_discovery_authenticates_only_with_a_key(
    api_key: str | None, headers: dict[str, str] | None
) -> None:
    """Fails if the key is not sent, or a keyless endpoint sends a header."""
    get = _Get(None)
    discover_local(
        LocalEndpoint(name="x", base_url="http://x", api_key=api_key), get_json=get
    )
    assert get.headers == [headers]


def test_the_request_carries_the_given_headers(transport: _Transport) -> None:
    """Fails if headers are accepted but never put on the request."""
    assert http_get_json("http://x", 1.0, {"Authorization": "Bearer k"}) == {}
    [request] = transport.requests
    assert request.get_header("Authorization") == "Bearer k"
    assert request.get_header("Accept") == "application/json"


def test_a_redirect_does_not_carry_the_key_elsewhere(transport: _Transport) -> None:
    """Fails if urllib would forward the Authorization header to another host."""
    transport.redirects["http://x"] = "http://elsewhere/"
    http_get_json("http://x", 1.0, {"Authorization": "Bearer k"})
    first, followed = transport.requests
    assert first.get_header("Authorization") == "Bearer k"
    assert followed.full_url == "http://elsewhere/"
    assert followed.get_header("Authorization") is None


def test_a_rejected_key_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if an error message quoting the header value reaches the log."""
    # A trailing newline makes http.client raise ValueError quoting the header,
    # before any connection is opened to the discard port.
    caplog.set_level(logging.DEBUG)
    endpoint = LocalEndpoint(
        name="x", base_url="http://127.0.0.1:9", api_key="sk-secret\n"
    )
    assert discover_local(endpoint)[1] == []
    assert "ValueError" in caplog.text
    assert "sk-secret" not in caplog.text


@pytest.mark.parametrize(
    "base_url",
    ["http://h:8080", "http://h:8080/", "http://h:8080/v1", "http://h:8080/v1/"],
)
def test_a_trailing_v1_is_not_doubled(base_url: str) -> None:
    """Fails if a base URL given with ``/v1`` asks for ``/v1/v1/models``."""
    get = _Get(None)
    host, _ = discover_local(LocalEndpoint(name="x", base_url=base_url), get_json=get)
    assert get.seen == ["http://h:8080/v1/models"]
    assert host.api == "http://h:8080/v1"
