"""Tests for local OpenAI-compatible endpoints (``emmykit.llm.local``)."""

from __future__ import annotations

import io
import logging
from collections.abc import Callable, Mapping
from http.client import IncompleteRead
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler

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

    def __init__(self, answer: Any) -> None:
        """Store the answer to give.

        Args:
            answer: Returned by every call.
        """
        self.answer = answer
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
            The stored answer.
        """
        self.seen.append(url)
        self.timeouts.append(timeout)
        self.headers.append(headers)
        return self.answer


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
    ) == (32768, 7615616512.0, None, 0.0, True)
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


@pytest.mark.parametrize(
    ("item", "context"),
    [
        ({"max_model_len": 100, "meta": {"n_ctx_train": 200}}, 100),
        ({"max_model_len": 0, "meta": {"n_ctx_train": 200}}, 200),
        ({"meta": "junk"}, None),
        ({"max_model_len": 0.5}, None),
    ],
)
def test_context_source_order(item: dict[str, Any], context: int | None) -> None:
    """Fails if the served limit loses, the fallback is lost, or 0 is stored."""
    _, rows = discover_local(
        LocalEndpoint(name="x", base_url="http://x"),
        get_json=_Get({"data": [{"id": "m", **item}]}),
    )
    assert rows[0].context == context


def test_the_timeout_reaches_the_fetcher() -> None:
    """Fails if the caller's timeout is dropped or the default changes."""
    endpoint = LocalEndpoint(name="x", base_url="http://x")
    get = _Get(None)
    discover_local(endpoint, get_json=get)
    discover_local(endpoint, get_json=get, timeout=7.5)
    assert get.timeouts == [2.0, 7.5]


def test_the_default_fetcher_reads_json_over_http() -> None:
    """Fails if the default is not wired, or drops the header or timeout."""
    with patch(
        "urllib.request.urlopen",
        return_value=io.BytesIO(b'{"data": [{"id": "served"}]}'),
    ) as urlopen:
        _, rows = discover_local(LocalEndpoint(name="x", base_url="http://x"))
    assert [r.model_id for r in rows] == ["served"]
    request = urlopen.call_args.args[0]
    assert request.full_url == "http://x/v1/models"
    assert request.get_header("Accept") == "application/json"
    assert urlopen.call_args.kwargs == {"timeout": 2.0}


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
def test_a_network_failure_returns_none(error: Exception) -> None:
    """Fails if a network error escapes and crashes model discovery."""
    with patch("urllib.request.urlopen", side_effect=error):
        assert http_get_json("http://x", 1.0) is None


@pytest.mark.parametrize("body", [b"<html>", b"\xff\xfe\xff", b""])
def test_an_unparseable_body_returns_none(body: bytes) -> None:
    """Fails if a decode or JSON error escapes."""
    opened: Callable[..., io.BytesIO] = lambda *args, **kwargs: io.BytesIO(body)
    with patch("urllib.request.urlopen", opened):
        assert http_get_json("http://x", 1.0) is None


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


def test_the_request_carries_the_given_headers() -> None:
    """Fails if headers are accepted but never put on the request."""
    with patch("urllib.request.urlopen", return_value=io.BytesIO(b"{}")) as urlopen:
        assert http_get_json("http://x", 1.0, {"Authorization": "Bearer k"}) == {}
    request = urlopen.call_args.args[0]
    assert request.get_header("Authorization") == "Bearer k"
    assert request.get_header("Accept") == "application/json"


def test_a_redirect_does_not_carry_the_key_elsewhere() -> None:
    """Fails if urllib would forward the Authorization header to another host."""
    with patch("urllib.request.urlopen", return_value=io.BytesIO(b"{}")) as urlopen:
        http_get_json("http://x", 1.0, {"Authorization": "Bearer k"})
    followed = HTTPRedirectHandler().redirect_request(
        urlopen.call_args.args[0],
        None,  # type: ignore[arg-type]
        302,
        "Found",
        {},  # type: ignore[arg-type]
        "http://elsewhere/",
    )
    assert followed is not None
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
