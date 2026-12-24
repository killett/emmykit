"""Local OpenAI-compatible model servers, such as llama.cpp or vLLM.

A server says what it serves at ``/v1/models``; each served id becomes one
catalogue row. A limit or lab that nothing states is ``None``.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http.client import HTTPException
from typing import Any
from urllib import request

from emmykit.constants import DEFAULT_ENCODING
from emmykit.llm.catalogue import CatalogueEntry, HostInfo

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LocalEndpoint:
    """A model server that the user runs.

    Attributes:
        name: Short token naming the server; no ``/`` or ``:``.
        base_url: Server URL; a trailing ``/v1`` is optional.
        models: Lab for each served model id that the user declares.
        api_key: Key the server expects, if any.
    """

    name: str
    base_url: str
    models: Mapping[str, str] = field(default_factory=dict)
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Check the name, which becomes part of each canonical model name.

        Raises:
            ValueError: The name is empty or contains ``/`` or ``:``.
        """
        if not self.name or "/" in self.name or ":" in self.name:
            raise ValueError(
                f"Local endpoint name {self.name!r} must be non-empty "
                "and contain no '/' or ':'"
            )

    @property
    def host_id(self) -> str:
        """The host identifier, ``local:<name>``."""
        return f"local:{self.name}"


def http_get_json(
    url: str, timeout: float, headers: Mapping[str, str] | None = None
) -> Any | None:
    """Fetch a URL and parse the body as JSON.

    Args:
        url: Address to GET.
        timeout: Seconds to wait for the server.
        headers: Extra request headers.

    Returns:
        The parsed JSON, or ``None`` on any network or parse failure.
    """
    try:
        req = request.Request(url, headers={"Accept": "application/json"})
        for key, value in (headers or {}).items():
            # Unredirected, so a redirect cannot take a key to another host.
            req.add_unredirected_header(key, value)
        with request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode(DEFAULT_ENCODING))
    except (OSError, HTTPException, ValueError, RecursionError) as error:
        # The type only: an error message can quote a header, and so the key.
        _log.debug("http_get_json failed for %s: %s", url, type(error).__name__)
        return None


def _positive(value: Any, minimum: float = 0.0) -> float | None:
    """Return a usable number from server data.

    Args:
        value: Anything the server sent.
        minimum: Smallest value accepted, beyond being above zero.

    Returns:
        ``value`` when it is a finite positive number of at least ``minimum``
        and not a ``bool``, else ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value <= 0 or not minimum <= value <= sys.float_info.max:
        return None
    return value


def _row(
    endpoint: LocalEndpoint, model_id: str, item: Mapping[str, Any]
) -> CatalogueEntry:
    """Build the catalogue row for one served model.

    Args:
        endpoint: The server offering the model.
        model_id: The served id.
        item: The server's description of the model.

    Returns:
        A local row with zero prices.
    """
    meta = item.get("meta")
    if not isinstance(meta, Mapping):
        meta = {}
    # vLLM states the served limit; llama.cpp states the training context.
    context = _positive(item.get("max_model_len"), 1) or _positive(
        meta.get("n_ctx_train"), 1
    )
    parameters = _positive(meta.get("n_params"))
    lab = endpoint.models.get(model_id)
    return CatalogueEntry(
        host=endpoint.host_id,
        model_id=model_id,
        display_name=model_id,
        lab=lab,
        lab_source=None if lab is None else "declared",
        context=None if context is None else int(context),
        price_input=0.0,
        price_output=0.0,
        is_local=True,
        parameters=None if parameters is None else float(parameters),
    )


def discover_local(
    endpoint: LocalEndpoint,
    *,
    get_json: Callable[
        [str, float, Mapping[str, str] | None], Any | None
    ] = http_get_json,
    timeout: float = 2.0,
) -> tuple[HostInfo, list[CatalogueEntry]]:
    """Ask a local server what it serves.

    Args:
        endpoint: The server to ask.
        get_json: Fetcher returning parsed JSON, or ``None`` on failure.
        timeout: Seconds to wait for the server.

    Returns:
        The host, and one row per served model. The list is empty when the
        server cannot be reached or its answer is not understood.
    """
    base = endpoint.base_url.rstrip("/").removesuffix("/v1").rstrip("/")
    api = f"{base}/v1"
    host = HostInfo(
        id=endpoint.host_id,
        name=endpoint.name,
        api=api,
        openai_compatible=True,
        is_local=True,
    )
    headers = (
        {"Authorization": f"Bearer {endpoint.api_key}"} if endpoint.api_key else None
    )
    answer = get_json(f"{api}/models", timeout, headers)
    data = answer.get("data") if isinstance(answer, Mapping) else None
    if not isinstance(data, list):
        return host, []
    rows = []
    for item in data:
        if not isinstance(item, Mapping):
            continue
        model_id = item.get("id")
        if isinstance(model_id, str) and model_id:
            rows.append(_row(endpoint, model_id, item))
    return host, rows
