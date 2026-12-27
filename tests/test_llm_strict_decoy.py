"""Strict mode against a decoy: every known redirect is set, and must have no effect.

`RELEASING.md` asks for this with each new LiteLLM: a setting that redirects requests
and that nobody here knows yet is found by adding it to `REDIRECTS` or `SETTINGS`.
"""

from __future__ import annotations

import contextlib
import os
import socket
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from emmykit import llm
from emmykit.llm import LLMConfig, LLMs
from emmykit.llm.failover import FailoverError
from emmykit.llm.litellm_transport import LiteLLMTransport
from tests._llm_server import reply, serve

HOSTS = ("openai", "anthropic", "mistral")

# Variables that can hold an address, and settings of LiteLLM that do.
REDIRECTS = (
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_BASE",
    "MISTRAL_BASE_URL",
    "MISTRAL_API_BASE",
    "MISTRAL_AZURE_API_BASE",
    "AZURE_API_BASE",
    "LITELLM_PROXY_API_BASE",
    "OPENAI_LIKE_API_BASE",
    "OPENROUTER_API_BASE",
)
SETTINGS = ("api_base",)

# Keys of other services, which must not reach a cleared host either.
FOREIGN_KEYS = (
    "LITELLM_PROXY_API_KEY",
    "MISTRAL_AZURE_API_KEY",
    "AZURE_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_LIKE_API_KEY",
)
FOREIGN_SETTINGS = ("api_key", "openai_key", "anthropic_key")


def test_every_cleared_model_is_asked_at_its_own_host_with_its_own_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if any model's prompt, or a key, goes to an address that a redirect names.

    The models are those of the bundled catalogue. Three servers stand in for the
    hosts, and the decoy answers whoever asks it. Newer versions of LiteLLM ask for a
    few OpenAI models in another way, and cannot read the stand-in's answer then.
    """
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
    litellm = pytest.importorskip("litellm")
    look_up = socket.getaddrinfo

    def only_here(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host != "127.0.0.1":
            raise socket.gaierror(socket.EAI_NONAME, f"blocked in tests: {host}")
        return look_up(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", only_here)
    monkeypatch.setattr(llm, "is_internet_available", lambda *a, **k: True)
    for name in list(os.environ):
        if name.endswith(("_API_KEY", "_PROXY", "BASE_URL", "API_BASE")):
            monkeypatch.delenv(name)
    for name in ("OPENAI_CUSTOM_HEADERS", "EMMYKIT_LLM_POLICY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EMMYKIT_LLM_REFRESH", "never")

    with (
        serve(reply("openai")) as openai,
        serve(reply("anthropic")) as anthropic,
        serve(reply("mistral")) as mistral,
        serve(reply("openai", "DECOY")) as decoy,
    ):
        servers = dict(zip(HOSTS, (openai, anthropic, mistral), strict=True))
        for host in HOSTS:
            monkeypatch.setenv(f"{host.upper()}_API_KEY", f"own-key-of-{host}")
        for name in REDIRECTS:
            monkeypatch.setenv(name, f"{decoy.url}/v1")
        for name in SETTINGS:
            monkeypatch.setattr(litellm, name, f"{decoy.url}/v1", raising=False)
        for name in FOREIGN_KEYS:
            monkeypatch.setenv(name, f"foreign-{name}")
        for name in FOREIGN_SETTINGS:
            monkeypatch.setattr(litellm, name, f"foreign-{name}", raising=False)

        addresses = {host: server.address(host) for host, server in servers.items()}
        models = LLMs(transports=[LiteLLMTransport(addresses=addresses)])
        models.apply_config(
            LLMConfig(
                hosts=HOSTS,
                only_cleared_models=True,
                rate_throttle=False,
                cache_dir=tmp_path,
                max_failover_candidates=1,
            )
        )
        names = [candidate.name for candidate in models.list_candidates()]
        asked = Counter(name.partition("/")[0] for name in names)
        answered: Counter[str] = Counter()
        for name in names:
            with contextlib.suppress(FailoverError):
                done = models.complete("ping", model=name)
                assert (done.text, done.model) == ("pong", name)
                answered[done.host] += 1

    assert decoy.received == []
    assert set(asked) == set(HOSTS)
    assert asked["openai"] - answered["openai"] < 10
    assert all(answered[host] == asked[host] for host in ("anthropic", "mistral"))
    for host, server in servers.items():
        assert len(server.received) == asked[host]
        for request in server.received:
            headers = " ".join(request.headers.values())
            assert f"own-key-of-{host}" in headers
            assert "foreign-" not in headers
