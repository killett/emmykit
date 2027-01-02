"""Strict mode against a decoy: every known redirect is set, and must have no effect.

`RELEASING.md` asks for this with each new LiteLLM: a setting that redirects requests
and that nobody here knows yet is found by adding it to `REDIRECTS` or `SETTINGS`.
"""

from __future__ import annotations

import socket
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest

from emmykit import llm
from emmykit.llm import LLMConfig, LLMs
from emmykit.llm.failover import FailoverError
from emmykit.llm.litellm_transport import LiteLLMTransport
from tests._helpers import clear_llm_settings
from tests._llm_server import reply, responses_reply, serve

HOSTS = ("openai", "anthropic", "mistral", "google")

# Variables that can hold an address, and settings of LiteLLM that do.
REDIRECTS = (
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_BASE",
    "ANTHROPIC_GOOGLE_CLOUD_BASE_URL",
    "MISTRAL_BASE_URL",
    "MISTRAL_API_BASE",
    "MISTRAL_AZURE_API_BASE",
    "GEMINI_API_BASE",
    "GEMINI_BASE_URL",
    "GOOGLE_API_BASE",
    "GOOGLE_GEMINI_BASE_URL",
    "VERTEX_API_BASE",
    "VERTEXAI_API_BASE",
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
    "PALM_API_KEY",
    "OPENAI_LIKE_API_KEY",
)
FOREIGN_SETTINGS = ("api_key", "openai_key", "anthropic_key")


def test_every_cleared_model_is_asked_at_its_own_host_with_its_own_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if any model's prompt, or a key, goes to an address that a redirect names.

    The models are those of the bundled catalogue. Four servers stand in for the
    hosts, and the decoy answers whoever asks it. An old LiteLLM cannot be given
    Google's address, so there Google must be left out. LiteLLM asks for some OpenAI models
    through the Responses API, and newer versions for more of them, so the stand-in
    answers there too. Fails as well if the reply of any model cannot be read.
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
    clear_llm_settings(monkeypatch)
    monkeypatch.setenv("EMMYKIT_LLM_REFRESH", "never")

    with (
        serve(reply("openai")) as openai,
        serve(reply("anthropic")) as anthropic,
        serve(reply("mistral")) as mistral,
        serve(reply("google")) as google,
        serve(reply("openai", "DECOY")) as decoy,
    ):
        openai.at["/v1/responses"] = responses_reply()
        servers = dict(zip(HOSTS, (openai, anthropic, mistral, google), strict=True))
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
        unanswered = []
        for name in names:
            try:
                done = models.complete("ping", model=name)
            except FailoverError as error:
                unanswered.append(str(error))
            else:
                assert (done.text, done.model) == ("pong", name)

    assert decoy.received == []
    is_old = tuple(int(n) for n in version("litellm").split(".")[:3]) < (1, 112, 0)
    assert set(asked) == set(HOSTS) - ({"google"} if is_old else set())
    assert unanswered == []
    for host, server in servers.items():
        assert len(server.received) == asked[host]
        for request in server.received:
            headers = " ".join(request.headers.values())
            assert f"own-key-of-{host}" in headers
            assert "foreign-" not in headers
