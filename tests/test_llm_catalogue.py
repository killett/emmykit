"""Tests for the LLM catalogue data model (``emmykit.llm.catalogue``)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from emmykit.llm.catalogue import (
    AmbiguousModelError,
    Catalogue,
    CatalogueEntry,
    HostInfo,
    PriceTier,
    active_hosts,
    credentials_present,
    redirect_variables,
)
from tests._llm_samples import sample_catalogue


def _cat(*entries: CatalogueEntry) -> Catalogue:
    """Build a catalogue holding ``entries`` and a host for each of them."""
    hosts = {e.host: HostInfo(id=e.host, name=e.host.title()) for e in entries}
    return Catalogue(hosts=hosts, entries={e.name: e for e in entries}, family_labs={})


A = CatalogueEntry(
    host="anthropic", model_id="claude-sonnet-5-6", display_name="Claude Sonnet 5.6"
)
M = CatalogueEntry(
    host="mirror", model_id="claude-sonnet-5-6", display_name="Claude Sonnet 5.6"
)
L = CatalogueEntry(
    host="local:vllm",
    model_id="meta-llama/Llama-3.1-8B",
    display_name="x",
    is_local=True,
)


def test_canonical_name_joins_host_and_model_id() -> None:
    """Fails if the name drops the host or splits a model id that contains "/"."""
    assert A.name == "anthropic/claude-sonnet-5-6"
    assert L.name == "local:vllm/meta-llama/Llama-3.1-8B"


def test_resolve_accepts_a_canonical_name_and_a_unique_bare_id() -> None:
    """Fails if either lookup path is missing, or "/" in a bare id reads as a host."""
    cat = _cat(A, L)
    assert cat.resolve("anthropic/claude-sonnet-5-6") is A
    assert cat.resolve("claude-sonnet-5-6") is A
    assert cat.resolve("meta-llama/Llama-3.1-8B") is L  # bare id containing "/"


def test_resolve_prefers_an_exact_canonical_name_over_a_bare_id() -> None:
    """Fails if a row whose bare id looks like a canonical name shadows that row."""
    lookalike = CatalogueEntry(host="mirror", model_id=A.name, display_name="y")
    assert _cat(lookalike, A).resolve("anthropic/claude-sonnet-5-6") is A


def test_bare_id_on_two_hosts_is_refused_naming_both() -> None:
    """Fails if a shared bare id silently picks a host, or the message hides a choice."""
    with pytest.raises(AmbiguousModelError) as err:
        _cat(A, M).resolve("claude-sonnet-5-6")
    assert isinstance(err.value, ValueError)
    assert "anthropic/claude-sonnet-5-6" in str(err.value)
    assert "mirror/claude-sonnet-5-6" in str(err.value)
    assert _cat(A, M).resolve("mirror/claude-sonnet-5-6") is M


def test_unknown_name_is_a_key_error() -> None:
    """Fails if an unknown name returns None, a near match or another exception."""
    with pytest.raises(KeyError):
        _cat(A).resolve("gpt-nope")


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({"K": "sk-1"}, True),
        ({"K": ""}, False),
        ({"K": "   "}, False),
        ({}, False),
        ({"K2": "x"}, True),
    ],
)
def test_credentials_need_a_non_blank_variable(
    environ: dict[str, str], expected: bool
) -> None:
    """Fails if a blank value counts as a key, or only the first variable is read."""
    assert (
        credentials_present(HostInfo(id="h", name="H", env=("K", "K2")), environ)
        is expected
    )


def test_a_local_host_needs_no_credentials() -> None:
    """Fails if a local server is treated as unusable for lack of a key."""
    assert (
        credentials_present(HostInfo(id="local:x", name="x", is_local=True), {}) is True
    )


# One variable of the cloud host is set, as AWS_REGION is on many machines.
_SEVERAL_HOSTS = Catalogue(
    hosts={
        host.id: host
        for host in (
            HostInfo(id="openai", name="O", env=("OPENAI_API_KEY",)),
            HostInfo(id="groq", name="G", env=("GROQ_API_KEY",)),
            HostInfo(id="xai", name="X", env=("XAI_API_KEY",)),
            HostInfo(id="cloud", name="C", env=("AWS_ACCESS_KEY_ID", "AWS_REGION")),
        )
    },
    entries={},
    family_labs={},
)
_SEVERAL_KEYS = {"OPENAI_API_KEY": "k", "GROQ_API_KEY": "k", "AWS_REGION": "us-east-1"}


@pytest.mark.parametrize(
    ("named", "active"),
    [
        (None, {"openai", "groq"}),
        (["cloud"], {"cloud"}),
        (["cloud", "openai", "xai", "nowhere"], {"cloud", "openai"}),
        ("cloud", {"cloud"}),
        ("cloudy", set()),
        ([], set()),
    ],
)
def test_only_main_hosts_are_active_unless_others_are_named(
    named: str | list[str] | None, active: set[str]
) -> None:
    """Fails if a stray variable activates a host, or a name works without a key."""
    assert active_hosts(_SEVERAL_HOSTS, _SEVERAL_KEYS, named) == active


@pytest.mark.parametrize(
    ("host_id", "variable"),
    [
        ("openai", "OPENAI_BASE_URL"),
        ("openai", "OPENAI_API_BASE"),
        ("anthropic", "ANTHROPIC_BASE_URL"),
        ("anthropic", "ANTHROPIC_API_BASE"),
        ("mistral", "MISTRAL_AZURE_API_BASE"),
        ("my-host.ai", "MY_HOST_AI_BASE_URL"),
    ],
)
def test_a_base_url_variable_of_the_host_redirects_it(
    host_id: str, variable: str
) -> None:
    """Fails if a variable LiteLLM reads for the address goes unnoticed."""
    host = HostInfo(id=host_id, name="H")
    assert redirect_variables(host, {variable: "http://x", "PATH": "/"}) == [variable]


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("OPENAI_API_KEY", "k"),
        ("MY_OPENAI_BASE_URL", "http://x"),
        ("OPENAI_BASE_URL_OLD", "http://x"),
        ("OPENAIBASE_URL", "http://x"),
        ("ANTHROPIC_BASE_URL", "http://x"),
        ("OPENAI_BASE_URL", ""),
        ("OPENAI_BASE_URL", "  "),
    ],
)
def test_other_variables_do_not_redirect_a_host(variable: str, value: str) -> None:
    """Fails if a key, another host's variable or a blank one takes a host out."""
    assert redirect_variables(HostInfo(id="openai", name="O"), {variable: value}) == []


def test_redirects_are_found_by_every_prefix_and_sorted() -> None:
    """Fails if the extra prefix is ignored, replaces the host id or is not upper-cased."""
    environ = {"GOOGLE_BASE_URL": "u", "GEMINI_API_BASE": "u", "OTHER_BASE_URL": "u"}
    host = HostInfo(id="google", name="Google")
    assert redirect_variables(host, environ, prefixes=["gemini"]) == [
        "GEMINI_API_BASE",
        "GOOGLE_BASE_URL",
    ]
    assert redirect_variables(host, environ) == ["GOOGLE_BASE_URL"]


@pytest.mark.parametrize(
    ("value", "redirects"),
    [
        ("True", True),
        ("true", True),
        ("1", True),
        ("yes", True),
        ("anything", True),
        ("", False),
        (" ", False),
        ("0", False),
        ("false", False),
        ("False", False),
        (" false ", False),
        ("no", False),
        ("off", False),
        ("OFF", False),
    ],
)
def test_the_proxy_switch_redirects_every_remote_host(
    value: str, redirects: bool
) -> None:
    """Fails if the switch goes unnoticed, is on when turned off, or is local too."""
    environ = {"USE_LITELLM_PROXY": value}
    expected = ["USE_LITELLM_PROXY"] if redirects else []
    for host in (sample_catalogue().hosts["openai"], HostInfo(id="cloud", name="C")):
        assert redirect_variables(host, environ) == expected
    local = HostInfo(id="local:x", name="x", is_local=True)
    assert redirect_variables(local, environ) == []


def test_a_local_host_is_never_redirected() -> None:
    """Fails if a local server, whose address is always given, is taken out."""
    host = HostInfo(id="openai", name="x", is_local=True)
    assert redirect_variables(host, {"OPENAI_BASE_URL": "http://x"}) == []


@pytest.mark.parametrize(
    ("kwargs", "known"),
    [
        ({"price_input": 1e-6, "price_output": 2e-6}, True),
        ({"price_input": 0.0, "price_output": 2e-6}, False),
        ({"price_input": 1e-6, "price_output": 0.0}, False),
        ({"price_input": 0.0, "price_output": 0.0}, False),
        ({"price_input": None, "price_output": 2e-6}, False),
        ({"price_input": 1e-6, "price_output": None}, False),
        ({"is_local": True}, True),
        ({"is_local": True, "price_input": 0.0, "price_output": 0.0}, True),
    ],
)
def test_price_is_unknown_when_missing_or_zero_on_a_remote_host(
    kwargs: dict[str, Any], known: bool
) -> None:
    """Fails if a missing or zero price passes as free on a remote host."""
    assert (
        CatalogueEntry(host="h", model_id="m", display_name="m", **kwargs).price_known
        is known
    )


@pytest.mark.parametrize(
    ("tokens_in", "dollars"),
    [(1_000, 0.0006), (100_000, 0.0105), (100_001, 0.0525005), (150_000, 0.0775)],
)
def test_a_long_prompt_raises_the_price_of_the_whole_request(
    tokens_in: int, dollars: float
) -> None:
    """Fails if the limit is off by one, or only the tokens beyond it cost more.

    Anthropic's prices for Claude Haiku 5.5: $0.10 and $0.50 a million up to 100,000
    tokens of prompt, and $0.50 and $2.50 for a request with more. 1,000 tokens out.
    """
    row = CatalogueEntry(
        host="h",
        model_id="m",
        display_name="m",
        price_input=0.1e-6,
        price_output=0.5e-6,
        price_tiers=(PriceTier(100_000, 0.5e-6, 2.5e-6),),
    )
    assert row.cost_of(tokens_in, 1_000) == pytest.approx(dollars)


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize(
    ("tokens_in", "dollars"), [(10, 10.0), (11, 22.0), (20, 40.0), (21, 63.0)]
)
def test_the_highest_limit_that_is_passed_counts(
    tokens_in: int, dollars: float, order: int
) -> None:
    """Fails if the first tier that fits wins, or their order in the source matters."""
    tiers = (PriceTier(10, 2.0, 0.0), PriceTier(20, 3.0, 0.0))[::order]
    row = CatalogueEntry(
        host="h", model_id="m", display_name="m", price_input=1.0, price_tiers=tiers
    )
    assert row.cost_of(tokens_in, 5) == dollars


@pytest.mark.parametrize(
    ("host", "model_id", "chat"),
    [
        ("google", "deep-research-preview-04-2026", False),
        ("google", "deep-research-max-preview-04-2026", False),
        ("google", "gemini-3.5-flash-lite", True),
        ("elsewhere", "deep-research-preview-04-2026", True),
        ("elsewhere", "sonar-deep-research", True),
    ],
)
def test_googles_research_agents_are_no_chat_models(
    host: str, model_id: str, chat: bool
) -> None:
    """Fails if an agent that Google's chat API refuses can be picked for a prompt.

    Another host can offer a research model that does chat.
    """
    row = CatalogueEntry(host=host, model_id=model_id, display_name=model_id)
    assert row.is_chat is chat


@pytest.mark.parametrize(
    ("kwargs", "chat"),
    [
        ({}, True),
        ({"type": "chat"}, True),
        ({"type": "embedding"}, False),
        ({"output_modalities": ("audio",)}, False),
        ({"output_modalities": ("audio", "text")}, True),
    ],
)
def test_only_text_chat_rows_are_chat(kwargs: dict[str, Any], chat: bool) -> None:
    """Fails if an embedding or audio-only row could be picked for a chat request."""
    assert (
        CatalogueEntry(host="h", model_id="m", display_name="m", **kwargs).is_chat
        is chat
    )


@pytest.mark.parametrize(
    ("status", "deprecated"),
    [("deprecated", True), ("beta", False), ("alpha", False), (None, False)],
)
def test_only_the_deprecated_status_marks_a_row_deprecated(
    status: str | None, deprecated: bool
) -> None:
    """Fails if beta or alpha rows are dropped as deprecated, or deprecated ones kept."""
    row = CatalogueEntry(host="h", model_id="m", display_name="m", status=status)
    assert row.is_deprecated is deprecated


def _sourced_catalogue() -> Catalogue:
    """Build a two-host catalogue whose metadata fields all differ from the defaults."""
    base = _cat(A, M)
    return Catalogue(
        hosts=base.hosts,
        entries=base.entries,
        family_labs={"claude": "anthropic"},
        fetched_at=datetime(2026, 12, 24, tzinfo=UTC),
        layer="cache",
    )


def test_restrict_keeps_only_the_named_hosts_without_mutating() -> None:
    """Fails if other hosts' rows survive, metadata is lost or the original shrinks."""
    original = _sourced_catalogue()
    narrowed = original.restrict({"anthropic"})
    assert dict(narrowed.entries) == {A.name: A}
    assert set(narrowed.hosts) == {"anthropic"}
    assert narrowed.family_labs == {"claude": "anthropic"}
    assert narrowed.fetched_at == original.fetched_at
    assert narrowed.layer == "cache"
    assert set(original.entries) == {A.name, M.name}
    assert set(original.hosts) == {"anthropic", "mirror"}


def test_restrict_reads_one_string_as_one_host() -> None:
    """Fails if a string is searched for host ids, so "mirror" also admits "mir"."""
    inner = CatalogueEntry(host="mir", model_id="m", display_name="m")
    narrowed = _cat(M, inner).restrict("mirror")
    assert set(narrowed.hosts) == {"mirror"}
    assert set(narrowed.entries) == {M.name}


def test_extended_adds_rows_and_hosts_without_mutating() -> None:
    """Fails if additions are lost, metadata is reset or the original is changed."""
    original = _sourced_catalogue()
    local = HostInfo(id="local:vllm", name="vllm", is_local=True)
    bigger = original.extended([local], [L])
    assert dict(bigger.entries) == {A.name: A, M.name: M, L.name: L}
    assert bigger.hosts["local:vllm"] is local
    assert set(bigger.hosts) == {"anthropic", "mirror", "local:vllm"}
    assert bigger.family_labs == {"claude": "anthropic"}
    assert bigger.fetched_at == original.fetched_at
    assert bigger.layer == "cache"
    assert set(original.entries) == {A.name, M.name}
    assert set(original.hosts) == {"anthropic", "mirror"}
