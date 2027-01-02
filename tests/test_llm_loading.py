"""From a catalogue to the rows that `LLMs` loads: hosts, policy, redirects, skills."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import pytest

from emmykit.llm.catalogue import Catalogue, CatalogueEntry, HostInfo
from emmykit.llm.litellm_transport import obstacles, redirects
from emmykit.llm.loading import LoadedRows, load_rows, refresh_mode
from emmykit.llm.policy import (
    DEFAULT_POLICY_PATH,
    ClearedPolicy,
    PolicyConflictError,
    load_policy,
)
from emmykit.llm.scores import UNKNOWN, RowScores, Skill
from tests._llm_samples import sample_catalogue, sample_rule, sample_scores

KEYS = {"OPENAI_API_KEY": "k", "MISTRAL_API_KEY": "k"}
CLEARED = {
    "openai/gpt-6-sol",
    "openai/gpt-6-luna",
    "openai/gpt-5-mini",
    "openai/gpt-free",
    "mistral/mistral-large-4",
    "mistral/mistral-small-2603",
}
REFUSED = {"mistral/deepseek-v4-1-flash-1017", "mistral/zai-glm-5-4"}


def _policy(**overrides: bool) -> ClearedPolicy:
    """Return the packaged policy with only these overrides, of OpenAI models."""
    named = {
        f"openai/{key.replace('_', '-')}": value for key, value in overrides.items()
    }
    return replace(load_policy(DEFAULT_POLICY_PATH), overrides=named)


def _load(
    environ: Mapping[str, str] = KEYS,
    *,
    catalogue: Catalogue | None = None,
    policy: ClearedPolicy | None = None,
    strict: bool = True,
    **options: Any,
) -> LoadedRows:
    """Load rows of the sample catalogue with the sample scores."""
    return load_rows(
        catalogue or sample_catalogue(),
        policy or _policy(),
        sample_scores(),
        sample_rule(),
        environ,
        strict=strict,
        redirects=redirects,
        obstacles=obstacles,
        **options,
    )


def _with_latest_twin(plain: CatalogueEntry) -> Catalogue:
    """Return the sample with `plain`, and a "(latest)" row only its twin can score."""
    latest = CatalogueEntry(
        host="openai",
        model_id="sol-latest",
        display_name="GPT-6 Sol (latest)",
        lab="openai",
    )
    return sample_catalogue().extended([], [plain, latest])


def test_strict_mode_keeps_only_cleared_chat_rows_of_hosts_with_credentials() -> None:
    """Fails if a refused, deprecated, embedding or keyless host's row is kept.

    Also fails if a refused row leaves a trace in the verdicts or the scores.
    """
    loaded = _load()

    assert set(loaded.catalogue.entries) == CLEARED
    assert set(loaded.catalogue.hosts) == {"openai", "mistral"}
    assert set(loaded.verdicts) == CLEARED
    assert set(loaded.scores) == CLEARED


def test_lenient_mode_keeps_refused_rows_with_their_verdicts() -> None:
    """Fails if `strict` is ignored, or a refused row is marked as cleared."""
    loaded = _load(strict=False)

    assert set(loaded.catalogue.entries) == CLEARED | REFUSED
    refused = {name for name, verdict in loaded.verdicts.items() if not verdict.cleared}
    assert refused == REFUSED


TERMINAL_BENCH = "Terminal-Bench / 4.1 / max effort"


def test_every_row_gets_its_two_skills() -> None:
    """Fails if the scores are swapped, or an unknown skill is left out."""
    scores = _load().scores

    assert scores["openai/gpt-6-luna"] == RowScores(
        general=Skill(0.5, "measured"), code=Skill(0.25, "measured", TERMINAL_BENCH)
    )
    assert scores["openai/gpt-5-mini"] == RowScores(
        general=Skill(None, "none"), code=Skill(None, "none")
    )


def test_without_a_rule_every_skill_is_unknown() -> None:
    """Fails if some skill is still given when the rule file cannot be read."""
    loaded = load_rows(
        sample_catalogue(),
        _policy(),
        sample_scores(),
        None,
        KEYS,
        strict=False,
        redirects=lambda host, environ: (),
        obstacles=lambda host, environ: (),
    )

    assert "openai/gpt-6-sol" in loaded.scores
    assert set(loaded.scores.values()) == {RowScores(UNKNOWN, UNKNOWN)}


def test_a_refused_row_still_scores_its_twin() -> None:
    """Fails if rows are scored only after the policy has removed some."""
    sol = sample_catalogue().entries["openai/gpt-6-sol"]
    loaded = _load(catalogue=_with_latest_twin(sol), policy=_policy(gpt_6_sol=False))

    assert "openai/gpt-6-sol" not in loaded.catalogue.entries
    assert loaded.scores["openai/sol-latest"].code == Skill(
        0.875, "measured", TERMINAL_BENCH
    )


def test_a_row_that_is_not_a_chat_model_scores_nothing() -> None:
    """Fails if embedding and similar rows are passed to the scoring."""
    sol = sample_catalogue().entries["openai/gpt-6-sol"]
    loaded = _load(catalogue=_with_latest_twin(replace(sol, type="embedding")))

    assert loaded.scores["openai/sol-latest"].code == Skill(None, "none")


@pytest.mark.parametrize("named", [{"openai/gpt-4o"}, {"gpt-4o"}, "gpt-4o"])
def test_a_named_deprecated_row_is_kept(named: str | set[str]) -> None:
    """Fails if a name or a bare id is not found, or one string is read as letters."""
    entries = _load(named=named).catalogue.entries

    assert set(entries) == CLEARED | {"openai/gpt-4o"}


def test_all_deprecated_rows_can_be_kept() -> None:
    """Fails if the command line cannot see a deprecated row, or gets it unscored."""
    loaded = _load(keep_deprecated=True)

    assert set(loaded.catalogue.entries) == CLEARED | {"openai/gpt-4o"}
    assert set(loaded.scores) == CLEARED | {"openai/gpt-4o"}


def test_all_hosts_can_be_kept_without_credentials() -> None:
    """Fails if `all_hosts` still asks for credentials, or drops the other hosts."""
    loaded = _load({}, strict=False, all_hosts=True)

    assert set(loaded.catalogue.hosts) == {"openai", "anthropic", "mistral", "mirror"}
    assert "mirror/mystery-1" in loaded.catalogue.entries


def test_no_host_is_kept_without_credentials() -> None:
    """Fails if a host with no key is in use by default."""
    loaded = _load({})

    assert (loaded.catalogue.hosts, loaded.catalogue.entries) == ({}, {})


def test_only_the_named_hosts_are_used() -> None:
    """Fails if `hosts` is ignored, or a host outside the main ones can't be named."""
    environ = {**KEYS, "MIRROR_API_KEY": "k"}

    assert set(_load(environ).catalogue.hosts) == {"openai", "mistral"}
    assert set(_load(environ, hosts=["mirror"]).catalogue.hosts) == {"mirror"}


def _with_xai() -> tuple[Catalogue, ClearedPolicy]:
    """Return the sample with a cleared model on xAI, a host with no known address."""
    host = HostInfo(id="xai", name="xAI", env=("XAI_API_KEY",))
    row = CatalogueEntry(
        host="xai", model_id="grok-x", display_name="Grok X", lab="xai"
    )
    policy = _policy()
    cleared = replace(
        policy,
        cleared_hosts=policy.cleared_hosts | {"xai"},
        cleared_labs=policy.cleared_labs | {"xai"},
    )
    return sample_catalogue().extended([host], [row]), cleared


def test_strict_mode_leaves_out_a_redirected_host_and_reports_it() -> None:
    """Fails if rows that would be sent elsewhere are kept, scored or not reported."""
    catalogue, policy = _with_xai()
    environ = {**KEYS, "XAI_API_KEY": "k"}
    assert "xai" in _load(environ, catalogue=catalogue, policy=policy).catalogue.hosts

    environ["XAI_API_BASE"] = "http://elsewhere"
    loaded = _load(environ, catalogue=catalogue, policy=policy)

    assert set(loaded.catalogue.hosts) == {"openai", "mistral"}
    assert set(loaded.catalogue.entries) == CLEARED
    assert set(loaded.verdicts) == set(loaded.scores) == CLEARED
    assert loaded.left_out == {"xai": ["XAI_API_BASE"]}
    assert loaded.redirected == {}


def test_strict_mode_names_the_hosts_of_which_no_row_is_cleared() -> None:
    """Fails if a host the policy empties is missed, or one it only thins is named.

    The sample's Mistral also serves models of uncleared labs.
    """
    catalogue, _ = _with_xai()
    environ = {**KEYS, "XAI_API_KEY": "k"}
    assert _load(environ, catalogue=catalogue).uncleared == ["xai"]
    assert _load(environ, catalogue=catalogue, strict=False).uncleared == []


def test_a_redirected_host_is_not_blamed_on_the_policy() -> None:
    """Fails if a cleared host left out for a variable also counts as uncleared."""
    catalogue, policy = _with_xai()
    environ = {**KEYS, "XAI_API_KEY": "k", "XAI_API_BASE": "http://elsewhere"}
    loaded = _load(environ, catalogue=catalogue, policy=policy)
    assert (list(loaded.left_out), loaded.uncleared) == (["xai"], [])


def test_strict_mode_keeps_a_host_whose_own_address_is_known() -> None:
    """Fails if a variable that strict mode overrules costs the use of the host."""
    loaded = _load({**KEYS, "OPENAI_BASE_URL": "http://elsewhere"})

    assert set(loaded.catalogue.entries) == CLEARED
    assert (loaded.left_out, loaded.redirected) == ({}, {})


def test_strict_mode_leaves_out_every_host_for_added_headers() -> None:
    """Fails if only redirects count, or an overruled address is given as the reason."""
    environ = {
        **KEYS,
        "OPENAI_BASE_URL": "http://elsewhere",
        "OPENAI_CUSTOM_HEADERS": "Authorization: x",
    }
    loaded = _load(environ)

    assert loaded.catalogue.hosts == {}
    assert loaded.left_out == {
        "mistral": ["OPENAI_CUSTOM_HEADERS"],
        "openai": ["OPENAI_CUSTOM_HEADERS"],
    }


def test_lenient_mode_keeps_a_redirected_host_and_reports_it() -> None:
    """Fails if the host is dropped, the caller cannot warn, or headers count too."""
    environ = {
        **KEYS,
        "OPENAI_BASE_URL": "http://elsewhere",
        "OPENAI_CUSTOM_HEADERS": "Authorization: x",
    }
    loaded = _load(environ, strict=False)

    assert "openai/gpt-6-sol" in loaded.catalogue.entries
    assert loaded.redirected == {"openai": ["OPENAI_BASE_URL"]}
    assert loaded.left_out == {}


def test_local_rows_are_added_with_unknown_skills() -> None:
    """Fails if a local server's rows are lost, or scored by their name."""
    host = HostInfo(id="local:box", name="box", env=(), is_local=True)
    row = CatalogueEntry(
        host="local:box",
        model_id="sol",
        display_name="GPT-6 Sol",
        lab="openai",
        is_local=True,
    )
    loaded = _load({}, strict=False, local=[(host, [row])])

    assert set(loaded.catalogue.entries) == {"local:box/sol"}
    assert loaded.scores["local:box/sol"] == RowScores(
        general=Skill(None, "none"), code=Skill(None, "none")
    )


def test_an_override_of_a_row_left_out_is_not_a_conflict() -> None:
    """Fails if the override of a deprecated row is reported as naming no model."""
    assert set(_load(policy=_policy(gpt_4o=True)).catalogue.entries) == CLEARED


def test_a_misspelt_override_is_a_conflict() -> None:
    """Fails if removing the overrides of rows left out also hides a spelling error."""
    with pytest.raises(PolicyConflictError, match="openai/gpt-6-soll"):
        _load(policy=_policy(gpt_6_soll=False))


@pytest.mark.parametrize(
    ("chosen", "environ", "local_only", "mode"),
    [
        (None, {}, False, "auto"),
        (None, {"EMMYKIT_LLM_REFRESH": "never"}, False, "never"),
        ("auto", {"EMMYKIT_LLM_REFRESH": "never"}, False, "auto"),
        ("auto", {}, True, "never"),
    ],
    ids=["default", "environment", "setting wins", "local only"],
)
def test_refresh_mode(
    chosen: str | None, environ: dict[str, str], local_only: bool, mode: str
) -> None:
    """Fails if the precedence is wrong, or a download is tried for nothing."""
    assert refresh_mode(chosen, environ, local_only=local_only) == mode
