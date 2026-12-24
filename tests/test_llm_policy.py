"""Tests for the cleared policy of emmykit.llm."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

from emmykit.llm.catalogue import Catalogue, CatalogueEntry
from emmykit.llm.policy import (
    DEFAULT_POLICY_PATH,
    POLICY_ENV,
    ClearedPolicy,
    NotClearedError,
    PolicyConflictError,
    PolicyError,
    apply_policy,
    judge,
    load_policy,
    unclassified_labs,
)
from tests._llm_samples import sample_catalogue

POLICY = load_policy(environ={})


def _policy(**changes: object) -> ClearedPolicy:
    """Build a small policy, with some fields changed."""
    fields: dict[str, object] = {
        "cleared_hosts": frozenset({"openai", "local"}),
        "cleared_labs": frozenset({"openai", "meta"}),
        "denied_labs": frozenset({"deepseek"}),
        "denied_name_patterns": ("deepseek",),
        "overrides": {},
        "source": "hand-built",
    }
    fields.update(changes)
    return ClearedPolicy(**fields)  # type: ignore[arg-type]


def _catalogue(*rows: CatalogueEntry) -> Catalogue:
    """A catalogue holding only the given rows."""
    return Catalogue(hosts={}, entries={r.name: r for r in rows}, family_labs={})


def _write(tmp_path: Path, text: str) -> Path:
    """Write a user policy file."""
    path = tmp_path / "policy.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_packaged_policy_clears_exactly_the_expected_sample_rows() -> None:
    """Fails if a row of another lab on an allowed host is cleared."""
    cat = sample_catalogue().restrict(["openai", "anthropic", "mistral"])
    cleared = {n for n, e in cat.entries.items() if judge(e, POLICY).cleared}
    assert cleared == {
        "openai/gpt-6-sol",
        "openai/gpt-6-luna",
        "openai/gpt-5-mini",
        "openai/gpt-4o",
        "openai/gpt-free",
        "anthropic/claude-sonnet-5-6",
        "anthropic/claude-haiku-5-5",
        "mistral/mistral-large-4",
        "mistral/mistral-small-2603",
    }


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("mirror/claude-sonnet-5-6", "host not cleared"),
        ("mistral/deepseek-v4-1-flash-1017", "lab denied"),
        ("mistral/zai-glm-5-4", "lab denied"),
        ("openai/text-embedding-3-small", "lab unknown"),
    ],
)
def test_each_refusal_says_why(name: str, reason: str) -> None:
    """Fails if the rules run out of order or two refusals share a reason."""
    verdict = judge(sample_catalogue().resolve(name), POLICY)
    assert (verdict.cleared, verdict.reason, verdict.conflict) == (False, reason, None)


def test_a_cleared_row_says_so() -> None:
    """Fails if a passing row carries another reason or a stray conflict."""
    verdict = judge(sample_catalogue().resolve("openai/gpt-6-sol"), POLICY)
    assert (verdict.cleared, verdict.reason, verdict.conflict) == (
        True,
        "cleared",
        None,
    )


def test_a_lab_on_neither_list_is_not_cleared() -> None:
    """Fails if the lab check is a denylist instead of an allowlist."""
    entry = CatalogueEntry(host="openai", model_id="x-1", display_name="X", lab="xai")
    verdict = judge(entry, POLICY)
    assert (verdict.cleared, verdict.reason) == (False, "lab not cleared")


def test_an_empty_canonical_and_unknown_lab_is_not_cleared() -> None:
    """Fails if pattern matching crashes on None/empty fields or guesses a lab."""
    entry = CatalogueEntry(
        host="openai",
        model_id="x-1",
        display_name="X",
        family=None,
        canonical="",
        lab=None,
    )
    verdict = judge(entry, POLICY)
    assert (verdict.cleared, verdict.reason, verdict.conflict) == (
        False,
        "lab unknown",
        None,
    )


def test_an_allowlisted_lab_with_a_denied_name_is_a_conflict() -> None:
    """Fails if a re-hosted model mislabelled with the host's lab slips through."""
    entry = CatalogueEntry(
        host="mistral",
        model_id="deepseek-v9",
        display_name="DeepSeek V9",
        lab="mistral",
    )
    verdict = judge(entry, POLICY)
    assert (verdict.cleared, verdict.reason) == (False, "denied name pattern")
    assert verdict.conflict is not None
    assert "mistral/deepseek-v9" in verdict.conflict
    assert "'deepseek'" in verdict.conflict


@pytest.mark.parametrize("field", ["model_id", "display_name", "family", "canonical"])
def test_a_pattern_is_looked_for_in_every_identifying_field(field: str) -> None:
    """Fails if one of the four fields is not searched."""
    values = {"model_id": "m", "display_name": "M", "family": "f", "canonical": "a/b"}
    values[field] = "DeepSeek-V9"
    entry = CatalogueEntry(host="openai", lab="openai", **values)  # type: ignore[arg-type]
    assert judge(entry, POLICY).reason == "denied name pattern"


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("zai-glm-5-4", True),
        ("GLM-5.4", True),
        ("org/glm", True),
        ("x_glm", True),
        ("anglmo-1", False),
        ("4glm", False),
        ("yi-large", True),
        ("ray-yi", False),
    ],
)
def test_a_pattern_matches_only_at_the_start_of_a_token(text: str, hit: bool) -> None:
    """Fails if matching is a bare substring test or is case-sensitive."""
    entry = CatalogueEntry(host="openai", model_id=text, display_name="m", lab="openai")
    assert judge(entry, POLICY).cleared is not hit


def test_capitals_in_the_denied_lists_still_deny(tmp_path: Path) -> None:
    """Fails open if "Qwen" or "DeepSeek" typed by hand never matches anything."""
    path = _write(
        tmp_path,
        'cleared_hosts = ["openai"]\ncleared_labs = ["openai"]\n'
        'denied_labs = ["DeepSeek"]\ndenied_name_patterns = ["Qwen"]\n'
        '[overrides]\n"openai/m" = true\n',
    )
    policy = load_policy(path)
    by_name = CatalogueEntry(
        host="openai", model_id="qwen-4", display_name="m", lab="openai"
    )
    by_lab = CatalogueEntry(
        host="openai", model_id="m", display_name="m", lab="deepseek"
    )
    assert judge(by_name, policy).reason == "denied name pattern"
    assert judge(by_lab, policy).reason == "override conflicts with the denied list"


def test_strict_mode_drops_uncleared_rows(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if an uncleared row survives strict mode or the count is wrong."""
    source = sample_catalogue().restrict(["mistral"])
    with caplog.at_level(logging.INFO):
        cat, verdicts = apply_policy(source, POLICY, strict=True)
    assert set(cat.entries) == {
        "mistral/mistral-large-4",
        "mistral/mistral-small-2603",
    }
    assert set(verdicts) == set(source.entries)
    assert not verdicts["mistral/zai-glm-5-4"].cleared
    assert "2 uncleared model(s) left out by the cleared policy" in caplog.text


def test_strict_mode_logs_a_count_of_zero(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if the line is only logged when something was dropped."""
    source = sample_catalogue().restrict(["anthropic"])
    with caplog.at_level(logging.INFO):
        apply_policy(source, POLICY, strict=True)
    assert "0 uncleared model(s) left out by the cleared policy" in caplog.text


def test_applying_a_policy_changes_only_the_entries_of_a_copy() -> None:
    """Fails if the input is filtered in place or other fields are lost."""
    source = sample_catalogue()
    before = dict(source.entries)
    result, _ = apply_policy(source, POLICY, strict=True)
    assert dict(source.entries) == before
    assert len(result.entries) == 9
    assert (result.hosts, result.family_labs, result.fetched_at, result.layer) == (
        source.hosts,
        source.family_labs,
        source.fetched_at,
        source.layer,
    )


def _conflicting() -> Catalogue:
    """Two conflicting rows and one clean one."""
    return _catalogue(
        CatalogueEntry(
            host="openai", model_id="deepseek-a", display_name="A", lab="openai"
        ),
        CatalogueEntry(
            host="openai", model_id="deepseek-b", display_name="B", lab="openai"
        ),
        CatalogueEntry(host="openai", model_id="clean", display_name="C", lab="openai"),
    )


def test_strict_mode_raises_on_a_conflict_and_names_every_row() -> None:
    """Fails if a conflict is silently dropped or only the first is reported."""
    policy = _policy()
    with pytest.raises(PolicyConflictError) as caught:
        apply_policy(_conflicting(), policy, strict=True)
    message = str(caught.value)
    for name in ("openai/deepseek-a", "openai/deepseek-b"):
        conflict = judge(_conflicting().entries[name], policy).conflict
        assert conflict is not None
        assert conflict in message
    assert "hand-built" in message
    assert "openai/clean" not in message


def test_lenient_mode_keeps_every_row_and_warns_once_per_conflict(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if lenient mode drops rows, raises, or repeats or omits a warning."""
    with caplog.at_level(logging.INFO):
        cat, verdicts = apply_policy(_conflicting(), _policy(), strict=False)
    assert set(cat.entries) == {
        "openai/deepseek-a",
        "openai/deepseek-b",
        "openai/clean",
    }
    assert not verdicts["openai/deepseek-a"].cleared
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert "openai/deepseek-a" in warnings[0]
    assert "openai/deepseek-b" in warnings[1]


def test_an_override_can_clear_and_unclear() -> None:
    """Fails if overrides are ignored in either direction."""
    policy = _policy(overrides={"mirror/mystery-1": True, "openai/gpt-6-sol": False})
    cat = sample_catalogue()
    up = judge(cat.resolve("mirror/mystery-1"), policy)
    down = judge(cat.resolve("openai/gpt-6-sol"), policy)
    assert (up.cleared, up.reason, up.conflict) == (True, "override", None)
    assert (down.cleared, down.reason, down.conflict) == (False, "override", None)


@pytest.mark.parametrize(
    ("model_id", "lab"), [("plain", "deepseek"), ("deepseek-a", "openai")]
)
def test_an_override_cannot_clear_a_denied_row(model_id: str, lab: str) -> None:
    """Fails if an override beats the denied labs or the denied patterns."""
    entry = CatalogueEntry(host="openai", model_id=model_id, display_name="m", lab=lab)
    verdict = judge(entry, _policy(overrides={entry.name: True}))
    assert (verdict.cleared, verdict.reason) == (
        False,
        "override conflicts with the denied list",
    )
    assert verdict.conflict is not None
    assert entry.name in verdict.conflict


def test_an_override_of_false_settles_a_conflict() -> None:
    """Fails if a person cannot resolve a conflict by refusing the row."""
    policy = _policy(overrides={"openai/deepseek-a": False})
    verdict = judge(_conflicting().entries["openai/deepseek-a"], policy)
    assert (verdict.cleared, verdict.reason, verdict.conflict) == (
        False,
        "override",
        None,
    )


def test_a_local_row_needs_a_declared_allowlisted_lab() -> None:
    """Fails if local rows are cleared by default, or never match "local"."""

    def cleared(lab: str | None) -> bool:
        entry = CatalogueEntry(
            host="local:llamacpp",
            model_id="m",
            display_name="m",
            is_local=True,
            lab=lab,
        )
        return judge(entry, POLICY).cleared

    assert (cleared("meta"), cleared(None), cleared("deepseek")) == (True, False, False)


def test_a_host_named_like_a_local_one_is_not_local() -> None:
    """Fails if locality is parsed from the host id rather than is_local."""
    entry = CatalogueEntry(
        host="local:remote", model_id="m", display_name="m", lab="meta"
    )
    assert judge(entry, POLICY).reason == "host not cleared"


def test_the_packaged_file_is_the_default_and_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if another file is the default or the source is not reported."""
    with caplog.at_level(logging.INFO):
        policy = load_policy(environ={POLICY_ENV: ""})
    assert policy.source == str(DEFAULT_POLICY_PATH)
    assert str(DEFAULT_POLICY_PATH) in caplog.text


def test_a_user_file_replaces_the_packaged_policy(tmp_path: Path) -> None:
    """Fails if the user file is merged with the packaged one."""
    path = _write(tmp_path, 'cleared_labs = ["xai"]\n')
    policy = load_policy(path)
    assert policy == ClearedPolicy(
        cleared_hosts=frozenset(),
        cleared_labs=frozenset({"xai"}),
        denied_labs=frozenset(),
        denied_name_patterns=(),
        overrides={},
        source=str(path),
    )
    assert not judge(sample_catalogue().resolve("openai/gpt-6-sol"), policy).cleared


def test_the_environment_variable_selects_the_file(tmp_path: Path) -> None:
    """Fails if EMMYKIT_LLM_POLICY is ignored."""
    path = _write(tmp_path, 'cleared_labs = ["xai"]\n')
    policy = load_policy(environ={POLICY_ENV: str(path)})
    assert (policy.source, policy.cleared_labs) == (str(path), frozenset({"xai"}))


def test_an_explicit_path_beats_the_environment_variable(tmp_path: Path) -> None:
    """Fails if the environment overrides what the caller asked for."""
    path = _write(tmp_path, 'cleared_labs = ["xai"]\n')
    policy = load_policy(path, environ={POLICY_ENV: str(tmp_path / "other.toml")})
    assert policy.source == str(path)


@pytest.mark.parametrize(
    "text",
    [
        "cleared_hosts = [",
        'cleared_hosts = ["a"]\nsurprise = 1',
        'cleared_hosts = "openai"',
        "cleared_labs = [1]",
        "overrides = [1]",
        '[overrides]\n"openai/m" = "false"',
        'cleared_labs = ["x"]\ndenied_labs = ["x"]',
        'cleared_labs = ["x"]\ndenied_labs = ["X"]',
    ],
    ids=[
        "malformed",
        "unknown-key",
        "wrong-type",
        "non-string-item",
        "overrides-not-a-table",
        "override-not-a-bool",
        "lab-in-both",
        "lab-in-both-by-case",
    ],
)
def test_a_bad_policy_file_is_an_error_naming_the_file(
    tmp_path: Path, text: str
) -> None:
    """Fails if a broken file is half-read or the error does not say which."""
    path = _write(tmp_path, text)
    with pytest.raises(PolicyError, match=re.escape(str(path))):
        load_policy(path)


@pytest.mark.parametrize("content", [None, b"\xff\xfe"], ids=["missing", "not-utf8"])
def test_an_unreadable_policy_file_is_an_error(
    tmp_path: Path, content: bytes | None
) -> None:
    """Fails if an unreadable file falls back to the packaged policy."""
    path = tmp_path / "policy.toml"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(PolicyError, match=re.escape(str(path))):
        load_policy(environ={POLICY_ENV: str(path)})


def test_the_specific_errors_are_policy_errors() -> None:
    """Fails if catching PolicyError misses a conflict or a refusal."""
    assert issubclass(PolicyConflictError, PolicyError)
    assert issubclass(NotClearedError, PolicyError)
    assert issubclass(PolicyError, RuntimeError)


def test_unclassified_labs_lists_labs_on_neither_list() -> None:
    """Fails if listed or unknown labs are reported, or new ones are not."""
    cat = sample_catalogue()
    assert unclassified_labs(cat, POLICY) == []
    extra = [
        CatalogueEntry(host="openai", model_id=lab, display_name=lab, lab=lab)
        for lab in ("xai", "cohere")
    ]
    assert unclassified_labs(cat.extended([], extra), POLICY) == ["cohere", "xai"]


def test_strict_mode_logs_the_count_even_when_it_raises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if a conflict hides how many rows were left out."""
    with caplog.at_level(logging.INFO), pytest.raises(PolicyConflictError):
        apply_policy(_conflicting(), _policy(), strict=True)
    assert "2 uncleared model(s) left out by the cleared policy" in caplog.text
