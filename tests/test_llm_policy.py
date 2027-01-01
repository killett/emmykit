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
    policy_file,
    unclassified_labs,
    unknown_override_hosts,
    unmatched_overrides,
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


@pytest.mark.parametrize(
    ("host", "model_id", "lab", "verdict"),
    [
        ("google", "gemini-x", "google", (True, "cleared")),
        ("google-vertex", "gemini-x", "google", (False, "host not cleared")),
        ("openrouter", "google/gemini-x", "google", (False, "host not cleared")),
        ("google", "deepseek-x", "deepseek", (False, "lab denied")),
        ("google", "model-x", "acme", (False, "lab not cleared")),
    ],
)
def test_packaged_policy_clears_googles_own_api_and_nothing_beside_it(
    host: str, model_id: str, lab: str, verdict: tuple[bool, str]
) -> None:
    """Fails if Google is refused, or if clearing it opens another way to its models.

    The owner cleared Google's own API on 2027-01-01, not Vertex AI or a reseller.
    """
    row = CatalogueEntry(host=host, model_id=model_id, display_name=model_id, lab=lab)
    judged = judge(row, POLICY)
    assert (judged.cleared, judged.reason) == verdict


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
        policy = load_policy(environ={})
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


def _openai_row(model_id: str, lab: str = "openai") -> CatalogueEntry:
    """A remote row on the openai host."""
    return CatalogueEntry(host="openai", model_id=model_id, display_name="m", lab=lab)


def _local_row() -> CatalogueEntry:
    """A local row with a cleared lab."""
    return CatalogueEntry(
        host="local:llamacpp",
        model_id="m",
        display_name="m",
        is_local=True,
        lab="meta",
    )


@pytest.mark.parametrize("key", ["gpt-6-sol", "/m", "openai/", "", "local/m"])
def test_a_malformed_override_key_is_rejected(tmp_path: Path, key: str) -> None:
    """Fails if a key that can never match a row is accepted in silence."""
    path = _write(tmp_path, f'[overrides]\n"{key}" = false\n')
    with pytest.raises(PolicyError) as caught:
        load_policy(path)
    assert str(path) in str(caught.value)
    assert repr(key) in str(caught.value)


def test_the_local_override_error_gives_the_right_form(tmp_path: Path) -> None:
    """Fails if the message does not say how to name a local row."""
    path = _write(tmp_path, '[overrides]\n"local/m" = false\n')
    with pytest.raises(PolicyError, match="local:<endpoint name>/<served id>"):
        load_policy(path)


def test_a_model_id_containing_a_slash_is_a_valid_override(tmp_path: Path) -> None:
    """Fails if the key is split at any slash but the first."""
    path = _write(tmp_path, '[overrides]\n"local:vllm/meta/llama" = false\n')
    assert load_policy(path).overrides == {"local:vllm/meta/llama": False}


def test_unmatched_overrides_are_only_those_on_hosts_with_rows() -> None:
    """Fails if a typo is missed, or a real row or an absent host is reported."""
    policy = _policy(
        overrides={
            "openai/GPT-6-sol": False,
            "openai/absent": True,
            "openai/gpt-6-sol": False,
            "mistral/anything": False,
            "local:llamacpp/n": False,
        }
    )
    cat = _catalogue(_openai_row("gpt-6-sol"), _local_row())
    assert unmatched_overrides(cat, policy) == [
        "local:llamacpp/n",
        "openai/GPT-6-sol",
        "openai/absent",
    ]


def test_strict_mode_raises_on_an_unmatched_override_with_other_conflicts() -> None:
    """Fails if a mistyped refusal lets the model through in silence."""
    policy = _policy(overrides={"openai/GPT-6-sol": False})
    cat = _catalogue(_openai_row("gpt-6-sol"), _openai_row("deepseek-a"))
    with pytest.raises(PolicyConflictError) as caught:
        apply_policy(cat, policy, strict=True)
    message = str(caught.value)
    assert (
        "openai/GPT-6-sol: names no model on host 'openai'; "
        "correct the spelling or remove it"
    ) in message
    assert "openai/deepseek-a" in message


def test_strict_mode_raises_on_an_unmatched_override_alone() -> None:
    """Fails if unmatched overrides only matter when something else conflicts."""
    policy = _policy(overrides={"openai/typo": False})
    with pytest.raises(PolicyConflictError, match="openai/typo"):
        apply_policy(_catalogue(_openai_row("m")), policy, strict=True)


def test_lenient_mode_warns_once_per_unmatched_override(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if lenient mode is silent about a typo, repeats it, or raises."""
    policy = _policy(overrides={"openai/a": False, "openai/b": True})
    with caplog.at_level(logging.WARNING):
        cat, _ = apply_policy(_catalogue(_openai_row("m")), policy, strict=False)
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 2
    assert "openai/a: names no model on host 'openai'" in warnings[0]
    assert "openai/b: names no model on host 'openai'" in warnings[1]
    assert set(cat.entries) == {"openai/m"}


@pytest.mark.parametrize(
    ("text", "key", "item"),
    [
        ('denied_name_patterns = ["qwen "]', "denied_name_patterns", "qwen "),
        ('denied_labs = [" meta"]', "denied_labs", " meta"),
        ('cleared_labs = [""]', "cleared_labs", ""),
        ('denied_name_patterns = [""]', "denied_name_patterns", ""),
        ('cleared_hosts = ["openai\\t"]', "cleared_hosts", "openai\t"),
    ],
)
def test_an_empty_or_padded_item_is_rejected(
    tmp_path: Path, text: str, key: str, item: str
) -> None:
    """Fails if a stray space silently disables an entry."""
    path = _write(tmp_path, text)
    with pytest.raises(PolicyError) as caught:
        load_policy(path)
    message = str(caught.value)
    assert str(path) in message
    assert key in message
    assert repr(item) in message


def test_a_remote_host_called_local_is_not_cleared() -> None:
    """Fails if the "local" token clears a server that is not local."""
    entry = CatalogueEntry(host="local", model_id="m", display_name="m", lab="meta")
    assert judge(entry, POLICY).reason == "host not cleared"


@pytest.mark.parametrize(
    "model_id",
    ["yi\u2011large", "yi\u2013large", "\uff51wen-3"],
    ids=["non-breaking-hyphen", "en-dash", "fullwidth-q"],
)
def test_look_alike_characters_do_not_evade_a_pattern(model_id: str) -> None:
    """Fails if Unicode variants of a denied name are matched literally."""
    assert judge(_openai_row(model_id), POLICY).reason == "denied name pattern"


def test_denied_entries_are_normalized_when_loaded(tmp_path: Path) -> None:
    """Fails if a look-alike typed into the policy file never matches."""
    path = _write(
        tmp_path,
        'denied_labs = ["01\u2011AI"]\ndenied_name_patterns = ["\uff31wen"]\n',
    )
    policy = load_policy(path)
    assert (policy.denied_labs, policy.denied_name_patterns) == (
        frozenset({"01-ai"}),
        ("qwen",),
    )


def test_a_lab_in_both_lists_by_look_alike_is_an_error(tmp_path: Path) -> None:
    """Fails if the both-lists check compares unnormalized text."""
    path = _write(tmp_path, 'cleared_labs = ["01-ai"]\ndenied_labs = ["01\u2011ai"]\n')
    with pytest.raises(PolicyError, match="both cleared and denied"):
        load_policy(path)


@pytest.mark.parametrize("value", ["", "   "])
def test_a_blank_environment_variable_is_an_error(value: str) -> None:
    """Fails if an unexpanded shell variable silently selects the packaged file."""
    with pytest.raises(PolicyError, match="EMMYKIT_LLM_POLICY is set but empty"):
        load_policy(environ={POLICY_ENV: value})


def test_overrides_for_unknown_hosts_are_listed_sorted() -> None:
    """Fails if case is ignored, a known host is listed, or a value decides.

    Local endpoints differ from program to program, so a `local:` key says
    nothing and must not be listed; a mistyped "Local:" is not one.
    """
    policy = _policy(
        overrides={
            "openai/gpt-6-sol": False,
            "opnai/gpt-6-sol": True,
            "Openai/gpt-6-sol": False,
            "local:llamacpp/org/model": True,
            "Local:llamacpp/org/model": False,
        }
    )
    assert unknown_override_hosts(policy, ["openai"]) == [
        "Local:llamacpp/org/model",
        "Openai/gpt-6-sol",
        "opnai/gpt-6-sol",
    ]


def test_a_single_known_host_string_is_one_host() -> None:
    """Fails if a string is searched, so "openai" also makes a host "ai" known."""
    policy = _policy(overrides={"ai/m": False, "openai/m": False})
    assert unknown_override_hosts(policy, "openai") == ["ai/m"]


@pytest.mark.parametrize(
    ("path", "environ", "expected"),
    [
        (Path("arg.toml"), {POLICY_ENV: "env.toml"}, Path("arg.toml")),
        (Path("arg.toml"), {POLICY_ENV: ""}, Path("arg.toml")),
        (None, {POLICY_ENV: "env.toml"}, Path("env.toml")),
        (None, {}, DEFAULT_POLICY_PATH),
    ],
)
def test_policy_file_names_the_file_in_force(
    path: Path | None, environ: dict[str, str], expected: Path
) -> None:
    """Fails if the order is not argument, then variable, then packaged file."""
    assert policy_file(path, environ=environ) == expected


def test_policy_file_refuses_a_blank_variable() -> None:
    """Fails if a set-but-empty variable quietly means the packaged policy."""
    with pytest.raises(PolicyError, match=f"{POLICY_ENV} is set but empty"):
        policy_file(environ={POLICY_ENV: " "})


def _mistral_row(model_id: str, display_name: str = "m") -> CatalogueEntry:
    """A row whose host and lab are cleared, so only its names can refuse it."""
    return CatalogueEntry(
        host="mistral", model_id=model_id, display_name=display_name, lab="mistral"
    )


@pytest.mark.parametrize(
    "model_id",
    ["yi_34b", "yi\u2212large", "YI_LARGE"],
    ids=["underscore", "minus-sign", "capitals-underscore"],
)
def test_separator_style_does_not_evade_a_pattern(model_id: str) -> None:
    """Fails if an underscore or a minus sign is not read as the dash in "yi-"."""
    verdict = judge(_mistral_row(model_id), POLICY)
    assert (verdict.cleared, verdict.reason) == (False, "denied name pattern")


@pytest.mark.parametrize("display_name", ["Yi 34B", "Yi\t34B"], ids=["space", "tab"])
def test_whitespace_does_not_evade_a_pattern(display_name: str) -> None:
    """Fails if only the space, or no whitespace at all, is folded to a dash."""
    verdict = judge(_mistral_row("m1", display_name), POLICY)
    assert (verdict.cleared, verdict.reason) == (False, "denied name pattern")


@pytest.mark.parametrize(
    ("model_id", "display_name"),
    [
        ("mistral-large-4", "m"),
        ("skimi-1", "m"),
        ("modernier-2", "m"),
        ("tongyi_x", "m"),
        ("m2", "Sky Imager 2"),
    ],
)
def test_a_pattern_inside_a_token_does_not_refuse(
    model_id: str, display_name: str
) -> None:
    """Fails if folding joins tokens or a pattern matches inside or across one."""
    assert judge(_mistral_row(model_id, display_name), POLICY).cleared


@pytest.mark.parametrize("lab", ["alibaba_cloud", "alibaba cloud"])
def test_separator_style_does_not_evade_a_denied_lab(lab: str) -> None:
    """Fails if names are folded but labs are compared with their separators."""
    policy = _policy(
        cleared_labs=frozenset({"alibaba_cloud", "alibaba cloud"}),
        denied_labs=frozenset({"alibaba-cloud"}),
    )
    verdict = judge(_openai_row("m", lab), policy)
    assert (verdict.cleared, verdict.reason) == (False, "lab denied")


@pytest.mark.parametrize(
    "model_id",
    [
        "chatglm3-6b",
        "codeqwen-1.5-7b",
        "qwq-32b",
        "kimi-k2",
        "hunyuan-large",
        "ernie-4.5-turbo",
    ],
)
def test_the_packaged_patterns_refuse_further_model_families(model_id: str) -> None:
    """Fails if a family that "glm" or "qwen" cannot reach has no pattern."""
    verdict = judge(_mistral_row(model_id), POLICY)
    assert (verdict.cleared, verdict.reason) == (False, "denied name pattern")


def test_the_packaged_denied_name_patterns_are_exactly_these() -> None:
    """Fails if a pattern is dropped from, added to or moved in the data file."""
    assert POLICY.denied_name_patterns == (
        "deepseek",
        "qwen",
        "baichuan",
        "glm",
        "minimax",
        "moonshot",
        "yi-",
        "stepfun",
        "abab",
        "chatglm",
        "codeqwen",
        "qwq",
        "kimi",
        "hunyuan",
        "ernie",
    )


def test_an_override_of_true_clears_an_unlisted_host_and_lab() -> None:
    """Fails if a true override still has to pass the lab allowlist.

    The lab here is known but unlisted, unlike the unknown lab of the row in
    ``test_an_override_can_clear_and_unclear``.
    """
    entry = CatalogueEntry(host="mirror", model_id="m", display_name="m", lab="xai")
    verdict = judge(entry, _policy(overrides={"mirror/m": True}))
    assert (verdict.cleared, verdict.reason, verdict.conflict) == (
        True,
        "override",
        None,
    )
