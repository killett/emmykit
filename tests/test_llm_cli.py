"""Tests for the command line, ``python -m emmykit.llm``."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from emmykit.llm import LLMConfig
from emmykit.llm import __main__ as cli
from emmykit.llm.__main__ import main
from emmykit.llm.catalogue import Catalogue, HostInfo
from emmykit.llm.models_dev import CatalogueDataError, parse_catalogue_file
from emmykit.llm.refresh import (
    CACHE_FILENAME,
    SNAPSHOT_HOSTS,
    SNAPSHOT_PATH,
    FetchResult,
)
from tests._llm_samples import FETCHED, models_dev_sample, sample_catalogue

ENV = {"OPENAI_API_KEY": "k", "MISTRAL_API_KEY": "k"}
OPENAI_ONLY = {"OPENAI_API_KEY": "k"}
NOW = FETCHED + timedelta(hours=1)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the developer's own settings and cache out of every test."""
    monkeypatch.delenv("EMMYKIT_LLM_POLICY", raising=False)
    monkeypatch.delenv("EMMYKIT_LLM_REFRESH", raising=False)
    monkeypatch.setenv("EMMYKIT_LLM_CACHE_DIR", str(tmp_path / "default-cache"))


def _no_fetch(url: str, etag: str | None, timeout: float) -> FetchResult:
    """A download that must not happen."""
    raise AssertionError(f"unexpected request for {url}")


def _failing_fetch(url: str, etag: str | None, timeout: float) -> FetchResult:
    """A download from a server that cannot be reached."""
    raise OSError("server unreachable")


def _sample_fetch(url: str, etag: str | None, timeout: float) -> FetchResult:
    """A download that returns the sample data."""
    return FetchResult(200, json.dumps(models_dev_sample()).encode(), "tag")


def _snapshot_fetch(url: str, etag: str | None, timeout: float) -> FetchResult:
    """A download that has every host a snapshot needs."""
    data = models_dev_sample()
    for host_id in SNAPSHOT_HOSTS:
        if host_id not in data:
            data[host_id] = {**data["openai"], "id": host_id}
    return FetchResult(200, json.dumps(data).encode(), "tag")


def _policy_file(tmp_path: Path, overrides: str) -> Path:
    """Write a policy that clears OpenAI and adds the given override lines."""
    path = tmp_path / "policy.toml"
    path.write_text(
        'cleared_hosts = ["openai"]\ncleared_labs = ["openai"]\n'
        f"[overrides]\n{overrides}\n"
    )
    return path


def _with_row(model_id: str, **changes: Any) -> Catalogue:
    """The sample with one more OpenAI row, copied from ``gpt-6-sol``."""
    catalogue = sample_catalogue()
    row = replace(catalogue.entries["openai/gpt-6-sol"], model_id=model_id)
    return catalogue.extended([], [replace(row, **changes)])


OPENAI_CHECKED = "checked: 5 models on openai\n"
NOTHING_CHECKED = "nothing checked: no main host has credentials; use --all-hosts"


def test_show_lists_each_candidate_with_lab_cleared_flag_and_prices(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a column is wrong, inactive hosts show, or the footer is lost."""
    code = main(
        ["show", "--no-strict"], catalogue=sample_catalogue(), environ=ENV, now=NOW
    )

    assert code == 0
    out = capsys.readouterr().out
    assert re.search(
        r"^openai/gpt-6-sol\s+openai\s+yes\s+5\.00\s+20\.00\s+1000000\s+64000"
        r"\s+2026-06-01$",
        out,
        re.MULTILINE,
    )
    assert re.search(r"^mistral/zai-glm-5-4\s+zhipuai\s+no\s", out, re.MULTILINE)
    assert "anthropic/" not in out
    assert "catalogue: memory, fetched 2026-12-24\n" in out
    assert out.splitlines()[-1].startswith("policy: ")
    assert out.splitlines()[-1].endswith("cleared_policy.toml")


def test_show_sorts_chat_rows_marks_deprecated_and_aligns_columns(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if rows are unsorted or ragged, or embeddings are listed."""
    main(
        ["show", "--no-strict"],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    rows = capsys.readouterr().out.splitlines()[:-2]
    assert [re.split(r"\s{2,}", row)[0] for row in rows] == [
        "openai/gpt-4o (deprecated)",
        "openai/gpt-5-mini",
        "openai/gpt-6-luna",
        "openai/gpt-6-sol",
        "openai/gpt-free",
    ]
    assert len({row.index(" openai ") for row in rows}) == 1
    assert len({row.index("2026-06-01") for row in rows}) == 1


def test_show_prints_a_question_mark_for_every_unknown_value(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if an unknown is shown as None, 0 or an invented value."""
    catalogue = _with_row(
        "zz-unknown",
        lab=None,
        price_input=None,
        price_output=None,
        context=None,
        max_output=None,
        release_date=None,
    )

    main(["show", "--no-strict"], catalogue=catalogue, environ=OPENAI_ONLY, now=NOW)

    out = capsys.readouterr().out
    assert re.search(r"^openai/zz-unknown\s+\?\s+no(\s+\?){5}$", out, re.MULTILINE)


@pytest.mark.parametrize("prices", [(0.0, 0.0), (2e-6, 0.0), (0.0, 2e-6), (2e-6, None)])
def test_show_treats_a_zero_or_missing_price_as_unknown(
    prices: tuple[float, float | None], capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a model looks free, or half free, for lack of price data."""
    catalogue = _with_row("zz-zero", price_input=prices[0], price_output=prices[1])

    main(["show", "--no-strict"], catalogue=catalogue, environ=OPENAI_ONLY, now=NOW)

    out = capsys.readouterr().out
    assert re.search(r"^openai/zz-zero\s+openai\s+yes\s+\?\s+\?\s", out, re.MULTILINE)


def test_show_says_when_the_fetch_date_is_unknown(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a catalogue with no date crashes the footer."""
    catalogue = replace(sample_catalogue(), fetched_at=None)

    assert main(["show"], catalogue=catalogue, environ=ENV, now=NOW) == 0

    assert "catalogue: memory, fetched unknown\n" in capsys.readouterr().out


def test_show_strict_hides_uncleared_models(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if --strict is ignored and an uncleared model is listed."""
    code = main(
        ["show", "--strict"], catalogue=sample_catalogue(), environ=ENV, now=NOW
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "zai-glm-5-4" not in out
    assert "openai/gpt-6-sol" in out


@pytest.mark.parametrize("nasa", [True, False])
def test_show_is_strict_by_default_only_on_nasa_computers(
    nasa: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if the default strictness is fixed rather than IS_NASA_COMPUTER."""
    monkeypatch.setattr(cli, "IS_NASA_COMPUTER", nasa)

    main(["show"], catalogue=sample_catalogue(), environ=ENV, now=NOW)

    assert ("zai-glm-5-4" in capsys.readouterr().out) is not nasa


def test_show_strict_reports_a_policy_conflict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a conflict escapes as a traceback or exits 0."""
    policy = _policy_file(tmp_path, '"openai/GPT-6-sol" = false')

    code = main(
        ["show", "--strict", "--policy", str(policy)],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "openai/GPT-6-sol" in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("argv", [["show", "--strict"], ["check"]])
def test_override_for_a_non_chat_row_is_not_a_problem(
    argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if dropping non-chat rows makes their override look misspelt."""
    policy = _policy_file(tmp_path, '"openai/text-embedding-3-small" = false')

    code = main(
        [*argv, "--policy", str(policy)],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 0, capsys.readouterr()


def test_show_all_hosts_ignores_credentials(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if --all-hosts still filters by credentials."""
    code = main(
        ["show", "--no-strict", "--all-hosts"],
        catalogue=sample_catalogue(),
        environ={},
        now=NOW,
    )

    assert code == 0
    assert "anthropic/claude-sonnet-5-6" in capsys.readouterr().out


def test_show_leaves_out_a_host_that_llms_would_not_use_by_default(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if show and LLMs disagree about which hosts are active."""
    environ = {**OPENAI_ONLY, "MIRROR_API_KEY": "k"}
    argv = ["show", "--no-strict"]

    assert main(argv, catalogue=sample_catalogue(), environ=environ, now=NOW) == 0

    out = capsys.readouterr().out
    assert "openai/gpt-6-sol" in out
    assert "mirror/" not in out


def test_show_help_says_only_remote_hosts_are_shown(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a user could think local endpoints are missing by mistake."""
    with pytest.raises(SystemExit):
        main(["show", "--help"])

    assert "remote hosts only" in " ".join(capsys.readouterr().out.split())


def test_check_is_ok_when_every_lab_is_classified(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if check reports a problem where there is none."""
    code = main(["check"], catalogue=sample_catalogue(), environ=OPENAI_ONLY, now=NOW)

    assert code == 0
    assert capsys.readouterr().out == OPENAI_CHECKED + "ok\n"


def test_check_fails_and_names_an_unclassified_lab(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a lab on neither list goes unreported."""
    catalogue = _with_row("grok-5", lab="xai")

    code = main(["check"], catalogue=catalogue, environ=OPENAI_ONLY, now=NOW)

    assert code == 1
    assert capsys.readouterr().out == (
        "checked: 6 models on openai\nunclassified lab: xai\n"
    )


def test_check_all_hosts_looks_beyond_the_active_hosts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if check --all-hosts still filters by credentials."""
    catalogue = sample_catalogue()
    row = replace(catalogue.entries["mistral/mistral-large-4"], lab="xai")
    catalogue = catalogue.extended([], [row])

    assert main(["check"], catalogue=catalogue, environ=OPENAI_ONLY, now=NOW) == 0
    capsys.readouterr()
    code = main(
        ["check", "--all-hosts"], catalogue=catalogue, environ=OPENAI_ONLY, now=NOW
    )

    assert code == 1
    assert "unclassified lab: xai\n" in capsys.readouterr().out


def test_check_fails_on_data_older_than_thirty_days(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if stale data passes the check."""
    code = main(
        ["check"],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=FETCHED + timedelta(days=31),
    )

    assert code == 1
    out = capsys.readouterr().out
    assert out.startswith(OPENAI_CHECKED + "stale data:")
    assert "31 days" in out


def test_check_accepts_data_exactly_thirty_days_old(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if the age limit is off by one."""
    code = main(
        ["check"],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=FETCHED + timedelta(days=30),
    )

    assert code == 0, capsys.readouterr()


@pytest.mark.parametrize("fetched_at", [None, FETCHED.replace(tzinfo=None)])
def test_check_fails_on_data_of_unknown_age(
    fetched_at: datetime | None, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a missing or zoneless date counts as fresh or crashes."""
    catalogue = replace(sample_catalogue(), fetched_at=fetched_at)

    code = main(["check"], catalogue=catalogue, environ=OPENAI_ONLY, now=NOW)

    assert code == 1
    assert capsys.readouterr().out.startswith(OPENAI_CHECKED + "stale data:")


def test_check_reports_a_conflict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a row allowed and denied at once passes the check."""
    policy = tmp_path / "policy.toml"
    policy.write_text(
        'cleared_hosts = ["openai"]\ncleared_labs = ["openai"]\n'
        'denied_name_patterns = ["luna"]\n'
    )

    code = main(
        ["check", "--policy", str(policy)],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 1
    lines = capsys.readouterr().out.splitlines()[1:]
    assert all(line.startswith("conflict: openai/") for line in lines)
    assert [line.split()[1] for line in lines] == [
        "openai/gpt-6-luna",
        "openai/gpt-free",
    ]


def test_check_fails_on_an_override_that_names_no_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a misspelt model id in an override goes unnoticed."""
    policy = _policy_file(tmp_path, '"openai/GPT-6-sol" = false')

    code = main(
        ["check", "--policy", str(policy)],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 1
    assert capsys.readouterr().out == (
        OPENAI_CHECKED + "unmatched override: openai/GPT-6-sol\n"
    )


def test_check_fails_on_an_override_for_an_unknown_host(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a misspelt host silently disables an override."""
    policy = _policy_file(tmp_path, '"Openai/gpt-6-sol" = false')

    code = main(
        ["check", "--policy", str(policy)],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 1
    assert capsys.readouterr().out == (
        OPENAI_CHECKED + "unknown override host: Openai/gpt-6-sol\n"
    )


def test_check_knows_hosts_that_have_no_credentials(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if only active hosts count as known."""
    policy = _policy_file(tmp_path, '"anthropic/claude-haiku-5-5" = false')

    code = main(
        ["check", "--policy", str(policy)],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 0, capsys.readouterr()


def test_check_reports_a_current_model_that_has_lost_its_lab(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a model that strict mode silently stopped offering passes the check.

    Only that one is a problem: the others are deprecated, not for chat, settled
    by an override, or on a host that is not cleared anyway.
    """
    catalogue = sample_catalogue()
    row = replace(catalogue.entries["openai/gpt-6-sol"], lab=None)
    catalogue = catalogue.extended(
        [],
        [
            replace(row, model_id="zz-lost"),
            replace(row, model_id="zz-old", status="deprecated"),
            replace(row, model_id="zz-embedding", type="embedding"),
            replace(row, model_id="zz-allowed"),
            replace(row, model_id="zz-refused"),
            replace(row, model_id="zz-elsewhere", host="mistral"),
        ],
    )
    policy = tmp_path / "policy.toml"
    policy.write_text(
        'cleared_hosts = ["openai"]\n'
        'cleared_labs = ["openai", "mistral", "deepseek", "zhipuai"]\n'
        '[overrides]\n"openai/zz-allowed" = true\n"openai/zz-refused" = false\n'
    )

    code = main(
        ["check", "--policy", str(policy)], catalogue=catalogue, environ=ENV, now=NOW
    )

    assert code == 1
    assert capsys.readouterr().out.splitlines()[1:] == ["lab unknown: openai/zz-lost"]


def test_check_is_ok_on_the_bundled_snapshot(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if the shipped data has a problem on the three hosts of the policy."""
    data = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    catalogue = parse_catalogue_file(data, layer="snapshot")
    assert catalogue.fetched_at is not None
    environ = {**ENV, "ANTHROPIC_API_KEY": "k"}

    code = main(
        ["check"], catalogue=catalogue, environ=environ, now=catalogue.fetched_at
    )

    out = capsys.readouterr().out.splitlines()
    assert (code, out[1:]) == (0, ["ok"])
    assert out[0].endswith("models on anthropic, mistral, openai")


def test_check_reports_hosts_in_view_that_variables_redirect(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a redirect passes the check, shows its URL or names a host not in view."""
    environ = {
        **OPENAI_ONLY,
        "OPENAI_BASE_URL": "http://secret",
        "OPENAI_API_BASE": "http://secret",
        "MISTRAL_BASE_URL": "http://secret",
    }

    code = main(["check"], catalogue=sample_catalogue(), environ=environ, now=NOW)

    assert code == 1
    assert capsys.readouterr().out == (
        OPENAI_CHECKED
        + "redirected host: openai (OPENAI_API_BASE, OPENAI_BASE_URL is set)\n"
    )


def test_check_reports_the_proxy_switch(capsys: pytest.CaptureFixture[str]) -> None:
    """Fails if the check passes although LiteLLM would send everything to a proxy."""
    environ = {**OPENAI_ONLY, "USE_LITELLM_PROXY": "True"}

    code = main(["check"], catalogue=sample_catalogue(), environ=environ, now=NOW)

    assert code == 1
    assert capsys.readouterr().out == (
        OPENAI_CHECKED + "redirected host: openai (USE_LITELLM_PROXY is set)\n"
    )


def test_check_knows_the_litellm_name_of_a_host(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if check looks for fewer variables than LLMs does."""
    catalogue = sample_catalogue().extended([HostInfo(id="google", name="Google")], [])
    environ = {**OPENAI_ONLY, "GEMINI_API_BASE": "http://secret"}

    argv = ["check", "--all-hosts"]
    assert main(argv, catalogue=catalogue, environ=environ, now=NOW) == 1

    out = capsys.readouterr().out
    assert "redirected host: google (GEMINI_API_BASE is set)\n" in out


def test_check_says_how_many_models_and_which_hosts_it_looked_at(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if the hosts left unchecked cannot be told from the output."""
    code = main(["check"], catalogue=sample_catalogue(), environ=ENV, now=NOW)

    assert code == 0
    assert capsys.readouterr().out == "checked: 9 models on mistral, openai\nok\n"


def test_check_with_no_credentials_does_not_say_ok(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a job without API keys passes having checked nothing."""
    code = main(["check"], catalogue=sample_catalogue(), environ={}, now=NOW)

    assert code == 1
    assert capsys.readouterr().out == (
        f"checked: 0 models on no host\n{NOTHING_CHECKED}\n"
    )


@pytest.mark.parametrize(
    ("override", "problem"),
    [
        ('"openai/GPT-6-sol" = false', "unmatched override: openai/GPT-6-sol"),
        ('"Openai/gpt-6-sol" = false', "unknown override host: Openai/gpt-6-sol"),
    ],
)
def test_check_reports_a_bad_override_with_no_keys_set(
    override: str,
    problem: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if override problems are looked for only on active hosts."""
    policy = _policy_file(tmp_path, override)

    code = main(
        ["check", "--policy", str(policy)],
        catalogue=sample_catalogue(),
        environ={},
        now=NOW,
    )

    assert code == 1
    assert problem in capsys.readouterr().out.splitlines()


def test_check_reports_a_bad_override_on_an_inactive_host(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a broken override passes because that host's key is not set."""
    policy = _policy_file(tmp_path, '"anthropic/nope" = false')

    code = main(
        ["check", "--policy", str(policy)],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 1
    assert capsys.readouterr().out == (
        OPENAI_CHECKED + "unmatched override: anthropic/nope\n"
    )


def test_show_with_no_credentials_hints_at_all_hosts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if an empty listing gives no clue why it is empty."""
    code = main(["show"], catalogue=sample_catalogue(), environ={}, now=NOW)

    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == "no main host has credentials; use --all-hosts\n"
    assert captured.out.startswith("catalogue: memory")


def test_show_does_not_hint_when_strict_mode_hides_every_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if rows left out by the policy are blamed on missing keys."""
    policy = tmp_path / "policy.toml"
    policy.write_text("")

    code = main(
        ["show", "--strict", "--policy", str(policy)],
        catalogue=sample_catalogue(),
        environ=ENV,
        now=NOW,
    )

    assert code == 0
    assert capsys.readouterr().err == ""


def test_show_strict_refuses_an_override_on_an_unknown_host(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if show lists models in a setup where LLMs would raise."""
    policy = _policy_file(tmp_path, '"Openai/gpt-6-sol" = false')

    code = main(
        ["show", "--strict", "--policy", str(policy)],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "unknown hosts: Openai/gpt-6-sol" in captured.err
    assert "catalogue layer: memory" in captured.err
    assert "emmykit.llm refresh" not in captured.err
    assert captured.out == ""


def test_show_strict_advises_a_refresh_when_it_has_only_the_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if show explains the error less well than LLMs does."""
    policy = _policy_file(tmp_path, '"togetherai/x" = false')
    catalogue = replace(sample_catalogue(), layer="snapshot")

    argv = ["show", "--strict", "--policy", str(policy)]
    assert main(argv, catalogue=catalogue, environ=OPENAI_ONLY, now=NOW) == 1

    err = capsys.readouterr().err
    assert "catalogue layer: snapshot" in err
    assert "python -m emmykit.llm refresh" in err


def test_the_cache_age_is_the_one_llms_uses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if the command line keeps its own copy of the maximum age."""
    assert main(["refresh"], fetch=_sample_fetch, now=NOW) == 0
    monkeypatch.setattr(LLMConfig, "catalogue_max_age", timedelta(hours=1))
    capsys.readouterr()

    main(["show"], environ=ENV, fetch=_failing_fetch, now=NOW + timedelta(hours=2))

    assert "catalogue: stale-cache," in capsys.readouterr().out


@pytest.mark.parametrize("command", ["show", "check"])
def test_an_unreadable_policy_is_reported_on_stderr(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a missing policy file gives a traceback or exit 0."""
    missing = tmp_path / "absent.toml"

    code = main(
        [command, "--policy", str(missing)],
        catalogue=sample_catalogue(),
        environ=ENV,
        now=NOW,
    )

    captured = capsys.readouterr()
    assert code == 1
    assert str(missing) in captured.err
    assert captured.out == ""


def test_show_loads_through_the_cache_dir_it_is_given(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if --cache-dir is ignored or the injected fetch is not used."""
    code = main(
        ["show", "--cache-dir", str(tmp_path / "mine")],
        environ=OPENAI_ONLY,
        fetch=_sample_fetch,
        now=NOW,
    )

    assert code == 0
    assert (tmp_path / "mine" / CACHE_FILENAME).is_file()
    out = capsys.readouterr().out
    assert "openai/gpt-6-sol" in out
    assert "catalogue: cache, fetched 2026-12-24" in out


@pytest.mark.parametrize("how", ["flag", "variable"])
def test_refresh_never_makes_no_request(
    how: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if --refresh or EMMYKIT_LLM_REFRESH is ignored."""
    assert main(["refresh"], fetch=_sample_fetch, now=NOW) == 0
    argv = ["show"]
    if how == "flag":
        argv += ["--refresh", "never"]
    else:
        monkeypatch.setenv("EMMYKIT_LLM_REFRESH", "never")

    code = main(argv, environ=ENV, fetch=_no_fetch, now=NOW + timedelta(days=2))

    assert code == 0
    assert "catalogue: stale-cache," in capsys.readouterr().out


def test_a_bad_refresh_variable_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a mistyped EMMYKIT_LLM_REFRESH gives a traceback."""
    monkeypatch.setenv("EMMYKIT_LLM_REFRESH", "sometimes")

    code = main(["check"], environ=ENV, fetch=_no_fetch, now=NOW)

    assert code == 1
    assert "sometimes" in capsys.readouterr().err


def test_missing_catalogue_data_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if having no cache and no snapshot gives a traceback."""

    def nothing(*args: object, **kwargs: object) -> Catalogue:
        raise CatalogueDataError("no usable data")

    monkeypatch.setattr(cli, "load_catalogue", nothing)

    assert main(["show"], environ=ENV, now=NOW) == 1
    assert "no usable data" in capsys.readouterr().err


def test_refresh_reports_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a good refresh exits non-zero or writes somewhere else."""
    code = main(["refresh", "--cache-dir", str(tmp_path)], fetch=_sample_fetch, now=NOW)

    assert code == 0
    assert (tmp_path / CACHE_FILENAME).is_file()
    assert str(tmp_path) in capsys.readouterr().out


def test_refresh_tries_although_the_last_attempt_just_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if the wait after a failure also holds back an explicit refresh."""
    argv = ["refresh", "--cache-dir", str(tmp_path)]
    assert main(argv, fetch=_failing_fetch, now=NOW) == 1
    assert main(argv, fetch=_sample_fetch, now=NOW) == 0
    assert (tmp_path / CACHE_FILENAME).exists()


def test_refresh_reports_failure_with_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a failed refresh looks like success to a script."""
    code = main(
        ["refresh", "--cache-dir", str(tmp_path)], fetch=_failing_fetch, now=NOW
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "refresh failed" in captured.err
    assert captured.out == ""


def test_refresh_snapshot_writes_the_file(tmp_path: Path) -> None:
    """Fails if --snapshot refreshes the cache or keeps hosts not asked for."""
    path = tmp_path / "snapshot.json"

    code = main(["refresh", "--snapshot", str(path)], fetch=_snapshot_fetch, now=NOW)

    assert code == 0
    assert set(json.loads(path.read_text())["hosts"]) == set(SNAPSHOT_HOSTS)
    assert not (tmp_path / "default-cache").exists()


def test_refresh_snapshot_defaults_to_the_bundled_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a bare --snapshot writes anywhere but SNAPSHOT_PATH."""
    path = tmp_path / "bundled.json"
    monkeypatch.setattr(cli, "SNAPSHOT_PATH", path)

    assert main(["refresh", "--snapshot"], fetch=_snapshot_fetch, now=NOW) == 0

    assert path.is_file()


def test_refresh_snapshot_reports_the_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a failed snapshot exits 0 or hides why it failed."""
    path = tmp_path / "snapshot.json"

    code = main(["refresh", "--snapshot", str(path)], fetch=_failing_fetch, now=NOW)

    assert code == 1
    assert "server unreachable" in capsys.readouterr().err
    assert not path.exists()


def test_an_unknown_command_exits_2() -> None:
    """Fails if an unknown command is accepted or exits like a failed check."""
    with pytest.raises(SystemExit) as stopped:
        main(["frobnicate"])

    assert stopped.value.code == 2
