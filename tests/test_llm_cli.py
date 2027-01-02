"""Tests for the command line, ``python -m emmykit.llm``."""

from __future__ import annotations

import contextlib
import json
import os
import re
import socket
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from emmykit import llm
from emmykit.llm import LLMConfig, LLMs
from emmykit.llm import __main__ as cli
from emmykit.llm import scores as scores_module
from emmykit.llm.catalogue import Catalogue, CatalogueEntry, HostInfo
from emmykit.llm.models_dev import CatalogueDataError, parse_catalogue_file
from emmykit.llm.policy import DEFAULT_POLICY_PATH
from emmykit.llm.rate_log import RateLog
from emmykit.llm.refresh import (
    BENCHMARKS_SNAPSHOT_PATH,
    CACHE_FILENAME,
    EPOCH_SNAPSHOT_PATH,
    MODELS_DEV_URL,
    SNAPSHOT_HOSTS,
    SNAPSHOT_PATH,
    FetchResult,
    load_scores,
    refresh_scores,
    write_scores_snapshots,
)
from emmykit.llm.scores import load_rule
from emmykit.llm.scores_data import BENCHMARKS_URL, EPOCH_URL, ScoresData
from tests._llm_samples import (
    FETCHED,
    epoch_zip_sample,
    full_models_json_sample,
    models_dev_sample,
    sample_catalogue,
    sample_rule,
    sample_scores,
)

ENV = {"OPENAI_API_KEY": "k", "MISTRAL_API_KEY": "k"}
OPENAI_ONLY = {"OPENAI_API_KEY": "k"}
NOW = FETCHED + timedelta(hours=1)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the developer's own settings and cache out of every test."""
    monkeypatch.delenv("EMMYKIT_LLM_POLICY", raising=False)
    monkeypatch.delenv("EMMYKIT_LLM_REFRESH", raising=False)
    monkeypatch.delenv("LLM_MODEL_SCORES_JSON", raising=False)
    monkeypatch.setenv("EMMYKIT_LLM_CACHE_DIR", str(tmp_path / "default-cache"))
    # A sample download would be refused beside the bundled snapshots: it is tiny.
    folder = tmp_path / "sample-snapshots"
    write_scores_snapshots(
        folder,
        now=FETCHED,
        code_metrics=sample_rule().code_metrics,
        fetch=_sample_fetch,
    )
    paths = {
        "epoch_snapshot": folder / EPOCH_SNAPSHOT_PATH.name,
        "benchmarks_snapshot": folder / BENCHMARKS_SNAPSHOT_PATH.name,
    }
    monkeypatch.setattr(cli, "load_scores", partial(load_scores, **paths))
    monkeypatch.setattr(cli, "refresh_scores", partial(refresh_scores, **paths))


def _no_fetch(url: str, etag: str | None, timeout: float) -> FetchResult:
    """A download that must not happen."""
    raise AssertionError(f"unexpected request for {url}")


def _failing_fetch(url: str, etag: str | None, timeout: float) -> FetchResult:
    """A download from a server that cannot be reached."""
    raise OSError("server unreachable")


def main(argv: list[str], **kwargs: Any) -> int:
    """Run the command line with the sample scores and no way to download.

    A test passes ``scores=None`` to have them loaded, and its own ``fetch``.
    """
    kwargs.setdefault("scores", sample_scores())
    kwargs.setdefault("fetch", _no_fetch)
    return cli.main(argv, **kwargs)


def _score_body(url: str) -> bytes | None:
    """The sample scores document at ``url``, if it is one of them."""
    if url == EPOCH_URL:
        return epoch_zip_sample()
    if url == BENCHMARKS_URL:
        return json.dumps(full_models_json_sample()).encode()
    return None


def _sample_fetch(url: str, etag: str | None, timeout: float) -> FetchResult:
    """A download that returns the sample data."""
    body = _score_body(url) or json.dumps(models_dev_sample()).encode()
    return FetchResult(200, body, "tag")


def _snapshot_fetch(url: str, etag: str | None, timeout: float) -> FetchResult:
    """A download that has every host a snapshot needs, and the scores."""
    if (body := _score_body(url)) is not None:
        return FetchResult(200, body, "tag")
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
OPENAI_SKILLS = "skills: general known for 2 of 5, code for 3 of 5\n"
OPENAI_HEAD = OPENAI_CHECKED + OPENAI_SKILLS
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
        r"\s+2026-06-01\s+0\.750\s+measured\s+0\.875\s+measured"
        r"\s+Terminal-Bench / 4\.1 / max effort\s+\?$",
        out,
        re.MULTILINE,
    )
    assert re.search(r"^mistral/zai-glm-5-4\s+zhipuai\s+no\s", out, re.MULTILINE)
    assert "anthropic/" not in out
    assert "catalogue: memory, fetched 2026-12-24\n" in out
    assert out.splitlines()[-2].startswith("policy: ")
    assert out.splitlines()[-2].endswith("cleared_policy.toml")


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

    rows = capsys.readouterr().out.splitlines()[1:-5]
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

    main(
        ["show", "--no-strict"],
        catalogue=catalogue,
        scores=ScoresData(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    out = capsys.readouterr().out
    assert re.search(
        r"^openai/zz-unknown\s+\?\s+no(\s+\?){5}(\s+\?\s+none){2}\s+-\s+\?$",
        out,
        re.MULTILINE,
    )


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
    assert capsys.readouterr().out == OPENAI_HEAD + "ok\n"


def test_check_fails_and_names_an_unclassified_lab(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a lab on neither list goes unreported."""
    catalogue = _with_row("grok-5", lab="xai")

    code = main(["check"], catalogue=catalogue, environ=OPENAI_ONLY, now=NOW)

    assert code == 1
    assert capsys.readouterr().out == (
        "checked: 6 models on openai\n"
        "skills: general known for 3 of 6, code for 4 of 6\n"
        "unclassified lab: xai\n"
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
    assert out.startswith(OPENAI_HEAD + "stale data:")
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
    assert capsys.readouterr().out.startswith(OPENAI_HEAD + "stale data:")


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
    lines = capsys.readouterr().out.splitlines()[2:]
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
        OPENAI_HEAD + "unmatched override: openai/GPT-6-sol\n"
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
        OPENAI_HEAD + "unknown override host: Openai/gpt-6-sol\n"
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
    assert capsys.readouterr().out.splitlines()[2:] == ["lab unknown: openai/zz-lost"]


def test_check_is_ok_on_the_bundled_snapshot(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if the shipped data has a problem on the three hosts of the policy."""
    data = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    catalogue = parse_catalogue_file(data, layer="snapshot")
    assert catalogue.fetched_at is not None
    environ = {**ENV, "ANTHROPIC_API_KEY": "k"}

    scores = load_scores(
        tmp_path,
        max_age=timedelta(days=1),
        refresh="never",
        now=catalogue.fetched_at,
        code_metrics=load_rule().code_metrics,
    )

    code = main(
        ["check"],
        catalogue=catalogue,
        scores=scores,
        environ=environ,
        now=catalogue.fetched_at,
    )

    out = capsys.readouterr().out.splitlines()
    assert (code, out[2:]) == (0, ["ok"])
    assert out[0].endswith("models on anthropic, mistral, openai")


def test_check_reports_a_redirect_that_strict_mode_ignores(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if it is hidden, a failure, shows its URL or names a host not in view."""
    environ = {
        **OPENAI_ONLY,
        "OPENAI_BASE_URL": "http://secret",
        "OPENAI_API_BASE": "http://secret",
        "MISTRAL_BASE_URL": "http://secret",
    }

    code = main(["check"], catalogue=sample_catalogue(), environ=environ, now=NOW)

    assert code == 0
    assert capsys.readouterr().out == (
        OPENAI_HEAD
        + "redirected host: openai (OPENAI_API_BASE, OPENAI_BASE_URL is set; "
        "strict mode ignores it)\nok\n"
    )


def test_check_reports_an_ignored_redirect_beside_a_problem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a host that strict mode can use and one that it cannot read alike."""
    catalogue, policy = _clearing_xai(tmp_path)  # one model of a host not cleared
    environ = {
        "OPENAI_BASE_URL": "http://secret",
        "XAI_API_BASE": "http://secret",
    }

    argv = ["check", "--all-hosts", "--policy", str(policy)]
    assert main(argv, catalogue=catalogue, environ=environ, now=NOW) == 1

    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if "_BASE" in line] == [
        "redirected host: openai (OPENAI_BASE_URL is set; strict mode ignores it)",
        "not usable in strict mode: xai (XAI_API_BASE is set)",
    ]
    assert "ok" not in lines


@pytest.mark.parametrize("variable", ["XAI_API_BASE", "OPENAI_CUSTOM_HEADERS"])
def test_check_blames_no_variable_for_a_host_that_is_not_cleared(
    variable: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a user unsets a variable, and the policy still keeps the host out."""
    catalogue, _ = _clearing_xai(tmp_path)
    environ = {**ENV, "XAI_API_KEY": "k", variable: "secret"}

    main(["check"], catalogue=catalogue, environ=environ, now=NOW)

    lines = capsys.readouterr().out.splitlines()
    blamed = {line.split()[5] for line in lines if line.startswith("not usable")}
    assert blamed == (
        set() if variable == "XAI_API_BASE" else {"openai", "mistral"}
    )
    assert any("xai" in line for line in lines if line.startswith("checked"))


def test_check_names_no_redirect_of_a_host_that_a_policy_leaves_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if it says that strict mode ignores a redirect of a host it never uses."""
    policy = tmp_path / "policy.toml"
    policy.write_text(
        'cleared_hosts = ["mistral"]\ncleared_labs = ["mistral"]\n', encoding="utf-8"
    )
    environ = dict.fromkeys(("OPENAI_BASE_URL", "MISTRAL_BASE_URL"), "http://secret")

    argv = ["check", "--all-hosts", "--policy", str(policy)]
    main(argv, catalogue=sample_catalogue(), environ=environ, now=NOW)

    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if "_BASE" in line] == [
        "redirected host: mistral (MISTRAL_BASE_URL is set; strict mode ignores it)"
    ]


@pytest.mark.parametrize("redirect", [{}, {"OPENAI_BASE_URL": "http://secret"}])
@pytest.mark.parametrize(
    ("variable", "value"),
    [("OPENAI_CUSTOM_HEADERS", "X-Any: secret"), ("USE_LITELLM_PROXY", "secret")],
)
def test_check_reports_what_strict_mode_cannot_overrule(
    variable: str,
    value: str,
    redirect: dict[str, str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if it passes, shows a value, or blames an address that is overruled.

    To get the host back, only the variable that is named has to go.
    """
    environ = {**OPENAI_ONLY, **redirect, variable: value}

    code = main(["check"], catalogue=sample_catalogue(), environ=environ, now=NOW)

    assert code == 1
    assert capsys.readouterr().out == (
        OPENAI_HEAD + f"not usable in strict mode: openai ({variable} is set)\n"
    )


@pytest.mark.parametrize(
    ("variables", "expected"),
    [
        (["XAI_API_BASE"], {"xai": "XAI_API_BASE"}),
        (["OPENAI_BASE_URL"], {}),
        (
            ["OPENAI_BASE_URL", "XAI_API_BASE", "OPENAI_CUSTOM_HEADERS"],
            {
                "mistral": "OPENAI_CUSTOM_HEADERS",
                "openai": "OPENAI_CUSTOM_HEADERS",
                "xai": "XAI_API_BASE, OPENAI_CUSTOM_HEADERS",
            },
        ),
    ],
)
def test_check_and_show_strict_say_the_same_of_a_host(
    variables: list[str],
    expected: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a user reads of two problems, or two causes, where there is one."""
    catalogue, policy = _clearing_xai(tmp_path)
    environ = {
        **ENV,
        "XAI_API_KEY": "k",
        **dict.fromkeys(variables, "http://secret"),
    }
    lines = [
        f"not usable in strict mode: {host} ({names} is set)"
        for host, names in expected.items()
    ]

    argv = ["show", "--strict", "--policy", str(policy)]
    main(argv, catalogue=catalogue, environ=environ, now=NOW)
    assert capsys.readouterr().err.splitlines() == lines

    argv = ["check", "--policy", str(policy)]
    main(argv, catalogue=catalogue, environ=environ, now=NOW)
    checked = capsys.readouterr().out.splitlines()
    assert [line for line in checked if "not usable" in line] == lines


def test_check_says_how_many_models_and_which_hosts_it_looked_at(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if the hosts left unchecked cannot be told from the output."""
    code = main(["check"], catalogue=sample_catalogue(), environ=ENV, now=NOW)

    assert code == 1
    assert capsys.readouterr().out == (
        "checked: 9 models on mistral, openai\n"
        "skills: general known for 3 of 9, code for 5 of 9\n"
        "scores: no measured general skill on host mistral\n"
    )


def test_check_with_no_credentials_does_not_say_ok(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a job without API keys passes having checked nothing."""
    code = main(["check"], catalogue=sample_catalogue(), environ={}, now=NOW)

    assert code == 1
    assert capsys.readouterr().out == (
        "checked: 0 models on no host\n"
        "skills: general known for 0 of 0, code for 0 of 0\n"
        f"{NOTHING_CHECKED}\n"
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
        OPENAI_HEAD + "unmatched override: anthropic/nope\n"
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


# Where a row of ``show`` has the general skill, its source, the coding skill, its
# source and the metric. The one cell after them is the speed.
SKILL_CELLS = slice(-6, -1)


def _row_of(out: str, name: str) -> list[str]:
    """Return the cells of one model's row in the output of ``show``."""
    [row] = [line for line in out.splitlines() if line.startswith(f"{name} ")]
    return re.split(r"\s{2,}", row)


def test_show_prints_skills_and_sources(capsys: pytest.CaptureFixture[str]) -> None:
    """Fails if a skill or source is wrong, swapped, unformatted, or a footer lost."""
    code = main(
        ["show", "--all-hosts", "--no-strict"],
        catalogue=sample_catalogue(),
        environ={},
        now=NOW,
    )

    assert code == 0
    out = capsys.readouterr().out
    assert _row_of(out, "openai/gpt-6-sol")[SKILL_CELLS] == [
        "0.750",
        "measured",
        "0.875",
        "measured",
        "Terminal-Bench / 4.1 / max effort",
    ]
    assert _row_of(out, "mistral/mistral-small-2603")[SKILL_CELLS] == [
        "0.000",
        "inherited:mistral/mistral-small-3-1",
        "?",
        "none",
        "-",
    ]
    assert out.splitlines()[-5:-2] == [
        "catalogue: memory, fetched 2026-12-24",
        "epoch index: memory, fetched 2026-12-24",
        "benchmarks: memory, fetched 2026-12-24",
    ]


@pytest.mark.parametrize("path", ["/some/scores.json", ""], ids=["set", "empty"])
def test_show_says_that_a_files_overrides_are_not_shown(
    path: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if the listed skills differ from those LLMs uses with no word of it."""
    monkeypatch.setenv("LLM_MODEL_SCORES_JSON", path)

    code = main(["show"], catalogue=sample_catalogue(), environ=ENV, now=NOW)

    assert code == 0
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == bool(path)
    for line in lines:
        assert "$LLM_MODEL_SCORES_JSON" in line
        assert "not shown" in line


def test_show_has_a_header_row(capsys: pytest.CaptureFixture[str]) -> None:
    """Fails if a column is unnamed, misordered, misaligned or lacks its unit."""
    main(
        ["show", "--no-strict"],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    lines = capsys.readouterr().out.splitlines()
    assert re.split(r"\s{2,}", lines[0]) == [
        "model",
        "lab",
        "cleared",
        "input USD/Mtok",
        "output USD/Mtok",
        "context",
        "max output",
        "released",
        "general skill",
        "general source",
        "code skill",
        "code source",
        "code metric",
        "tokens/s",
    ]
    assert lines[0].index("lab") == lines[1].index("openai ", 1 + len("openai/"))


def test_show_without_scores_prints_question_marks(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if an absent document crashes, hides rows or shows an invented skill."""
    code = main(
        ["show", "--no-strict"],
        catalogue=sample_catalogue(),
        scores=ScoresData(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 0
    out = capsys.readouterr().out
    assert _row_of(out, "openai/gpt-6-sol")[SKILL_CELLS] == [
        "?",
        "none",
        "?",
        "none",
        "-",
    ]
    assert "epoch index: none\nbenchmarks: none\n" in out


def _clearing_xai(tmp_path: Path) -> tuple[Catalogue, Path]:
    """Return the sample with an xAI model, and a policy file that clears it.

    xAI's own address is not among those that strict mode knows.
    """
    host = HostInfo(id="xai", name="xAI", env=("XAI_API_KEY",))
    row = CatalogueEntry(
        host="xai", model_id="grok-x", display_name="Grok X", lab="xai"
    )
    policy = tmp_path / "with-xai.toml"
    policy.write_text(
        DEFAULT_POLICY_PATH.read_text(encoding="utf-8") + '\n"xai/grok-x" = true\n',
        encoding="utf-8",
    )
    return sample_catalogue().extended([host], [row]), policy


def test_show_strict_leaves_out_a_redirected_host(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if show lists rows that LLMs would not load for a redirect."""
    catalogue, policy = _clearing_xai(tmp_path)
    environ = {**ENV, "XAI_API_KEY": "k"}
    argv = ["show", "--strict", "--policy", str(policy)]
    main(argv, catalogue=catalogue, environ=environ, now=NOW)
    assert "xai/grok-x" in capsys.readouterr().out

    environ["XAI_API_BASE"] = "http://secret"
    assert main(argv, catalogue=catalogue, environ=environ, now=NOW) == 0

    captured = capsys.readouterr()
    assert "xai/" not in captured.out.split("catalogue:")[0]
    assert "mistral/mistral-large-4" in captured.out
    assert "secret" not in captured.out + captured.err
    assert captured.err == "not usable in strict mode: xai (XAI_API_BASE is set)\n"


def test_show_strict_lists_a_host_whose_redirect_is_ignored(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if show leaves out rows that LLMs would load, or reports them as left out."""
    environ = {**ENV, "OPENAI_BASE_URL": "http://secret"}

    main(["show", "--strict"], catalogue=sample_catalogue(), environ=environ, now=NOW)

    captured = capsys.readouterr()
    assert "openai/gpt-6-sol" in captured.out
    assert captured.err == ""


def test_show_names_no_redirected_host_that_it_lists(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a host is reported as left out although its rows are shown."""
    environ = {**ENV, "OPENAI_BASE_URL": "http://secret"}

    main(
        ["show", "--no-strict"], catalogue=sample_catalogue(), environ=environ, now=NOW
    )

    captured = capsys.readouterr()
    assert "openai/gpt-6-sol" in captured.out
    assert captured.err == ""


def test_show_does_not_blame_credentials_for_a_host_left_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if rows that strict mode left out are reported as missing keys."""
    environ = {**OPENAI_ONLY, "OPENAI_CUSTOM_HEADERS": "X-Any: secret"}

    main(["show", "--strict"], catalogue=sample_catalogue(), environ=environ, now=NOW)

    assert capsys.readouterr().err == (
        "not usable in strict mode: openai (OPENAI_CUSTOM_HEADERS is set)\n"
    )


@pytest.mark.parametrize(
    ("variable", "hosts"),
    [
        (None, {"openai", "anthropic", "mistral", "xai"}),
        ("MISTRAL_BASE_URL", {"openai", "anthropic", "mistral", "xai"}),
        ("XAI_API_BASE", {"openai", "anthropic", "mistral"}),
        ("OPENAI_CUSTOM_HEADERS", set()),
    ],
)
def test_show_and_llms_agree(
    variable: str | None,
    hosts: set[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if show and LLMs differ in which rows or which skills they give."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("tests must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(llm, "is_internet_available", lambda *args, **kwargs: True)
    for name in list(os.environ):
        if name.endswith(("_BASE_URL", "_API_BASE")):
            monkeypatch.delenv(name)
    for name in ("USE_LITELLM_PROXY", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)
    for host in ("OPENAI", "ANTHROPIC", "MISTRAL", "XAI"):
        monkeypatch.setenv(f"{host}_API_KEY", "k")
    if variable is not None:
        monkeypatch.setenv(variable, "http://elsewhere")
    catalogue, policy = _clearing_xai(tmp_path)
    models = LLMs(catalogue=catalogue, scores=sample_scores())
    config = LLMConfig(
        only_cleared_models=True,
        policy_path=policy,
        allow_local_models=False,
        allow_unknown_price=True,
        availability_probe=False,
    )
    # With every host left out there is nothing to select.
    with contextlib.nullcontext() if hosts else pytest.raises(RuntimeError):
        models.apply_config(config)

    main(["show", "--strict", "--policy", str(policy)], catalogue=catalogue, now=NOW)

    lines = capsys.readouterr().out.split("catalogue:")[0].splitlines()[1:]
    shown = {
        cells[0]: cells[SKILL_CELLS]
        for cells in (re.split(r"\s{2,}", line) for line in lines)
        if not cells[0].endswith(" (deprecated)")
    }
    loaded = {
        name: [
            "?" if info["general_skill"] is None else f"{info['general_skill']:.3f}",
            info["general_skill_source"],
            "?" if info["code_skill"] is None else f"{info['code_skill']:.3f}",
            info["code_skill_source"],
            info["code_skill_metric"] or "-",
        ]
        for name, info in models.model_info.items()
    }
    assert shown == loaded
    assert {name.partition("/")[0] for name in shown} == hosts


@pytest.mark.parametrize(
    ("environ", "counts", "problems"),
    [
        (OPENAI_ONLY, "general known for 2 of 5, code for 3 of 5", ["ok"]),
        (
            {"MISTRAL_API_KEY": "k"},
            "general known for 1 of 4, code for 2 of 4",
            ["scores: no measured general skill on host mistral"],
        ),
    ],
)
def test_check_counts_known_skills_and_finds_unmeasured_hosts(
    environ: dict[str, str],
    counts: str,
    problems: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a count is wrong, inheritance counts as measured, or 0.0 as unknown."""
    code = main(["check"], catalogue=sample_catalogue(), environ=environ, now=NOW)

    assert code == (0 if problems == ["ok"] else 1)
    lines = capsys.readouterr().out.splitlines()
    assert lines[1:] == [f"skills: {counts}", *problems]


def test_check_reports_a_host_with_no_measured_code_skill(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if only the general skill is looked at."""
    catalogue = sample_catalogue()
    row = catalogue.entries["mistral/mistral-small-2603"]
    catalogue = replace(catalogue, entries={row.name: row})

    main(["check"], catalogue=catalogue, environ={"MISTRAL_API_KEY": "k"}, now=NOW)

    assert capsys.readouterr().out.splitlines()[2:] == [
        "scores: no measured general skill on host mistral",
        "scores: no measured code skill on host mistral",
    ]


def test_check_does_not_count_a_deprecated_model_as_measured(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a host's only measured model may be one that is not offered."""
    catalogue = sample_catalogue()
    sol = replace(catalogue.entries["openai/gpt-6-sol"], status="deprecated")
    mini = catalogue.entries["openai/gpt-5-mini"]
    catalogue = replace(catalogue, entries={sol.name: sol, mini.name: mini})

    code = main(["check"], catalogue=catalogue, environ=OPENAI_ONLY, now=NOW)

    assert code == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        "skills: general known for 1 of 2, code for 1 of 2",
        "scores: no measured general skill on host openai",
        "scores: no measured code skill on host openai",
    ]


def test_check_reports_rule_problems(capsys: pytest.CaptureFixture[str]) -> None:
    """Fails if a rule metric missing from the data passes the check."""
    code = main(
        ["check"],
        catalogue=sample_catalogue(),
        scores=sample_scores(
            metrics=sample_rule().code_metrics[:1], fetched_at=FETCHED
        ),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 1
    assert (
        "scores: rule metric not in the data: DeepSWE / 1.1 / no variant; run refresh"
        in capsys.readouterr().out.splitlines()
    )


def test_check_reports_an_alias_that_names_no_model_of_any_host(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if the alias keys go unchecked, or only the hosts in view count."""
    # Only the row on Mirror, which is not in view, has the first name.
    aliases = {"GPT-5 mini Turbo": "GPT-6 Sol", "Renamed 1": "GPT-6 Sol"}
    rule = replace(sample_rule(), general_aliases=aliases)
    monkeypatch.setattr(cli, "load_rule", lambda: rule)

    code = main(["check"], catalogue=sample_catalogue(), environ=OPENAI_ONLY, now=NOW)

    assert code == 1
    assert capsys.readouterr().out.splitlines()[2:] == [
        "scores: alias matches no model: Renamed 1"
    ]


def test_check_reports_absent_scores_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if absent documents pass, or are reported again per host."""
    code = main(
        ["check"],
        catalogue=sample_catalogue(),
        scores=ScoresData(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        "skills: general known for 0 of 5, code for 0 of 5",
        "scores: no scores data: Epoch index",
        "scores: no scores data: benchmarks",
    ]


@pytest.mark.parametrize(("days", "stale"), [(30, False), (31, True)])
def test_check_reports_stale_scores(
    days: int, stale: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if old scores pass, or the age limit is off by one."""
    now = FETCHED + timedelta(days=40)

    main(
        ["check"],
        catalogue=replace(sample_catalogue(), fetched_at=now),
        scores=sample_scores(
            metrics=sample_rule().code_metrics,
            fetched_at=now - timedelta(days=days),
        ),
        environ=OPENAI_ONLY,
        now=now,
    )

    expected = [
        f"stale data: the Epoch index is {days} days old",
        f"stale data: the benchmark data is {days} days old",
    ]
    assert capsys.readouterr().out.splitlines()[2:] == (expected if stale else ["ok"])


def test_check_reports_scores_of_unknown_age(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a document with no fetch date counts as fresh or crashes."""
    scores = sample_scores()
    assert scores.epoch is not None
    scores = replace(scores, epoch=replace(scores.epoch, fetched_at=None))

    code = main(
        ["check"],
        catalogue=sample_catalogue(),
        scores=scores,
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 1
    assert capsys.readouterr().out.splitlines()[2:] == [
        "stale data: the Epoch index does not say when it was fetched"
    ]


@pytest.mark.parametrize("command", ["show", "check"])
def test_scores_are_loaded_from_the_cache_dir(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if scores are not loaded, or elsewhere than the catalogue."""
    folder = tmp_path / "mine"

    code = main(
        [command, "--cache-dir", str(folder)],
        scores=None,
        environ=OPENAI_ONLY,
        fetch=_sample_fetch,
        now=NOW,
    )

    assert code == 0, capsys.readouterr()
    assert len(list(folder.glob("*.json"))) == 3
    out = capsys.readouterr().out
    if command == "show":
        assert "epoch index: cache, fetched 2026-12-24\n" in out
        assert "benchmarks: cache, fetched 2026-12-24\n" in out
    else:
        assert "general known for 2 of 5, code for 3 of 5" in out


@pytest.mark.parametrize(
    ("days", "requested"), [(6, []), (7, [EPOCH_URL, BENCHMARKS_URL])]
)
def test_scores_are_downloaded_again_after_a_week(
    days: int, requested: list[str], tmp_path: Path
) -> None:
    """Fails if show asks for the scores daily, or for the catalogue weekly."""
    asked: list[str] = []

    def recording(url: str, etag: str | None, timeout: float) -> FetchResult:
        asked.append(url)
        return _sample_fetch(url, etag, timeout)

    argv = ["--cache-dir", str(tmp_path)]
    assert main(["refresh", *argv], fetch=_sample_fetch, now=NOW) == 0

    later = NOW + timedelta(days=days)
    main(["show", *argv], scores=None, environ=ENV, fetch=recording, now=later)

    assert asked == [MODELS_DEV_URL, *requested]


@pytest.mark.parametrize("command", ["show", "check"])
def test_no_scores_are_downloaded_after_the_catalogue_failed(
    command: str, tmp_path: Path
) -> None:
    """Fails if someone who is offline waits for two more downloads, as they don't with LLMs."""
    asked: list[str] = []

    def failing(url: str, etag: str | None, timeout: float) -> FetchResult:
        asked.append(url)
        raise OSError("server unreachable")

    main(
        [command, "--cache-dir", str(tmp_path)],
        scores=None,
        environ=ENV,
        fetch=failing,
        now=NOW,
    )

    assert asked == [MODELS_DEV_URL]


@pytest.mark.parametrize("how", ["flag", "variable"])
def test_refresh_never_downloads_no_scores(
    how: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if the scores ignore the refresh mode of the catalogue."""
    requested: list[str] = []

    def recording(url: str, etag: str | None, timeout: float) -> FetchResult:
        requested.append(url)
        raise OSError("no request expected")

    argv = ["show"]
    if how == "flag":
        argv += ["--refresh", "never"]
    else:
        monkeypatch.setenv("EMMYKIT_LLM_REFRESH", "never")

    code = main(argv, scores=None, environ=OPENAI_ONLY, fetch=recording, now=NOW)

    assert code == 0
    assert requested == []
    assert "epoch index: snapshot, fetched " in capsys.readouterr().out


def test_refresh_updates_three_documents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a document is not refreshed or not reported."""
    code = main(["refresh", "--cache-dir", str(tmp_path)], fetch=_sample_fetch, now=NOW)

    assert code == 0
    assert capsys.readouterr().out.splitlines() == [
        f"refreshed the catalogue in {tmp_path}",
        f"epoch index: refreshed in {tmp_path}",
        f"benchmarks: refreshed in {tmp_path}",
    ]
    assert len(list(tmp_path.glob("*.json"))) == 3


def test_refresh_goes_on_after_a_failed_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if one failure stops the others or goes unnoticed."""

    def no_epoch(url: str, etag: str | None, timeout: float) -> FetchResult:
        if url == EPOCH_URL:
            raise OSError("server unreachable")
        return _sample_fetch(url, etag, timeout)

    code = main(["refresh", "--cache-dir", str(tmp_path)], fetch=no_epoch, now=NOW)

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out.splitlines() == [
        f"refreshed the catalogue in {tmp_path}",
        f"benchmarks: refreshed in {tmp_path}",
    ]
    assert captured.err.startswith(f"epoch index: refresh failed: {tmp_path}")
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_refresh_fails_when_a_download_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a file the rule cannot read counts as refreshed on an empty cache."""

    def moved(url: str, etag: str | None, timeout: float) -> FetchResult:
        answer = _sample_fetch(url, etag, timeout)
        assert answer.body is not None
        body = answer.body.replace(b'"benchmarks": [', b'"results": [')
        return replace(answer, body=body)

    code = main(["refresh", "--cache-dir", str(tmp_path)], fetch=moved, now=NOW)

    captured = capsys.readouterr()
    assert code == 1
    assert captured.err.startswith(f"benchmarks: refresh failed: {tmp_path}")
    assert "refused" in captured.err
    assert f"epoch index: refreshed in {tmp_path}" in captured.out
    assert "benchmarks" not in captured.out
    assert not (tmp_path / "benchmarks.json").exists()


@pytest.fixture
def broken_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put a rule file that cannot be read in place of the packaged one."""
    path = tmp_path / "broken" / "rule.toml"
    path.parent.mkdir()
    path.write_text("[code\n", encoding="utf-8")
    monkeypatch.setattr(scores_module, "RULE_PATH", path)
    return path


@pytest.mark.parametrize("given", [True, False], ids=["given", "loaded"])
def test_check_goes_on_after_a_broken_rule_file(
    broken_rule: Path, given: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a broken rule hides the policy's problems or causes other lines."""
    policy = _policy_file(tmp_path, '"openai/gpt-9" = false')

    code = main(
        ["check", "--policy", str(policy)],
        catalogue=sample_catalogue(),
        scores=sample_scores() if given else None,
        environ=OPENAI_ONLY,
        now=NOW,
    )

    assert code == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "skills: general known for 0 of 5, code for 0 of 5"
    assert lines[2] == "unmatched override: openai/gpt-9"
    [problem] = lines[3:]
    assert problem.startswith("scores: rule file: ")
    assert str(broken_rule) in problem


def test_show_lists_the_rows_despite_a_broken_rule_file(
    broken_rule: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a broken rule hides the models, or the skills vanish unexplained."""
    code = main(
        ["show", "--no-strict"],
        catalogue=sample_catalogue(),
        environ=OPENAI_ONLY,
        now=NOW,
    )

    captured = capsys.readouterr()
    assert code == 0
    assert _row_of(captured.out, "openai/gpt-6-sol")[SKILL_CELLS] == [
        "?",
        "none",
        "?",
        "none",
        "-",
    ]
    [line] = captured.err.splitlines()
    assert str(broken_rule) in line


def test_refresh_updates_the_catalogue_despite_a_broken_rule_file(
    broken_rule: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a broken rule blocks the catalogue, or a scores file is touched."""
    folder = tmp_path / "cache"

    code = main(["refresh", "--cache-dir", str(folder)], fetch=_sample_fetch, now=NOW)

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out.splitlines() == [f"refreshed the catalogue in {folder}"]
    epoch, benchmarks = captured.err.splitlines()
    for line, label in ((epoch, "epoch index"), (benchmarks, "benchmarks")):
        assert line.startswith(f"{label}: refresh failed: {folder} was not updated")
        assert str(broken_rule) in line
    assert [path.name for path in folder.glob("*.json")] == [CACHE_FILENAME]


def test_refresh_snapshot_writes_nothing_with_a_broken_rule_file(
    broken_rule: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a release gets a new catalogue beside old scores."""
    path = tmp_path / "out" / "snapshot.json"

    code = main(["refresh", "--snapshot", str(path)], fetch=_no_fetch, now=NOW)

    assert code == 1
    assert str(broken_rule) in capsys.readouterr().err
    assert not path.parent.exists()


def test_refresh_snapshot_writes_three_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a scores snapshot is missing, misplaced or unreported."""
    path = tmp_path / "out" / "snapshot.json"

    code = main(["refresh", "--snapshot", str(path)], fetch=_snapshot_fetch, now=NOW)

    assert code == 0
    written = sorted(path.parent.iterdir())
    assert [file.name for file in written] == sorted(
        [path.name, EPOCH_SNAPSHOT_PATH.name, BENCHMARKS_SNAPSHOT_PATH.name]
    )
    out = capsys.readouterr().out.splitlines()
    assert out == [
        f"wrote the snapshot {path}",
        f"epoch index: wrote {path.parent / EPOCH_SNAPSHOT_PATH.name}",
        f"benchmarks: wrote {path.parent / BENCHMARKS_SNAPSHOT_PATH.name}",
    ]


def test_refresh_snapshot_fails_when_the_scores_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a release could go out with old scores snapshots unnoticed."""

    def no_scores(url: str, etag: str | None, timeout: float) -> FetchResult:
        if url == BENCHMARKS_URL:
            raise OSError("server unreachable")
        return _snapshot_fetch(url, etag, timeout)

    path = tmp_path / "snapshot.json"

    code = main(["refresh", "--snapshot", str(path)], fetch=no_scores, now=NOW)

    assert code == 1
    assert "server unreachable" in capsys.readouterr().err
    assert [file.name for file in tmp_path.glob("*.json")] == [path.name]


def test_show_prints_speeds(
    capsys: pytest.CaptureFixture[str], rate_log_path: Path
) -> None:
    """Fails if a speed is missing, rounded otherwise, or of another model.

    100 tokens in 3 s are 33.3 tokens a second.
    """
    RateLog(rate_log_path).finish("openai/gpt-6-sol", None, tokens_out=100, seconds=3.0)

    main(["show", "--no-strict"], catalogue=sample_catalogue(), environ=OPENAI_ONLY)

    out = capsys.readouterr().out
    assert out.splitlines()[0].endswith("  tokens/s")
    assert _row_of(out, "openai/gpt-6-sol")[-1] == "33.3"
    assert _row_of(out, "openai/gpt-5-mini")[-1] == "?"
    assert out.splitlines()[-1] == (
        f"speeds: observed on this computer ({rate_log_path})"
    )


@pytest.mark.parametrize("log", ["absent", "of other models"])
def test_show_without_a_rate_log(
    capsys: pytest.CaptureFixture[str], rate_log_path: Path, log: str
) -> None:
    """Fails if ``show`` makes the file, or says that speeds are shown when none is."""
    if log == "of other models":
        RateLog(rate_log_path).finish("local:box/a", None, tokens_out=100, seconds=3.0)

    main(["show", "--no-strict"], catalogue=sample_catalogue(), environ=OPENAI_ONLY)

    out = capsys.readouterr().out
    assert _row_of(out, "openai/gpt-6-sol")[-1] == "?"
    assert out.splitlines()[-1] == "speeds: none observed"
    assert rate_log_path.exists() == (log == "of other models")
