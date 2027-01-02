"""Guards on the catalogue snapshot bundled with the package."""

from __future__ import annotations

import json
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from emmykit import llm
from emmykit.llm import LLMConfig, LLMs, litellm_transport
from emmykit.llm.models_dev import parse_catalogue_file, validate_catalogue_file
from emmykit.llm.policy import (
    DEFAULT_POLICY_PATH,
    NotClearedError,
    apply_policy,
    judge,
    load_policy,
)
from emmykit.llm.refresh import (
    BENCHMARKS_SNAPSHOT_PATH,
    EPOCH_SNAPSHOT_PATH,
    SNAPSHOT_HOSTS,
    SNAPSHOT_PATH,
    load_catalogue,
    load_scores,
)
from emmykit.llm.scores import load_rule, scores_problems
from emmykit.llm.scores_data import (
    ScoresData,
    validate_benchmarks_file,
    validate_epoch_index_file,
)
from tests._helpers import clear_llm_settings
from tests._llm_server import reply, serve

_MAIN_HOSTS = {"openai", "anthropic", "mistral"}
_CLEARED_HOSTS = _MAIN_HOSTS | {"google"}


def _snapshot() -> dict[str, Any]:
    """Read the bundled snapshot."""
    data: dict[str, Any] = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    return data


def test_the_bundled_snapshot_is_valid_and_has_the_three_hosts() -> None:
    """Fails if the shipped file is truncated, malformed or lacks a main host."""
    data = _snapshot()
    validate_catalogue_file(data)
    assert _MAIN_HOSTS <= set(data["hosts"])


def test_strict_policy_leaves_only_cleared_rows_in_the_snapshot() -> None:
    """Fails if new data conflicts with the policy or empties a cleared host.

    Also fails if strict mode lets through a row whose host or lab is not
    allowlisted, or whose name is denied.
    """
    policy = load_policy(DEFAULT_POLICY_PATH)
    cat, _ = apply_policy(
        parse_catalogue_file(_snapshot(), layer="snapshot"), policy, strict=True
    )
    assert {entry.host for entry in cat.entries.values()} == _CLEARED_HOSTS
    for entry in cat.entries.values():
        assert entry.host in policy.cleared_hosts
        assert entry.lab in policy.cleared_labs
        assert judge(entry, policy).cleared


def test_the_bundled_rows_have_the_prices_of_long_prompts() -> None:
    """Fails if the source renames its tiers, and long prompts cost too little again."""
    rows = parse_catalogue_file(_snapshot(), layer="snapshot").entries.values()
    priced = {row.host for row in rows if row.price_tiers and not row.is_deprecated}
    assert {"openai", "google"} <= priced


def test_the_snapshot_is_loadable_as_the_last_layer(tmp_path: Path) -> None:
    """Fails if a first run with no cache and no network finds no usable models."""
    cat = load_catalogue(
        tmp_path / "empty",
        max_age=timedelta(hours=24),
        refresh="never",
        now=datetime.now(UTC),
    )
    assert cat.layer == "snapshot"
    assert _MAIN_HOSTS <= {entry.host for entry in cat.entries.values()}


@pytest.mark.parametrize("strict", [True, False])
def test_llms_selects_a_usable_model_from_the_snapshot(
    strict: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a first run picks a model that is not cleared or can't answer.

    Without strict mode the cheapest row is a prompt-injection classifier with
    a context of 512 tokens, so price alone must not decide.
    """

    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("tests must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(llm, "is_internet_available", lambda: True)
    clear_llm_settings(monkeypatch)
    hosts = parse_catalogue_file(_snapshot(), layer="snapshot").hosts
    assert set(hosts) == set(SNAPSHOT_HOSTS)
    for host in hosts.values():
        monkeypatch.setenv(host.env[0], "not-a-key")

    models = LLMs()
    models.apply_config(
        LLMConfig(
            only_cleared_models=strict,
            allow_local_models=False,
            availability_probe=False,
            catalogue_refresh="never",
            cache_dir=tmp_path / "empty",
            policy_path=DEFAULT_POLICY_PATH,
        )
    )

    assert models.describe_selection()["catalogue"]["layer"] == "snapshot"
    chosen = models.selected
    assert chosen is not None
    loaded_hosts = {facts["host"] for facts in models.model_info.values()}
    if strict:
        assert loaded_hosts == _CLEARED_HOSTS
        assert chosen.cleared
    else:
        assert loaded_hosts == set(SNAPSHOT_HOSTS)
        assert "price_unknown" not in chosen.meta
        assert min(chosen.input_cost_per_token, chosen.output_cost_per_token) > 0
        assert chosen.context_window >= 2_000


def test_strict_mode_with_an_old_litellm_refuses_google_if_it_is_redirected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a prompt for Google goes where a variable points.

    An old LiteLLM cannot be given Google's own address, so it must be refused.
    """
    monkeypatch.setattr(litellm_transport, "version", lambda name: "1.73.6")
    monkeypatch.setattr(llm, "is_internet_available", lambda: True)
    clear_llm_settings(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-key")
    models = LLMs()
    models.apply_config(
        LLMConfig(
            only_cleared_models=True,
            allow_local_models=False,
            availability_probe=False,
            catalogue_refresh="never",
            cache_dir=tmp_path / "empty",
            policy_path=DEFAULT_POLICY_PATH,
            rate_throttle=False,
        )
    )
    assert {facts["host"] for facts in models.model_info.values()} == {"google"}

    with serve(reply("openai", "DECOY")) as decoy:
        monkeypatch.setenv("GEMINI_API_BASE", decoy.url)
        with pytest.raises(NotClearedError, match="GEMINI_API_BASE"):
            models.complete("ping")
    assert decoy.received == []


def test_the_snapshot_ships_with_its_licence_notice() -> None:
    """Fails if the data is bundled without the MIT notice its licence requires."""
    notice = SNAPSHOT_PATH.with_name("THIRD_PARTY_NOTICES.md").read_text(
        encoding="utf-8"
    )
    text = " ".join(notice.split())
    assert SNAPSHOT_PATH.name in text
    assert "Copyright (c)" in text
    assert "Permission is hereby granted, free of charge," in text
    assert (
        "The above copyright notice and this permission notice shall be included"
        in text
    )
    assert 'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND' in text


def _scores_from_the_snapshots(cache_dir: Path) -> ScoresData:
    """Load the scores as a first run with no cache and no network does."""
    return load_scores(
        cache_dir,
        max_age=timedelta(hours=24),
        refresh="never",
        now=datetime.now(UTC),
        code_metrics=load_rule().code_metrics,
    )


def test_the_bundled_scores_snapshots_are_valid() -> None:
    """Fails if a shipped scores file is missing, truncated or of another format."""
    validate_epoch_index_file(
        json.loads(EPOCH_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    )
    validate_benchmarks_file(
        json.loads(BENCHMARKS_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    )


def test_the_scores_snapshots_are_loadable_as_the_last_layer(tmp_path: Path) -> None:
    """Fails if a first run with no cache and no network has no scores."""
    data = _scores_from_the_snapshots(tmp_path / "empty")

    assert data.epoch is not None
    assert data.benchmarks is not None
    assert data.epoch.layer == "snapshot"
    assert data.benchmarks.layer == "snapshot"


def test_the_scores_snapshots_give_the_packaged_rule_what_it_reads(
    tmp_path: Path,
) -> None:
    """Fails if a snapshot was cut short or reduced with other metrics.

    Also fails if two Epoch names collide or an alias target is gone.
    """
    rule = load_rule()
    data = _scores_from_the_snapshots(tmp_path / "empty")

    assert data.epoch is not None
    assert data.benchmarks is not None
    assert len(data.epoch.scores) >= 250
    assert len(rule.code_metrics) == 2
    for metric in rule.code_metrics:
        assert len(data.benchmarks.metrics.get(metric, {})) >= 20, metric.label
    assert scores_problems(data, rule) == []


def test_the_benchmarks_snapshot_holds_scores_for_the_rule_metrics_only() -> None:
    """Fails if third-party scores that the rule never reads are redistributed."""
    data = json.loads(BENCHMARKS_SNAPSHOT_PATH.read_text(encoding="utf-8"))

    assert [(m["name"], m["version"], m["variant"]) for m in data["metrics"]] == [
        ("DeepSWE", "1.1", None),
        ("Terminal-Bench", "4.1", "max effort"),
    ]
    assert len(data["other_metrics"]) > 10
    fields = {"name", "version", "variant", "dataset", "count"}
    assert all(set(metric) == fields for metric in data["other_metrics"])


def test_the_notice_credits_epoch_as_its_licence_asks() -> None:
    """Fails if Epoch's data is bundled without the attribution of CC BY 4.0."""
    notice = EPOCH_SNAPSHOT_PATH.with_name("THIRD_PARTY_NOTICES.md").read_text(
        encoding="utf-8"
    )
    text = " ".join(notice.split())
    for required in (
        EPOCH_SNAPSHOT_PATH.name,
        BENCHMARKS_SNAPSHOT_PATH.name,
        "Capabilities & benchmarking",
        "Epoch AI",
        "<https://epoch.ai/benchmarks>",
        "CC BY 4.0",
        "https://creativecommons.org/licenses/by/4.0/",
        "reduced to model names and index values",
        "`fetched_at`",
    ):
        assert required in text, required
