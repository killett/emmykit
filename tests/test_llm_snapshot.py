"""Guards on the catalogue snapshot bundled with the package."""

from __future__ import annotations

import json
import os
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from emmykit import llm
from emmykit.llm import LLMConfig, LLMs
from emmykit.llm.models_dev import parse_catalogue_file, validate_catalogue_file
from emmykit.llm.policy import DEFAULT_POLICY_PATH, apply_policy, judge, load_policy
from emmykit.llm.refresh import SNAPSHOT_HOSTS, SNAPSHOT_PATH, load_catalogue

_MAIN_HOSTS = {"openai", "anthropic", "mistral"}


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
    """Fails if new data conflicts with the policy or empties a main host.

    Also fails if strict mode lets through a row whose host or lab is not
    allowlisted, or whose name is denied.
    """
    policy = load_policy(DEFAULT_POLICY_PATH)
    cat, _ = apply_policy(
        parse_catalogue_file(_snapshot(), layer="snapshot"), policy, strict=True
    )
    assert _MAIN_HOSTS <= {entry.host for entry in cat.entries.values()}
    for entry in cat.entries.values():
        assert entry.host in policy.cleared_hosts
        assert entry.lab in policy.cleared_labs
        assert judge(entry, policy).cleared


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
    monkeypatch.delenv("LLM_MODEL_SCORES_JSON", raising=False)
    for variable in list(os.environ):
        if variable.endswith(("BASE_URL", "API_BASE")):
            monkeypatch.delenv(variable)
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
        assert loaded_hosts == _MAIN_HOSTS
        assert chosen.cleared
    else:
        assert loaded_hosts == set(SNAPSHOT_HOSTS)
        assert "price_unknown" not in chosen.meta
        assert min(chosen.input_cost_per_token, chosen.output_cost_per_token) > 0
        assert chosen.context_window >= 2_000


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
