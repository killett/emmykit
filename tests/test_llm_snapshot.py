"""Guards on the catalogue snapshot bundled with the package."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from emmykit.llm.models_dev import parse_catalogue_file, validate_catalogue_file
from emmykit.llm.policy import DEFAULT_POLICY_PATH, apply_policy, judge, load_policy
from emmykit.llm.refresh import SNAPSHOT_PATH, load_catalogue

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
