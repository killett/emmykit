"""The ranking that the bundled catalogue and scores give is stored and checked."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from emmykit.llm.refresh import SNAPSHOT_PATH
from emmykit.llm.scores import load_rule

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import llm_ranking

_SKILLS = ("general", "code")


def _stored() -> list[dict[str, Any]]:
    """Read the stored ranking."""
    data: list[dict[str, Any]] = json.loads(
        llm_ranking.FIXTURE_PATH.read_text(encoding="utf-8")
    )
    return data


def test_the_bundled_data_gives_the_stored_ranking() -> None:
    """Fails if a change in code, rule or bundled data changes any row's skill."""
    assert llm_ranking.compute_ranking() == _stored()


def test_the_ranking_has_the_current_chat_rows_of_every_default_host() -> None:
    """Fails if a deprecated, non-chat or other host's row is ranked, or one is lost.

    Also fails if the rows are not sorted by name.
    """
    hosts = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))["hosts"]
    expected = sorted(
        f"{host}/{model_id}"
        for host in ("openai", "anthropic", "mistral", "google", "xai", "groq")
        for model_id, fields in hosts[host]["models"].items()
        if fields.get("type") in (None, "chat")
        and "text" in fields.get("output", ["text"])
        and fields.get("status") != "deprecated"
        # Google's agents answer only through another API than the one for chat.
        and not (host == "google" and "deep-research" in model_id)
    )

    assert [row["name"] for row in llm_ranking.compute_ranking()] == expected


def test_every_skill_is_unknown_or_a_percentile_with_a_source() -> None:
    """Fails if a skill leaves 0 to 1, or unknown and "none" come apart."""
    for row in llm_ranking.compute_ranking():
        for skill in _SKILLS:
            value = row[f"{skill}_skill"]
            assert value is None or 0.0 <= value <= 1.0, row["name"]
            assert (row[f"{skill}_source"] == "none") is (value is None), row["name"]


def test_a_code_skill_names_the_rule_metric_that_gave_it() -> None:
    """Fails if a metric is missing, made up, or given without a skill."""
    labels = {metric.label for metric in load_rule().code_metrics}
    found = set()
    for row in llm_ranking.compute_ranking():
        assert (row["code_metric"] is None) is (row["code_skill"] is None), row["name"]
        found.add(row["code_metric"])

    assert found == {None, *labels}


def test_the_ranking_scores_at_least_thirty_rows() -> None:
    """Fails if name matching breaks and most rows lose their general skill."""
    scored = [
        row for row in llm_ranking.compute_ranking() if row["general_skill"] is not None
    ]

    assert len(scored) >= 30


def test_check_accepts_the_file_that_was_just_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if writing and checking disagree about the file's content."""
    target = tmp_path / "data" / "ranking.json"
    monkeypatch.setattr(llm_ranking, "FIXTURE_PATH", target)

    assert llm_ranking.main([]) == 0
    assert llm_ranking.main(["--check"]) == 0
    assert json.loads(target.read_text(encoding="utf-8")) == (
        llm_ranking.compute_ranking()
    )


@pytest.mark.parametrize("content", [None, "[]\n"], ids=["missing", "different"])
def test_check_exits_1_on_drift_and_leaves_the_file_alone(
    content: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if --check passes a stale or absent file, or rewrites it."""
    target = tmp_path / "ranking.json"
    if content is not None:
        target.write_text(content, encoding="utf-8")
    monkeypatch.setattr(llm_ranking, "FIXTURE_PATH", target)

    assert llm_ranking.main(["--check"]) == 1
    assert (target.read_text(encoding="utf-8") if target.exists() else None) == content
