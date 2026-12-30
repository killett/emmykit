"""Miniature models.dev and Epoch data shared by the LLM tests."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from typing import Any

from emmykit.llm.catalogue import Catalogue
from emmykit.llm.models_dev import parse_catalogue_file, reduce_models_dev
from emmykit.llm.scores import ScoreRule
from emmykit.llm.scores_data import (
    MetricId,
    ScoresData,
    parse_benchmarks_file,
    parse_epoch_index_file,
    reduce_benchmarks,
    reduce_epoch_index,
)

FETCHED = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


def _row(
    model_id: str,
    name: str,
    family: str,
    *,
    canonical: str | None = None,
    cost: tuple[float, float] | None = (2.0, 10.0),
    context: int = 200_000,
    output: int = 64_000,
    released: str = "2026-06-01",
    **extra: Any,
) -> dict[str, Any]:
    """Build one models.dev model row."""
    row: dict[str, Any] = {
        "id": model_id,
        "name": name,
        "family": family,
        "release_date": released,
        "modalities": {"input": ["text"], "output": ["text"]},
        "limit": {"context": context, "output": output},
        "open_weights": False,
        "temperature": True,
    }
    if canonical is not None:
        row["canonical_model_id"] = canonical
    if cost is not None:
        row["cost"] = {"input": cost[0], "output": cost[1]}
    row.update(extra)
    return row


def _host(
    host_id: str,
    name: str,
    env: str,
    npm: str,
    models: list[dict[str, Any]],
    **extra: Any,
) -> dict[str, Any]:
    """Build one models.dev provider entry."""
    return {
        "id": host_id,
        "name": name,
        "env": [env],
        "npm": npm,
        "models": {m["id"]: m for m in models},
        **extra,
    }


def models_dev_sample() -> dict[str, Any]:
    """Three real hosts and a mirror that re-hosts a model and supplies family evidence."""
    return {
        "openai": _host(
            "openai",
            "OpenAI",
            "OPENAI_API_KEY",
            "@ai-sdk/openai",
            [
                _row(
                    "gpt-6-sol",
                    "GPT-6 Sol",
                    "gpt-sol",
                    canonical="openai/gpt-6-sol",
                    cost=(5.0, 20.0),
                    context=1_000_000,
                ),
                _row(
                    "gpt-6-luna",
                    "GPT-6 Luna",
                    "gpt-luna",
                    canonical="openai/gpt-6-luna",
                    cost=(0.5, 2.0),
                ),
                _row("gpt-5-mini", "GPT-5 mini", "gpt-mini", cost=(0.25, 1.0)),
                _row(
                    "gpt-4o",
                    "GPT-4o",
                    "gpt",
                    canonical="openai/gpt-4o",
                    status="deprecated",
                ),
                _row(
                    "gpt-free",
                    "GPT Free",
                    "gpt-luna",
                    canonical="openai/gpt-free",
                    cost=None,
                ),
                _row(
                    "text-embedding-3-small",
                    "Embedding 3 small",
                    "text-embedding",
                    type="embedding",
                ),
            ],
        ),
        "anthropic": _host(
            "anthropic",
            "Anthropic",
            "ANTHROPIC_API_KEY",
            "@ai-sdk/anthropic",
            [
                _row(
                    "claude-sonnet-5-6",
                    "Claude Sonnet 5.6",
                    "claude-sonnet",
                    canonical="anthropic/claude-sonnet-5-6",
                    context=1_000_000,
                    temperature=False,
                ),
                _row(
                    "claude-haiku-5-5",
                    "Claude Haiku 5.5",
                    "claude-haiku",
                    canonical="anthropic/claude-haiku-5-5",
                    cost=(1.0, 5.0),
                ),
            ],
        ),
        "mistral": _host(
            "mistral",
            "Mistral",
            "MISTRAL_API_KEY",
            "@ai-sdk/mistral",
            [
                _row(
                    "mistral-large-4",
                    "Mistral Large 4",
                    "mistral-large",
                    canonical="mistral/mistral-large-4",
                    cost=(2.0, 6.0),
                ),
                _row(
                    "mistral-small-2603",
                    "Mistral Small 2603",
                    "mistral-small",
                    cost=(0.1, 0.3),
                ),
                _row(
                    "deepseek-v4-1-flash-1017",
                    "DeepSeek V4.1 Flash 1017",
                    "deepseek",
                    canonical="deepseek/deepseek-v4.1-flash-1017",
                    cost=(0.2, 0.4),
                ),
                _row(
                    "zai-glm-5-4",
                    "GLM-5.4",
                    "glm",
                    canonical="zhipuai/glm-5.4",
                    cost=(0.3, 0.9),
                ),
            ],
        ),
        "mirror": _host(
            "mirror",
            "Mirror",
            "MIRROR_API_KEY",
            "@ai-sdk/openai-compatible",
            [
                _row(
                    "claude-sonnet-5-6",
                    "Claude Sonnet 5.6",
                    "claude-sonnet",
                    canonical="anthropic/claude-sonnet-5-6",
                    cost=(2.2, 11.0),
                ),
                _row(
                    "gpt-5-mini-turbo",
                    "GPT-5 mini Turbo",
                    "gpt-mini",
                    canonical="openai/gpt-5-mini-turbo",
                ),
                _row(
                    "mistral-small-2512",
                    "Mistral Small 2512",
                    "mistral-small",
                    canonical="mistral/mistral-small-2512",
                ),
                _row("mystery-1", "Mystery 1", "mystery"),
            ],
            api="https://mirror.example/v1",
        ),
    }


def sample_catalogue() -> Catalogue:
    """The sample, reduced and parsed, as an in-memory catalogue."""
    return parse_catalogue_file(
        reduce_models_dev(models_dev_sample(), fetched_at=FETCHED), layer="memory"
    )


EPOCH_SAMPLE: dict[str, float] = {
    "Mistral Small 3.1": 100.0,
    "Claude Haiku 5": 110.0,
    "GPT-6 Luna": 120.0,
    "GPT-6 Sol": 150.0,
    "Claude Sonnet 5.6": 160.0,
}


def epoch_zip_sample(scores: Mapping[str, float] = EPOCH_SAMPLE) -> bytes:
    """Epoch's benchmark archive in miniature, with one unrelated member."""
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(["Model", "Display name", "eci", "date", "Organization"])
    for number, (name, value) in enumerate(scores.items()):
        writer.writerow([f"model-{number}", name, value, "2026-06-01", "Some Lab"])
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("epoch_capabilities_index/eci_scores.csv", table.getvalue())
        archive.writestr("benchmarks/unrelated.csv", "Display name,eci\nIntruder,999\n")
    return buffer.getvalue()


# The metrics of the accepted rule, in the rule's order.
TB_MAX = MetricId("Terminal-Bench", "4.1", "max effort")
DEEP_SWE = MetricId("DeepSWE", "1.1")
METRICS = (TB_MAX, DEEP_SWE)


def _item(
    name: str,
    score: float,
    version: str | None = None,
    variant: str | None = None,
    source: str = "https://www.tbench.ai/a",
) -> dict[str, Any]:
    """Build one models.dev benchmark item."""
    item: dict[str, Any] = {"name": name, "score": score, "source": source}
    if version is not None:
        item["version"] = version
    if variant is not None:
        item["variant"] = variant
    return item


def _tb(
    score: float,
    variant: str = "max effort",
    source: str = "https://www.tbench.ai/a",
) -> dict[str, Any]:
    """A Terminal-Bench 4.1 item."""
    return _item("Terminal-Bench", score, "4.1", variant, source)


def _ds(score: float) -> dict[str, Any]:
    """A DeepSWE 1.1 item."""
    return _item("DeepSWE", score, "1.1")


def models_json_sample() -> dict[str, Any]:
    """models.dev's ``models.json`` in miniature."""
    rows: list[tuple[str, str, str, str, list[dict[str, Any]]]] = [
        (
            "openai/gpt-6-sol",
            "GPT-6 Sol",
            "gpt-sol",
            "2026-06-01",
            [
                _tb(60.0),
                _tb(55.0, source="https://openai.com/a"),
                _tb(99.0, source="https://artificialanalysis.ai/a"),
            ],
        ),
        ("openai/gpt-6-luna", "GPT-6 Luna", "gpt-luna", "2026-06-01", [_tb(30.0)]),
        ("openai/gpt-5-luna", "GPT-5 Luna", "gpt-luna", "2025-12-01", [_tb(20.0)]),
        (
            "anthropic/claude-sonnet-5-6",
            "Claude Sonnet 5.6",
            "claude-sonnet",
            "2026-06-01",
            [_tb(60.0), _ds(70.0), _item("SWE-Bench Pro", 50.0)],
        ),
        (
            "anthropic/claude-haiku-5",
            "Claude Haiku 5",
            "claude-haiku",
            "2026-01-15",
            [_ds(40.0)],
        ),
        (
            "mistral/mistral-large-4",
            "Mistral Large 4",
            "mistral-large",
            "2026-06-01",
            [_ds(50.0), _tb(80.0, "xhigh effort")],
        ),
        (
            "mistral/mistral-small-3-1",
            "Mistral Small 3.1 24B",
            "mistral-small",
            "2025-03-17",
            [],
        ),
        (
            "zhipuai/glm-5.4",
            "GLM-5.4",
            "glm",
            "2026-06-01",
            [_tb(45.0), _tb(46.0, source="https://data.openrouter.ai/a")],
        ),
    ]
    return {
        key: {
            "name": name,
            "family": family,
            "release_date": released,
            "benchmarks": items,
        }
        for key, name, family, released, items in rows
    }


def full_models_json_sample() -> dict[str, Any]:
    """The ``models.json`` sample with enough models for each rule metric.

    The added scores are placed so that every model of the small sample keeps
    its percentile: 13 models have a Terminal-Bench score and 9 a DeepSWE one.
    """
    added = [
        *map(_tb, (25.0, 28.0, 35.0, 40.0, 50.0, 55.0, 60.0, 60.0)),
        *map(_ds, (42.0, 44.0, 46.0, 55.0, 60.0, 65.0)),
    ]
    fillers = {
        f"filler/model-{number}": {"name": f"Filler {number}", "benchmarks": [item]}
        for number, item in enumerate(added)
    }
    return {**models_json_sample(), **fillers}


def sample_scores(
    document: Mapping[str, Any] | None = None,
    epoch: Mapping[str, float] = EPOCH_SAMPLE,
    metrics: Collection[MetricId] | None = None,
    fetched_at: datetime = FETCHED,
) -> ScoresData:
    """Both scores documents, reduced and parsed, as an in-memory copy.

    Args:
        document: A ``models.json`` to reduce in place of the full sample.
        epoch: Epoch's scores to reduce in place of the sample's.
        metrics: The rule metrics to reduce for; ``None`` means the sample rule's.
        fetched_at: When both documents were fetched.
    """
    if document is None:
        document = full_models_json_sample()
    if metrics is None:
        metrics = METRICS
    return ScoresData(
        epoch=parse_epoch_index_file(
            reduce_epoch_index(epoch_zip_sample(epoch), fetched_at=fetched_at),
            layer="memory",
        ),
        benchmarks=parse_benchmarks_file(
            reduce_benchmarks(
                json.dumps(document).encode(),
                code_metrics=metrics,
                fetched_at=fetched_at,
            ),
            layer="memory",
        ),
    )


def sample_rule() -> ScoreRule:
    """The accepted rule: Terminal-Bench, then DeepSWE, and the one alias."""
    return ScoreRule(
        code_metrics=METRICS,
        general_aliases={"Mistral Small 3.1 24B": "Mistral Small 3.1"},
        source="sample",
    )
