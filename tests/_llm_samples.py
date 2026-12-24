"""Miniature models.dev data shared by the LLM tests."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from emmykit.llm.catalogue import Catalogue
from emmykit.llm.models_dev import parse_catalogue_file, reduce_models_dev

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
