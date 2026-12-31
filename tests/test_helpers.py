"""The shared test helpers that many tests rely on without checking them."""

from __future__ import annotations

import os
import re

import pytest

from emmykit import llm
from tests._helpers import clear_llm_settings

# What the package's documentation says it reads, so that a new variable is covered too.
_DOCUMENTED = re.findall(r"^    ([A-Z]+(?:_[A-Z]+)+)  ", llm.__doc__ or "", re.MULTILINE)


def test_the_documented_variables_are_found() -> None:
    """Fails if the documentation changes its form, so that the test below checks none of them."""
    assert {"EMMYKIT_LLM_POLICY", "LLM_MODEL_SCORES_JSON"} <= set(_DOCUMENTED)


@pytest.mark.parametrize(
    "name",
    [
        *_DOCUMENTED,
        # Where requests go, and with which key and headers.
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_CUSTOM_HEADERS",
        "VLLM_BASE_URL",
        "USE_LITELLM_PROXY",
        "HTTPS_PROXY",
        "https_proxy",
        "all_proxy",
    ],
)
def test_a_setting_of_the_shell_does_not_reach_a_test(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a value in the developer's shell decides whether the LLM tests pass."""
    monkeypatch.setenv(name, "from the shell")
    clear_llm_settings(monkeypatch)
    assert name not in os.environ


def test_other_variables_stay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if more is removed than settings, such as the temp cache folder that conftest.py sets."""
    monkeypatch.setenv("EMMYKIT_SOMETHING_ELSE", "kept")
    before = os.environ["XDG_CACHE_HOME"]
    clear_llm_settings(monkeypatch)
    assert os.environ["EMMYKIT_SOMETHING_ELSE"] == "kept"
    assert os.environ["XDG_CACHE_HOME"] == before
