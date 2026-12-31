"""Helpers shared by more than one test module."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import emmykit
from emmykit.palette import Palette

SRC_DIR = Path(emmykit.__file__).resolve().parents[1]

# An uppercase #RRGGBB colour, the form every palette colour is stored in.
HEX_RE = re.compile(r"^#[0-9A-F]{6}$")


def all_palette_colors(pal: Palette) -> list[str]:
    """Return every colour a palette carries: series colours plus roles."""
    return [*pal.series, pal.background, pal.foreground, pal.grid]


def run_python(
    code: str, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run `code` in a fresh interpreter that imports this checkout of emmykit.

    Args:
        code: Python source passed to `python -c`.
        extra_env: Environment variables to set for it, on top of this process's own.

    Returns:
        The completed process, with text stdout and stderr captured.
    """
    path = [str(SRC_DIR), *filter(None, [os.environ.get("PYTHONPATH")])]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path), **(extra_env or {})}
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=120,
    )


def clear_llm_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the variables of the developer's shell that change what the LLM code does.

    Those are the settings of `emmykit.llm`, and what decides where requests go and
    with which key and headers. Call it before the test sets variables of its own.
    """
    for name in list(os.environ):
        if (
            name.startswith("EMMYKIT_LLM_")
            or name in ("LLM_MODEL_SCORES_JSON", "OPENAI_CUSTOM_HEADERS")
            # The last also stands for USE_LITELLM_PROXY, and programs read both https_proxy and HTTPS_PROXY.
            or name.upper().endswith(("_API_KEY", "BASE_URL", "API_BASE", "_PROXY"))
        ):
            monkeypatch.delenv(name)


def logged_errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the messages logged at ERROR level."""
    return [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]


@contextmanager
def unconfigured_logging() -> Iterator[logging.Logger]:
    """Give the root logger the state it has in a program that never set up logging.

    Use it inside the test, not in a fixture: pytest adds its own root handlers
    after the fixtures have run.
    """
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    root.handlers = []
    root.setLevel(logging.WARNING)
    try:
        yield root
    finally:
        for handler in root.handlers:
            if handler not in saved_handlers:
                handler.close()
        root.handlers = saved_handlers
        root.setLevel(saved_level)
