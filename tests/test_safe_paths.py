"""`ensure_file`: what it says about an empty file."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from emmykit.safe_paths import ensure_file, safe_exists


def test_empty_file_warning_names_the_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The warning reads "File is empty: <path>", with no leftover debugging marker."""
    path = tmp_path / "empty.txt"
    path.touch()
    caplog.set_level(logging.WARNING)

    assert ensure_file(path) == path

    assert [r.getMessage() for r in caplog.records] == [f"File is empty: {os.fspath(path)}"]


def test_empty_file_error_names_the_file(tmp_path: Path) -> None:
    """With raise_on_empty, the ValueError reads "File is empty: <path>"."""
    path = tmp_path / "empty.txt"
    path.touch()

    with pytest.raises(ValueError) as excinfo:
        ensure_file(path, raise_on_empty=True)

    assert str(excinfo.value) == f"File is empty: {os.fspath(path)}"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can open any folder")
def test_a_file_in_a_locked_folder_is_not_called_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails on Python 3.14 if `Path.exists()` is asked: there it is False for every OSError.

    `os.path.exists()` has always worked that way, and stands in for it on older versions.
    """
    monkeypatch.setattr(Path, "exists", lambda self, **_: os.path.exists(self))
    folder = tmp_path / "locked"
    folder.mkdir()
    (folder / "file").write_text("text")
    folder.chmod(0)
    try:
        assert safe_exists(folder / "file") is True
    finally:
        folder.chmod(0o700)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("plain", True), ("missing", False), ("plain/below", False), ("loop", False), ("a\0b", False)],
)
def test_what_exists_and_what_does_not(name: str, expected: bool, tmp_path: Path) -> None:
    """Fails if a path that leads nowhere raises, or passes for a file that can't be looked at."""
    (tmp_path / "plain").write_text("text")
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    assert safe_exists(tmp_path / name) is expected
