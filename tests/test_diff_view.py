"""`my_diff`: which lines it shows, under which numbers, and in which colour."""

from __future__ import annotations

import logging
import re

import pytest

from emmykit.diff_view import my_diff

# A colour code no default uses, so its appearance proves the argument was honoured.
ADDED = "\x1b[95m"


@pytest.mark.parametrize("diff_choice", [0, 1])
def test_a_purely_added_line_uses_added_color(
    diff_choice: int, caplog: pytest.LogCaptureFixture
) -> None:
    """A line present only in the new text is drawn in added_color.

    Fails if pure additions are hard-coded to red, the deleted-line default.
    """
    caplog.set_level(logging.INFO)

    my_diff("a\nb\n", "a\nb\nnew line\n", "f.txt", diff_choice=diff_choice, added_color=ADDED)

    added = [r.getMessage() for r in caplog.records if "new line" in r.getMessage()]
    assert len(added) == 1
    assert f"{ADDED}new line" in added[0]


def _shown(
    caplog: pytest.LogCaptureFixture, orig: str, changed: str, diff_choice: int
) -> list[str]:
    """Return the lines that `my_diff` prints for two texts, without their colours."""
    caplog.set_level(logging.INFO)
    my_diff(orig, changed, "f.txt", diff_choice=diff_choice)
    return [re.sub(r"\x1b\[\d+m", "", r.getMessage()) for r in caplog.records]


@pytest.mark.parametrize("diff_choice", [0, 1])
@pytest.mark.parametrize("line", ["-- sql comment", "---", "--flag"])
def test_a_deleted_line_that_starts_with_two_dashes_is_shown(
    line: str, diff_choice: int, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the line passes for the header "--- f.txt": it is lost, and "two" gets its number."""
    shown = _shown(caplog, f"one\n{line}\ntwo\nthree\n", "one\nthree\n", diff_choice)
    assert shown == [f"< 2: {line}", "< 3: two"]


@pytest.mark.parametrize("diff_choice", [0, 1])
@pytest.mark.parametrize("line", ["++i;", "+++"])
def test_an_added_line_that_starts_with_two_pluses_is_shown(
    line: str, diff_choice: int, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the line passes for the header "+++ f.txt": it is lost, and "two" gets its number."""
    shown = _shown(caplog, "one\nthree\n", f"one\n{line}\ntwo\nthree\n", diff_choice)
    assert shown == [f"> 2: {line}", "> 3: two"]


def test_the_context_after_such_a_line_keeps_its_number(caplog: pytest.LogCaptureFixture) -> None:
    """Fails if a deleted line that starts with "--" is not counted, so that "three" is called line 2."""
    shown = _shown(caplog, "one\n-- sql comment\nthree\n", "one\nthree\n", diff_choice=2)
    assert shown == ["  1: one", "< 2: -- sql comment", "  3: three"]


@pytest.mark.parametrize("diff_choice", [0, 1, 2])
def test_equal_texts_show_nothing(diff_choice: int, caplog: pytest.LogCaptureFixture) -> None:
    """Fails if skipping the file headers breaks on a diff that has none, or an unchanged line is shown."""
    assert _shown(caplog, "one\n-- two\n", "one\n-- two\n", diff_choice) == []
