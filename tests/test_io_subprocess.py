"""`my_popen` against real child processes, and `my_fopen`'s encoding fallbacks."""

from __future__ import annotations

import codecs
import logging
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from emmykit.diff_view import is_python_script
from emmykit.extensions import TEXT_ENCODINGS, TEXT_ENCODINGS_SET
from emmykit.io_subprocess import MyPopenResult, my_fopen, my_popen
from emmykit.logging_utils import fallback_logging_config
from tests._helpers import unconfigured_logging


def _run_with_deadline(command: list[str], seconds: float) -> MyPopenResult | None:
    """Run `my_popen` in a daemon thread; return None if it hasn't finished in time."""
    results: list[MyPopenResult] = []
    worker = threading.Thread(
        target=lambda: results.append(my_popen(command, suppress_info=True)), daemon=True
    )
    worker.start()
    worker.join(seconds)
    return results[0] if results else None


def test_output_that_is_not_utf8_neither_hangs_nor_is_lost() -> None:
    """A byte that isn't valid text becomes U+FFFD; everything after it still arrives.

    Fails, by hanging, if the reader thread dies on the bad byte: nothing then
    drains the pipe, the child blocks once it fills, and `wait()` never returns.
    """
    child = (
        "import sys\n"
        "sys.stdout.buffer.write(b'\\xff\\n' + b'a' * 200_000 + b'\\n')\n"
        "sys.stderr.buffer.write(b'\\xfe\\n')\n"
    )

    result = _run_with_deadline([sys.executable, "-c", child], seconds=15)

    assert result is not None, "my_popen hung"
    assert result.returncode == 0
    assert result.stdout == "\ufffd\n" + "a" * 200_000 + "\n"
    assert result.stderr == "\ufffd\n"


class _TouchWhenSeen(logging.Handler):
    """Creates a file as soon as a certain message is logged."""

    def __init__(self, message: str, path: Path) -> None:
        """Wait for `message`, then create `path`."""
        super().__init__()
        self.message = message
        self.path = path

    def emit(self, record: logging.LogRecord) -> None:
        """Create the file if this is the message."""
        if record.getMessage() == self.message:
            self.path.touch()


def test_a_python_child_is_logged_while_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A line that a Python script prints without a flush is logged before the script ends.

    The child waits for a file that appears once its line is logged. Fails, with
    the child's own message, if the child keeps the line in its buffer.
    """
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    seen = tmp_path / "seen"
    child = (
        "import pathlib, sys, time\n"
        "print('first line')\n"
        "deadline = time.monotonic() + 5\n"
        f"while not pathlib.Path({str(seen)!r}).exists():\n"
        "    if time.monotonic() > deadline: sys.exit('not logged while running')\n"
        "    time.sleep(0.01)\n"
    )

    with unconfigured_logging() as root:
        root.addHandler(_TouchWhenSeen("first line", seen))
        root.setLevel(logging.INFO)
        result = my_popen([sys.executable, "-c", child])

    assert (result.returncode, result.stderr) == (0, "")


def test_the_child_gets_the_environment_of_the_program(monkeypatch: pytest.MonkeyPatch) -> None:
    """The child sees the program's variables, and the program's own buffering choice.

    Fails if the environment is replaced instead of extended, or if a
    PYTHONUNBUFFERED that the user set (empty means "do buffer") is overwritten.
    """
    monkeypatch.setenv("EMMYKIT_TEST_VARIABLE", "kept")
    monkeypatch.setenv("PYTHONUNBUFFERED", "")
    child = "import os; print([os.environ.get(n) for n in ('EMMYKIT_TEST_VARIABLE', 'PYTHONUNBUFFERED')])"

    result = my_popen([sys.executable, "-c", child], suppress_info=True)

    assert result.stdout == "['kept', '']\n"


# --- my_fopen: which encoding wins -------------------------------------------

def test_text_encodings_is_the_short_text_only_list() -> None:
    """UTF-8 (BOM-aware), UTF-16, CP1252, then latin-1 last; no non-text codecs."""
    assert TEXT_ENCODINGS == ("utf-8-sig", "utf-16", "cp1252", "latin-1")
    assert TEXT_ENCODINGS_SET == frozenset(TEXT_ENCODINGS)


HELLO = "héllo €\n"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (codecs.BOM_UTF8 + HELLO.encode("utf-8"), HELLO),
        (HELLO.encode("utf-8"), HELLO),
        (codecs.BOM_UTF16_LE + HELLO.encode("utf-16-le"), HELLO),
        (codecs.BOM_UTF16_BE + HELLO.encode("utf-16-be"), HELLO),
        # Even length and no BOM: it also decodes as (meaningless) UTF-16.
        ("naïve “café” — €5\n".encode("cp1252"), "naïve “café” — €5\n"),
        # 0x81 is undefined in CP1252, so only latin-1 can read it.
        (b"a\x81b\n", "a\x81b\n"),
    ],
    ids=["utf-8-bom", "utf-8", "utf-16-le-bom", "utf-16-be-bom", "cp1252", "latin-1"],
)
def test_my_fopen_picks_the_right_encoding(tmp_path: Path, raw: bytes, expected: str) -> None:
    """Each kind of file comes back as the text that was written, with any BOM removed."""
    path = tmp_path / "f.txt"
    path.write_bytes(raw)

    assert my_fopen(path, suppress_errors=True) == expected


# --- a quiet call is quiet, and says nothing about the rest of the program ----

def _quiet_fopen(folder: Path) -> None:
    """Read a missing file, asking for no error messages."""
    assert my_fopen(folder / "missing.txt", suppress_errors=True) is None


def _quiet_popen(folder: Path) -> None:
    """Run a command, asking for no messages about it."""
    assert my_popen([sys.executable, "-c", ""], suppress_info=True).success


def _silent_popen(folder: Path) -> None:
    """Run a command that can't start, asking for no messages of any kind."""
    missing = str(folder / "no-such-command")
    assert my_popen([missing], suppress_info=True, suppress_error=True).returncode == -1


def _is_python_script(folder: Path) -> None:
    """Ask about an executable without an extension, which reads it quietly."""
    script = folder / "tool"
    script.write_text("")
    script.chmod(0o755)
    assert is_python_script(script) is False


QUIET_CALLS = [_quiet_fopen, _quiet_popen, _silent_popen, _is_python_script]


@pytest.mark.parametrize("quiet_call", QUIET_CALLS)
def test_a_quiet_first_call_does_not_silence_the_program(
    tmp_path: Path, quiet_call: Callable[[Path], None]
) -> None:
    """After a quiet call, the next function that sets up logging still gets INFO.

    Fails if the call puts its own wish for silence on the root logger, or
    installs a root handler, which makes the later fallback a no-op.
    """
    with unconfigured_logging() as root:
        quiet_call(tmp_path)
        fallback_logging_config()

        assert root.level == logging.INFO


@pytest.mark.parametrize("quiet_call", QUIET_CALLS)
def test_a_quiet_first_call_prints_nothing(
    tmp_path: Path, quiet_call: Callable[[Path], None], capsys: pytest.CaptureFixture[str]
) -> None:
    """Without logging set up, the messages that a call suppresses are not shown.

    Fails if the call sets up logging at INFO, which shows them as INFO lines.
    """
    with unconfigured_logging():
        quiet_call(tmp_path)

    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("suppress_errors", "level"), [(False, logging.ERROR), (True, logging.INFO)]
)
def test_my_fopen_logs_a_suppressed_error_as_info(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, suppress_errors: bool, level: int
) -> None:
    """In a program with logging set up, the message is there at the documented level.

    Fails if suppressing drops the message, or stops lowering its level.
    """
    missing = tmp_path / "missing.txt"
    with caplog.at_level(logging.INFO):
        my_fopen(missing, suppress_errors=suppress_errors)

    assert caplog.record_tuples == [("root", level, f"File does not exist: {missing}")]
