"""`logging_utils`: caller names for log messages, `configure_logging` and its handlers."""

from __future__ import annotations

import datetime
import logging
import os
import re
import sys
from pathlib import Path

import pytest

from emmykit.files import verify_script
from emmykit.lint import run_flake8, run_mypy
from emmykit.logging_utils import (
    MaxLevelFilter,
    MemoryHandler,
    configure_logging,
    fallback_logging_config,
    print_all_errors,
    return_method_name,
)
from emmykit.options import Options
from emmykit.safe_paths import ensure_file
from emmykit.system import detect_country
from tests._helpers import run_python, unconfigured_logging


def plain_function() -> str:
    """Return this function's name as `return_method_name` sees it."""
    return return_method_name()


def outer_function() -> str:
    """Return the name of a function defined inside this one."""
    def inner() -> str:
        """Report its own name."""
        return return_method_name()

    return inner()


def caller_of_helper() -> str:
    """Ask a helper for *this* function's name, one frame up."""
    return _helper_one_level_down()


def _helper_one_level_down() -> str:
    """Return the name of whoever called this helper."""
    return return_method_name(levels_up=2)


class Widget:
    """A class with one of each kind of method."""

    def method(self) -> str:
        """Report an instance method's name."""
        return return_method_name()

    @classmethod
    def class_method(cls) -> str:
        """Report a classmethod's name."""
        return return_method_name()

    @staticmethod
    def static_method() -> str:
        """Report a staticmethod's name."""
        return return_method_name()


def test_names_each_kind_of_caller() -> None:
    """Functions by name; methods of every kind as Class.method; nested without <locals>."""
    assert plain_function() == "plain_function"
    assert outer_function() == "outer_function.inner"
    assert Widget().method() == "Widget.method"
    assert Widget.class_method() == "Widget.class_method"
    assert Widget.static_method() == "Widget.static_method"


def test_levels_up_names_a_caller_further_up() -> None:
    """levels_up=2 skips the helper and names the function that called it."""
    assert caller_of_helper() == "caller_of_helper"


# --- configure_logging and MaxLevelFilter -------------------------------------

def test_configure_logging_keeps_existing_handlers_when_log_files_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the second log file can't be opened, nothing changes and the first is closed.

    Fails if the root handlers are cleared before the files are opened, which
    leaves the program with no logging at all, or if the first file is leaked.
    """
    opened: list[logging.FileHandler] = []

    class SecondFails(logging.FileHandler):
        """A FileHandler whose second construction fails, like a full disk."""

        def __init__(self, filename: str, *args: object, **kwargs: object) -> None:
            if opened:
                raise OSError(28, "No space left on device")
            super().__init__(filename, *args, **kwargs)  # type: ignore[arg-type]
            opened.append(self)

    monkeypatch.setattr(logging, "FileHandler", SecondFails)
    with unconfigured_logging() as root:
        sentinel = logging.NullHandler()  # the one handler that the program had set up
        root.addHandler(sentinel)

        assert configure_logging("demo", logdir=tmp_path) is None
        assert root.handlers == [sentinel]
    assert opened[0].stream is None  # closed


def test_max_level_filter_is_a_complete_logging_filter() -> None:
    """It initializes logging.Filter, so it has a name, and it passes records up to its level."""
    flt = MaxLevelFilter(logging.WARNING)
    warning = logging.LogRecord("x", logging.WARNING, __file__, 1, "w", None, None)
    error = logging.LogRecord("x", logging.ERROR, __file__, 1, "e", None, None)

    assert flt.name == ""
    assert flt.filter(warning) and not flt.filter(error)


def _log_files(folder: Path) -> dict[str, str]:
    """Return the text of each file in a log folder, by name."""
    return {path.name: path.read_text(encoding="utf-8") for path in folder.iterdir()}


class _FrozenClock(datetime.datetime):
    """A clock that stands still, so that every run starts in the same second."""

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> _FrozenClock:
        """Return 2026-01-02 03:04:05."""
        return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)


def test_each_level_goes_to_its_files_and_to_one_console_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every message is on the console once, whatever its level, and in the right files.

    Level 35 lies between WARNING and ERROR. Fails if a level reaches neither
    stdout nor stderr, or both, or if a file or the memory takes other levels.
    """
    monkeypatch.setattr(datetime, "datetime", _FrozenClock)
    with unconfigured_logging():
        memory = configure_logging("demo", rawlog=True, logdir=tmp_path)
        assert memory is not None
        for level, name in [(10, "debug"), (20, "info"), (30, "warning"), (35, "between"),
                            (40, "error"), (50, "critical")]:
            logging.log(level, name)

    assert capsys.readouterr() == ("info\nwarning\nbetween\n", "error\ncritical\n")
    assert _log_files(tmp_path) == {
        ".demo-log-20260102-030405.out": "info\nwarning\nbetween\nerror\ncritical\n",
        ".demo-log-20260102-030405.err": "warning\nbetween\nerror\ncritical\n",
    }
    assert memory.logs == ["error", "critical"]


def test_a_fallback_line_carries_the_time_to_the_second_and_the_level(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a line loses its time or level, or the time gains the milliseconds of the configured format."""
    with unconfigured_logging():
        fallback_logging_config()
        logging.info("hello")

    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d - INFO - hello\n", capsys.readouterr().err)


def test_a_configured_line_carries_the_time_to_the_millisecond_and_the_level(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if a line of the files, the console or the memory loses its time or level, or its milliseconds."""
    with unconfigured_logging():
        memory = configure_logging("demo", logdir=tmp_path)
        assert memory is not None
        logging.error("hello")

    line = r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} - ERROR - hello"
    [in_err_file] = [text for name, text in _log_files(tmp_path).items() if name.endswith(".err")]
    assert re.fullmatch(line + "\n", in_err_file)
    assert re.fullmatch(line + "\n", capsys.readouterr().err)
    assert len(memory.logs) == 1
    assert re.fullmatch(line, memory.logs[0])


def test_print_all_errors_repeats_the_captured_errors_in_order(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The errors come out after the heading, first one first."""
    memory = MemoryHandler()
    for name in ("first", "second"):
        memory.handle(logging.LogRecord("x", logging.ERROR, __file__, 1, name, None, None))

    print_all_errors(memory)

    assert capsys.readouterr().out.splitlines()[-3:] == [
        "All Error messages from above:", "first", "second"
    ]


def test_a_malformed_message_does_not_stop_the_program(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A message that can't be formatted is reported, as other handlers do; later ones are kept.

    Fails if MemoryHandler lets the TypeError out of `logging.error()`, which
    ends the program because of a typing error in a log message.
    """
    with unconfigured_logging() as root:
        memory = MemoryHandler()
        root.addHandler(memory)

        logging.error("bad %s %s", "argument")
        logging.error("good %s", "argument")

    assert memory.logs == ["good argument"]
    report = capsys.readouterr().err
    assert "--- Logging error ---" in report
    assert "Message: 'bad %s %s'" in report


@pytest.mark.parametrize("problem", ["a file is in the way", "the working directory is gone"])
def test_configure_logging_survives_a_folder_it_cannot_make(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    problem: str,
) -> None:
    """Without a log folder it says so, returns None, and still logs to the console.

    Fails if the OSError reaches the program, or if INFO messages are lost for
    the rest of the run because nothing set up the console.
    """
    logdir: Path | str
    if problem == "a file is in the way":
        (tmp_path / "file").write_text("")
        logdir = tmp_path / "file" / "logs"
    else:
        (tmp_path / "gone").mkdir()
        monkeypatch.chdir(tmp_path / "gone")
        (tmp_path / "gone").rmdir()
        logdir = ""  # the default, ./logs

    with unconfigured_logging():
        assert configure_logging("demo", rawlog=True, logdir=logdir) is None
        logging.info("still here")

    out, err = capsys.readouterr()
    assert out.startswith("Failed to create log files: ")
    assert err == "still here\n"


def test_print_all_errors_accepts_the_none_of_a_failed_setup(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The last line of a script works whatever `configure_logging` returned.

    Fails, with an AttributeError at the end of a long run, if None is not expected.
    """
    print_all_errors(None)

    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("name", ["DEBUG", "debug", "Debug"])
def test_a_level_name_may_be_in_any_case(tmp_path: Path, name: str) -> None:
    """Both functions that take a level take its name as people type it."""
    with unconfigured_logging() as root:
        configure_logging("demo", log_level=name, logdir=tmp_path)
        assert root.level == logging.DEBUG
    with unconfigured_logging() as root:
        fallback_logging_config(name)
        assert root.level == logging.DEBUG


def test_a_level_name_registered_in_lower_case_still_works(tmp_path: Path) -> None:
    """A program's own level name is taken as it is before its case is changed.

    Fails if every name is put in upper case, which would make this one unknown.
    """
    logging.addLevelName(7, "emmykit-test-level")
    with unconfigured_logging() as root:
        configure_logging("demo", log_level="emmykit-test-level", logdir=tmp_path)
        assert root.level == 7


def test_an_unknown_level_raises_before_anything_changes(tmp_path: Path) -> None:
    """The mistake is reported with logging as it was and no log files made.

    Fails if the level is looked at only after the old handlers are gone, which
    leaves a program that catches the error with no logging at all.
    """
    with unconfigured_logging() as root:
        existing = logging.NullHandler()
        root.addHandler(existing)

        with pytest.raises(ValueError, match="Unknown level: 'loud'"):
            configure_logging("demo", log_level="loud", logdir=tmp_path / "logs")

        assert root.handlers == [existing]
        assert root.level == logging.WARNING
    assert not (tmp_path / "logs").exists()


def test_runs_that_start_in_the_same_second_keep_separate_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second and third runs get a number; each pair of files is one run's own.

    Fails if a run opens files that exist, which mixes the messages of two jobs.
    """
    monkeypatch.setattr(datetime, "datetime", _FrozenClock)
    for run in ("one", "two", "three"):
        with unconfigured_logging():
            configure_logging("demo", rawlog=True, logdir=tmp_path)
            logging.warning(run)

    stem = ".demo-log-20260102-030405"
    assert _log_files(tmp_path) == {
        f"{stem}{number}{suffix}": f"{run}\n"
        for number, run in [("", "one"), ("-1", "two"), ("-2", "three")]
        for suffix in (".out", ".err")
    }


def test_a_file_name_that_is_not_text_still_reaches_the_log_files(tmp_path: Path) -> None:
    """Python's stand-in for an undecodable byte is written as an escape.

    Fails if the files are opened with strict errors: the whole message is then
    missing from them.
    """
    with unconfigured_logging():
        configure_logging("demo", rawlog=True, logdir=tmp_path)
        logging.error("cannot read %s", "caf\udce9.nc")

    assert list(_log_files(tmp_path).values()) == ["cannot read caf\\udce9.nc\n"] * 2


def test_log_files_are_utf8_whatever_the_locale(tmp_path: Path) -> None:
    """A degree sign is stored as its two UTF-8 bytes, also where the locale is ASCII.

    Fails if the files use the locale's encoding, as on Windows or under `LC_ALL=C`.
    """
    result = run_python(
        "import logging\n"
        "from emmykit import configure_logging\n"
        f"configure_logging('demo', rawlog=True, logdir={os.fspath(tmp_path)!r})\n"
        "logging.warning('5 \\u00b0C')\n",
        {"LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"},
    )

    assert result.returncode == 0, result.stderr
    assert [path.read_bytes() for path in tmp_path.iterdir()] == [b"5 \xc2\xb0C\n"] * 2


# --- configure_logging called a second time -----------------------------------

@pytest.mark.parametrize(
    ("level", "folder", "warning"),
    [
        ("DEBUG", "", "log_level DEBUG (it stays INFO)"),
        ("INFO", "other", "logdir '{tmp}/other'"),
        ("DEBUG", "other", "log_level DEBUG (it stays INFO), logdir '{tmp}/other'"),
    ],
    ids=["level", "folder", "both"],
)
def test_a_second_call_says_which_settings_it_ignores(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], level: str, folder: str, warning: str
) -> None:
    """The first setup stays, and a request for another level or folder is not passed over silently.

    Fails if the second call returns without a word, as when a notebook cell is
    run again with `log_level="DEBUG"`, or if it changes the setup after all.
    """
    with unconfigured_logging() as root:
        first = configure_logging("demo", rawlog=True, logdir=tmp_path / "logs")
        handlers = root.handlers[:]
        second = configure_logging("demo", log_level=level, rawlog=True,
                                   logdir=tmp_path / folder if folder else "")

        assert second is first
        assert root.handlers == handlers
        assert root.level == logging.INFO

    assert capsys.readouterr().out == (
        "configure_logging(): logging is already configured, so these settings are ignored: "
        + warning.format(tmp=tmp_path) + "\n"
    )
    assert not (tmp_path / "other").exists()


def test_a_second_call_that_asks_for_nothing_new_is_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same level and folder, however the folder is written, or no folder: no warning.

    Fails if every second call warns, or if a relative path or `..` makes the
    folder in use look like another one.
    """
    monkeypatch.chdir(tmp_path)
    with unconfigured_logging():
        first = configure_logging("demo", rawlog=True, logdir=tmp_path / "logs")
        for logdir in ("", tmp_path / "logs", "logs", "logs/../logs"):
            assert configure_logging("other", rawlog=True, logdir=logdir) is first

    assert capsys.readouterr() == ("", "")


# --- a first call of a program that never set up logging ----------------------


@pytest.mark.parametrize(
    "function", ["ensure_file", "verify_script", "detect_country", "run_mypy", "run_flake8"]
)
def test_a_first_call_that_logs_leaves_later_info_visible(
    function: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the function's own message makes Python set up logging at WARNING first.

    `fallback_logging_config` then finds a handler, and every later INFO message is lost.
    """
    path = tmp_path / "file.py"
    path.write_text("" if function == "ensure_file" else "x = 1\n")
    if function == "detect_country":
        requests = pytest.importorskip("requests")

        def refuse(*args: object, **kwargs: object) -> None:
            raise requests.exceptions.ConnectionError("no network in tests")

        monkeypatch.setattr(requests, "get", refuse)
    elif function == "run_flake8":
        pytest.importorskip("flake8")
    monkeypatch.setitem(sys.modules, "mypy.api", None)  # run_mypy says so and returns

    with unconfigured_logging() as root:
        if function == "ensure_file":
            ensure_file(path)
        elif function == "verify_script":
            verify_script(Options(), path, "x = 2\n")
        elif function == "detect_country":
            detect_country()
        elif function == "run_mypy":
            run_mypy(Options(), path)
        else:
            run_flake8(Options(), path)
        assert logging.getLevelName(root.getEffectiveLevel()) == "INFO"


def test_ensure_file_without_a_message_sets_up_no_logging(tmp_path: Path) -> None:
    """Fails if checking a path, which many programs do first, takes over their logging."""
    path = tmp_path / "file.txt"
    path.write_text("text")
    with unconfigured_logging() as root:
        ensure_file(path)
        assert root.handlers == []


def test_a_level_beyond_the_stack_logs_no_failure_to_clear_a_frame(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fails if each such call logs a failure that says nothing: a running frame can't be cleared."""
    caplog.set_level(logging.DEBUG)
    assert return_method_name(levels_up=100_000) != "<unknown>"
    assert "Falling back to inspect" in caplog.text  # the branch that is meant here
    assert "Failed to clear frame" not in caplog.text
