"""The cross-process rate log: what it counts, what it keeps, and what it survives."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from emmykit.llm import LLMConfig, rate_log
from emmykit.llm.rate_limits import AppliedLimits, RateLimits
from emmykit.llm.rate_log import Grant, RateLog
from tests._helpers import unconfigured_logging

# Taken at import, before the autouse fixture in conftest.py replaces it.
_REAL_DEFAULT_PATH = rate_log.default_rate_db_path

START = 1_000_000.0
LIMITS = AppliedLimits(
    RateLimits(tpm_in=1000), "assumed", "provider"
)  # 900 after the 0.9 headroom
PER_MODEL = AppliedLimits(RateLimits(tpm_in=1000), "assumed", "model")

# What emmykit 0.9.0 runs on the file.
OLD_TABLE = """
    CREATE TABLE IF NOT EXISTS requests(
    provider   TEXT NOT NULL,
    model      TEXT NOT NULL,   -- '*' when bucket is provider-wide
    ts         REAL NOT NULL,   -- time.time()
    tokens_in  INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL
    )
"""
OLD_INDEX = "CREATE INDEX IF NOT EXISTS idx_req_scope ON requests(provider, model, ts)"
OLD_INSERT = "INSERT INTO requests(provider, model, ts, tokens_in, tokens_out) VALUES (?,?,?,?,?)"
OLD_COUNT = "SELECT COUNT(*) FROM requests WHERE provider=? AND model=? AND ts>=?"

DAY = 86_400.0
OUT = AppliedLimits(RateLimits(tpm_out=1000), "config", "model")


@pytest.fixture
def now(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Make time.time a fake clock; set now[0] to move it."""
    clock = [START]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    return clock


def _log(path: Path) -> RateLog:
    return RateLog(path, headroom=0.9)


def _query(path: Path, sql: str, *params: object) -> list[tuple[object, ...]]:
    """Run one statement on the file and return its rows."""
    with closing(sqlite3.connect(path)) as conn, conn:
        return conn.execute(sql, params).fetchall()


def _exact(path: Path) -> RateLog:
    return RateLog(path, headroom=1.0)


def _connecting_as(
    monkeypatch: pytest.MonkeyPatch, factory: type[sqlite3.Connection]
) -> None:
    """Have every connection opened from now on be of the given class."""
    connect = sqlite3.connect

    def stand_in(path: str, **options: Any) -> sqlite3.Connection:
        return connect(path, factory=factory, **options)

    monkeypatch.setattr(sqlite3, "connect", stand_in)


class _NoJournalMode(sqlite3.Connection):
    """A connection on which the journal mode cannot be set."""

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        """Refuse the one pragma, as SQLite does when programs make a file at once."""
        if sql.startswith("PRAGMA journal_mode"):
            raise sqlite3.OperationalError("database is locked")
        return super().execute(sql, *args)


def _old_file(path: Path, *rows: tuple[str, str, float, int, int]) -> None:
    """Make a rate log as emmykit 0.9.0 does."""
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(OLD_TABLE)
        conn.execute(OLD_INDEX)
        conn.executemany(OLD_INSERT, rows)


def test_a_default_config_keeps_its_log_in_the_test_folder(rate_log_path: Path) -> None:
    """Fails if the default is fixed when the class is made, so that tests write the real file."""
    assert LLMConfig().rate_db_path == rate_log_path


def test_the_default_log_is_the_file_that_earlier_versions_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the file is renamed or moved, so that programs no longer share their counts."""
    monkeypatch.setenv("HOME", str(tmp_path))

    assert (
        _REAL_DEFAULT_PATH() == tmp_path.resolve() / ".univ_defs_llms_rate_tracking.db"
    )


def test_a_second_request_waits_for_the_first_to_leave_the_window(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if the window is not 60 s from the first request, or if a refused request is logged."""
    log = _log(tmp_path / "rate.db")
    first = log.reserve("OpenAI", "openai/a", LIMITS, 500, 0)
    now[0] += 15

    second = log.reserve("OpenAI", "openai/a", LIMITS, 500, 0)

    assert first == Grant(0.0, 1)
    assert second == Grant(45.0, None)
    assert _query(
        tmp_path / "rate.db",
        "SELECT provider, model, name, ts, tokens_in FROM requests",
    ) == [("OpenAI", "*", "openai/a", START, 500)]


def test_a_limit_of_requests_waits_for_enough_of_them_to_leave(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if requests are not counted, or if the wait is for the wrong one.

    3 requests a minute are 2 after the headroom. With 3 in the window, after the limit
    was lowered, two must leave: the second left at 10 s, so at 25 s the wait is 45 s.
    """
    path = tmp_path / "rate.db"
    for second in (0, 10, 20):
        now[0] = START + second
        _log(path).reserve(
            "OpenAI",
            "openai/a",
            AppliedLimits(RateLimits(rpm=10), "assumed", "provider"),
            1,
            1,
        )
    now[0] = START + 25

    low = AppliedLimits(RateLimits(rpm=3), "assumed", "provider")

    assert _log(path).reserve("OpenAI", "openai/a", low, 1, 1) == Grant(45.0, None)


@pytest.mark.parametrize(
    ("limits", "fits", "too_much"),
    [
        (RateLimits(tpm_out=1000), (5000, 400), (0, 1)),
        (RateLimits(tpm_sum=1000), (100, 300), (1, 0)),
    ],
    ids=["tokens out", "tokens in and out together"],
)
def test_each_token_limit_counts_its_own_tokens(
    tmp_path: Path,
    now: list[float],
    limits: RateLimits,
    fits: tuple[int, int],
    too_much: tuple[int, int],
) -> None:
    """Fails if a limit counts the other column: 500 out, or 500 in and out, are there; 900 are allowed."""
    log = _log(tmp_path / "rate.db")
    applied = AppliedLimits(limits, "assumed", "provider")
    held = (9000, 500) if limits.tpm_out else (200, 300)
    log.reserve("OpenAI", "openai/a", applied, *held)

    assert log.reserve("OpenAI", "openai/a", applied, *fits) == Grant(0.0, 2)
    assert log.reserve("OpenAI", "openai/a", applied, *too_much) == Grant(60.0, None)


def test_requests_of_another_model_count_for_a_provider_and_not_for_a_model(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if a scope counts by the wrong column: every model, or only the asking one."""
    log = _log(tmp_path / "rate.db")
    log.reserve("OpenAI", "openai/a", LIMITS, 500, 0)

    assert log.reserve("OpenAI", "openai/b", LIMITS, 500, 0) == Grant(60.0, None)
    assert log.reserve("OpenAI", "openai/b", PER_MODEL, 500, 0) == Grant(0.0, 2)
    # now openai/a has 500 of its own, so 500 more do not fit
    assert log.reserve("OpenAI", "openai/a", PER_MODEL, 500, 0) == Grant(60.0, None)


def test_a_log_of_an_earlier_version_is_counted_and_stays_usable(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if old rows are not counted, or if the new column breaks the statements of 0.9.0."""
    path = tmp_path / "rate.db"
    _old_file(path, ("OpenAI", "*", START, 500, 0))
    log = _log(path)

    assert log.reserve("OpenAI", "openai/a", LIMITS, 500, 0) == Grant(60.0, None)

    now[0] += 61  # the old row has left the window
    assert log.reserve("OpenAI", "openai/a", LIMITS, 500, 0).wait == 0.0
    _query(path, OLD_INSERT, "OpenAI", "*", now[0], 7, 0)
    assert _query(path, OLD_COUNT, "OpenAI", "*", now[0] - 60) == [(2,)]


def test_programs_that_start_together_all_get_a_row(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if two add the column at once, and one then fails open without a row."""
    path = tmp_path / "rate.db"
    _old_file(path)
    start = threading.Barrier(8)
    grants: list[Grant] = []

    def send(number: int) -> None:
        log = _log(path)
        start.wait()
        grants.append(log.reserve("OpenAI", f"openai/{number}", LIMITS, 10, 0))

    threads = [threading.Thread(target=send, args=(number,)) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(grant.row or 0 for grant in grants) == list(range(1, 9))
    names = _query(path, "SELECT name FROM requests ORDER BY name")
    assert names == [(f"openai/{number}",) for number in range(8)]
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_old_rows_are_deleted(tmp_path: Path, now: list[float]) -> None:
    """Fails if the file grows for ever, or if rows of the last day are lost."""
    path = tmp_path / "rate.db"
    hour = 3600.0
    _old_file(
        path,
        ("OpenAI", "*", START - 25 * hour, 1, 0),
        ("Mistral", "*", START - 23 * hour, 2, 0),
    )

    _log(path).reserve("OpenAI", "openai/a", LIMITS, 3, 0)

    assert _query(path, "SELECT tokens_in FROM requests ORDER BY tokens_in") == [
        (2,),
        (3,),
    ]


@pytest.mark.parametrize("headroom", [0.0, -1.0, 1.5, float("nan"), "much", None])
def test_a_headroom_that_cannot_be_used_counts_as_one(
    tmp_path: Path, now: list[float], headroom: float
) -> None:
    """Fails if it switches the limit off, raises it, or raises an error."""
    log = RateLog(tmp_path / "rate.db", headroom=headroom)

    assert log.reserve("OpenAI", "openai/a", LIMITS, 1000, 0) == Grant(0.0, 1)
    assert log.reserve("OpenAI", "openai/a", LIMITS, 1, 0) == Grant(60.0, None)


def test_what_is_not_limited_does_not_touch_the_file(tmp_path: Path) -> None:
    """Fails if requests to a local server are logged, or make a file in the home folder."""
    path = tmp_path / "new" / "rate.db"
    unlimited = AppliedLimits(RateLimits(), "none", "model")

    assert _log(path).reserve("local", "local/a", unlimited, 500, 500) == Grant(
        0.0, None
    )
    assert not path.parent.exists()


@pytest.mark.parametrize("content", ["not a database", ""], ids=["garbage", "a folder"])
def test_a_file_that_cannot_be_used_lets_the_request_through_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, content: str
) -> None:
    """Fails if a broken log raises, or if throttling stops without a word."""
    path = tmp_path / "rate.db"
    if content:
        path.write_text(content * 100)
    else:
        path.mkdir()

    assert _log(path).reserve("OpenAI", "openai/a", LIMITS, 500, 0) == Grant(0.0, None)
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert (
        f"Rate throttling skipped: can't use the rate log at {path}"
        in record.getMessage()
    )


def test_a_table_that_cannot_be_counted_lets_the_request_through_quietly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if an error after the file was opened reaches the caller."""
    path = tmp_path / "rate.db"
    _query(path, "CREATE TABLE requests(provider TEXT, model TEXT, ts REAL)")

    assert _log(path).reserve("OpenAI", "openai/a", LIMITS, 500, 0) == Grant(0.0, None)
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert _query(path, "SELECT COUNT(*) FROM requests") == [(0,)]


def _reserve_in_a_table_that_cannot_be_counted(path: Path) -> None:
    """Have a reservation fail after the file was opened, which is when it is quiet."""
    _query(path, "CREATE TABLE requests(provider TEXT, model TEXT, ts REAL)")
    _log(path).reserve("OpenAI", "openai/a", LIMITS, 500, 0)


def _on_garbage(call: Callable[[RateLog], object]) -> Callable[[Path], None]:
    """Make a call on a file that is not a database."""

    def fail(path: Path) -> None:
        path.write_text("not a database" * 100)
        call(_log(path))

    return fail


# Each method that swallows an error, made to fail, and how its message starts.
_quiet_failures = pytest.mark.parametrize(
    ("fail", "message"),
    [
        (
            _reserve_in_a_table_that_cannot_be_counted,
            "Rate throttling skipped for OpenAI/openai/a: ",
        ),
        (
            _on_garbage(lambda log: log.finish("openai/a", 1, tokens_out=1)),
            "Rate log not updated for openai/a: ",
        ),
        (
            _on_garbage(lambda log: log.release(1)),
            "Rate log reservation not released: ",
        ),
        (_on_garbage(lambda log: log.learned()), "Learned rate limits not read: "),
        (_on_garbage(lambda log: log.speeds()), "Model speeds not read: "),
    ],
    ids=["reserve", "finish", "release", "learned", "speeds"],
)


@_quiet_failures
def test_a_quiet_failure_does_not_set_up_logging(
    tmp_path: Path, fail: Callable[[Path], None], message: str
) -> None:
    """Fails if a debug line adds a root handler: the program's own basicConfig() then does nothing."""
    with unconfigured_logging() as root:
        fail(tmp_path / "rate.db")
        assert root.handlers == []


@_quiet_failures
def test_a_quiet_failure_is_logged_for_debugging(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    fail: Callable[[Path], None],
    message: str,
) -> None:
    """Fails if the reason is lost, or is logged at a level that a user sees."""
    caplog.set_level(logging.DEBUG)
    fail(tmp_path / "rate.db")
    [record] = caplog.records
    assert record.levelno == logging.DEBUG
    assert record.getMessage().startswith(message)


@pytest.mark.parametrize("field", ["rpm", "tpm_in", "tpm_out", "tpm_sum"])
@pytest.mark.parametrize("value", [-1, True, 1.5, "50"])
def test_a_limit_that_is_no_count_is_refused(field: str, value: object) -> None:
    """Fails if a mistake in a limit is taken, and then limits nothing or breaks a request."""
    with pytest.raises(ValueError, match=rf"RateLimits\.{field} "):
        RateLimits(**{field: value})  # type: ignore[arg-type]


def test_a_limit_of_zero_or_more_is_taken() -> None:
    """Fails if 0, which means unlimited, is refused."""
    assert RateLimits(0, 1, 2, 3) == RateLimits(rpm=0, tpm_in=1, tpm_out=2, tpm_sum=3)


@pytest.mark.parametrize("field", ["rpm", "tpm_in", "tpm_out", "tpm_sum"])
def test_the_headroom_does_not_switch_a_small_limit_off(
    tmp_path: Path, now: list[float], field: str
) -> None:
    """Fails if 1 x 0.9 is cut to 0, which means not limited."""
    log = _log(tmp_path / "rate.db")
    applied = AppliedLimits(RateLimits(**{field: 1}), "config", "model")

    assert log.reserve("OpenAI", "openai/a", applied, 1, 1).row == 1
    assert log.reserve("OpenAI", "openai/a", applied, 1, 1) == Grant(60.0, None)


def test_a_file_whose_journal_mode_cannot_be_set_is_still_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if programs that start on a missing file lose rows when the pragma fails."""
    _connecting_as(monkeypatch, _NoJournalMode)
    path = tmp_path / "new" / "rate.db"
    start = threading.Barrier(8)
    grants: list[Grant] = []

    def send(number: int) -> None:
        log = _log(path)
        start.wait()
        grants.append(log.reserve("OpenAI", f"openai/{number}", LIMITS, 10, 0))

    threads = [threading.Thread(target=send, args=(number,)) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(grant.row or 0 for grant in grants) == list(range(1, 9))
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_a_request_is_logged_at_the_time_it_got_the_lock(
    tmp_path: Path, now: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the time is read before waiting for the lock: the row would be 4 s early."""
    path = tmp_path / "rate.db"
    log = _log(path)
    log.reserve("OpenAI", "openai/a", LIMITS, 1, 0)
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    asking = threading.Event()

    class Signals(sqlite3.Connection):
        def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
            if sql == "BEGIN IMMEDIATE":
                asking.set()
            return super().execute(sql, *args)

    _connecting_as(monkeypatch, Signals)
    thread = threading.Thread(
        target=log.reserve, args=("OpenAI", "openai/a", LIMITS, 2, 0)
    )
    thread.start()
    assert asking.wait(5.0)
    now[0] = START + 4
    holder.execute("COMMIT")
    holder.close()
    thread.join()

    assert _query(path, "SELECT ts FROM requests WHERE tokens_in=2") == [(START + 4,)]


def test_a_short_reply_gives_its_room_back(tmp_path: Path, now: list[float]) -> None:
    """Fails if the actual count is not written, or if a count not given erases one."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    first = log.reserve("OpenAI", "openai/a", OUT, 7, 800)
    assert log.reserve("OpenAI", "openai/a", OUT, 7, 300) == Grant(60.0, None)

    log.finish("openai/a", first.row, tokens_out=100)

    assert _query(path, "SELECT tokens_in, tokens_out FROM requests") == [(7, 100)]
    assert log.reserve("OpenAI", "openai/a", OUT, 7, 300).wait == 0.0


def test_a_reservation_of_another_model_is_left_alone(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if a row is corrected by its id alone, which SQLite may have given anew."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    grant = log.reserve("OpenAI", "openai/a", OUT, 7, 800)

    log.finish("openai/b", grant.row, tokens_in=1, tokens_out=1)

    assert _query(path, "SELECT tokens_in, tokens_out FROM requests") == [(7, 800)]


def test_a_released_request_is_forgotten(tmp_path: Path, now: list[float]) -> None:
    """Fails if a request that was never sent still counts."""
    log = _exact(tmp_path / "rate.db")
    one = AppliedLimits(RateLimits(rpm=1), "config", "model")
    first = log.reserve("OpenAI", "openai/a", one, 1, 1)

    log.release(first.row)

    assert log.reserve("OpenAI", "openai/a", one, 1, 1).wait == 0.0
    assert _query(tmp_path / "rate.db", "SELECT COUNT(*) FROM requests") == [(1,)]


def test_a_reply_is_expected_to_be_as_long_as_recent_ones(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if the longest asked for is logged, or the last or mean length, or another model's."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    for length in (40, 90, 60):
        log.finish("openai/a", None, seconds=1.0, tokens_out=length)
    log.finish("openai/empty", None, seconds=1.0, tokens_out=0)

    for model, asked in (("a", 6000), ("a", 70), ("b", 6000), ("empty", 6000)):
        log.reserve("OpenAI", f"openai/{model}", LIMITS, 1, asked)

    assert _query(path, "SELECT name, tokens_out FROM requests ORDER BY rowid") == [
        ("openai/a", 90),
        ("openai/a", 70),
        ("openai/b", 6000),
        ("openai/empty", 6000),
    ]


def test_room_is_needed_only_for_the_expected_reply(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if the expected length is logged but the longest asked for is checked."""
    log = _exact(tmp_path / "rate.db")
    log.finish("openai/a", None, seconds=1.0, tokens_out=90)
    log.reserve("OpenAI", "openai/a", OUT, 1, 900)  # logs 90

    assert log.reserve("OpenAI", "openai/a", OUT, 1, 5000) == Grant(0.0, 2)


def test_the_speed_is_the_median_of_recent_calls(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails on a mean (58.3), on counting the reply of 49 tokens (75), or on losing one of 50.

    50, 25 and 100 tokens a second. A time of 0 gives no speed.
    """
    log = _exact(tmp_path / "rate.db")
    for tokens, seconds in ((100, 2.0), (100, 4.0), (300, 3.0), (49, 0.1), (500, 0.0)):
        log.finish("openai/a", None, seconds=seconds, tokens_out=tokens)
    log.finish("openai/edge", None, seconds=2.0, tokens_out=50)
    log.finish("openai/short", None, seconds=2.0, tokens_out=49)

    assert log.speeds() == {"openai/a": 50.0, "openai/edge": 25.0}


def test_only_the_last_20_calls_of_a_model_count(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if the 21st newest is kept (median 20), or if one model's calls push out another's."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    log.finish("openai/other", None, seconds=1.0, tokens_out=70)
    log.finish("openai/a", None, seconds=1.0, tokens_out=1000)
    for number in range(20):
        now[0] += 1
        tokens = 100 if number < 10 else 200
        log.finish("openai/a", None, seconds=10.0, tokens_out=tokens)

    assert log.speeds() == {"openai/a": 15.0, "openai/other": 70.0}
    assert _query(path, "SELECT COUNT(*) FROM calls WHERE model='openai/a'") == [(20,)]


def test_a_call_older_than_30_days_is_not_used_and_then_deleted(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if an old call still gives a speed or a length, or stays in the file."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    log.finish("openai/a", None, seconds=1.0, tokens_out=100)
    now[0] += 29 * DAY
    assert log.speeds() == {"openai/a": 100.0}
    now[0] += 2 * DAY

    assert log.speeds() == {}
    log.reserve("OpenAI", "openai/a", LIMITS, 1, 6000)
    assert _query(path, "SELECT tokens_out FROM requests") == [(6000,)]

    log.finish("openai/b", None, seconds=1.0, tokens_out=60)
    assert _query(path, "SELECT model FROM calls") == [("openai/b",)]


def test_what_one_program_learns_another_uses(tmp_path: Path, now: list[float]) -> None:
    """Fails if limits stay in the object, or if a field not stated removes a learned one."""
    path = tmp_path / "rate.db"
    one, other = _exact(path), _exact(path)

    one.finish("openai/a", None, learned=RateLimits(rpm=600))
    one.finish("openai/a", None, learned=RateLimits(tpm_sum=70_000))
    one.finish("openai/b", None, learned=RateLimits(tpm_in=5, tpm_out=6))
    one.finish("openai/c", None, learned=RateLimits())

    assert other.learned() == {
        "openai/a": RateLimits(rpm=600, tpm_sum=70_000),
        "openai/b": RateLimits(tpm_in=5, tpm_out=6),
    }
    one.finish("openai/a", None, learned=RateLimits(rpm=500))
    assert other.learned()["openai/a"] == RateLimits(rpm=500, tpm_sum=70_000)


def test_counts_and_times_below_zero_are_taken_as_not_given(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if a negative figure reaches the file, where it would make room that is not there."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    grant = log.reserve("OpenAI", "openai/a", OUT, 7, 800)

    log.finish("openai/a", grant.row, tokens_in=-1, tokens_out=-1, seconds=1.0)
    log.finish("openai/a", grant.row, seconds=-1.0, tokens_out=800)
    log.finish("openai/a", None, seconds=1.0, tokens_in=-1, tokens_out=60)

    assert _query(path, "SELECT tokens_in, tokens_out FROM requests") == [(7, 800)]
    assert _query(path, "SELECT tokens_in, tokens_out FROM calls") == [(None, 60)]


def test_a_reply_is_settled_wholly_or_not_at_all(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if the reservation is corrected although the call cannot be stored."""
    path = tmp_path / "rate.db"
    _query(path, "CREATE TABLE calls(model TEXT, ts REAL)")
    log = _exact(path)
    _query(
        path,
        "CREATE TABLE requests(provider TEXT, model TEXT, ts REAL, "
        "tokens_in INTEGER, tokens_out INTEGER, name TEXT)",
    )
    _query(path, "INSERT INTO requests VALUES ('OpenAI','*',0,7,800,'openai/a')")

    log.finish("openai/a", 1, seconds=1.0, tokens_out=100)

    assert _query(path, "SELECT tokens_out FROM requests") == [(800,)]


def test_a_busy_model_with_its_own_limits_does_not_hold_up_a_new_one(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if assumed limits count the requests of a model that has learned its own."""
    log = _exact(tmp_path / "rate.db")
    own = AppliedLimits(RateLimits(rpm=600), "learned", "model")
    log.finish("openai/a", None, learned=RateLimits(rpm=600))
    for _ in range(60):
        log.reserve("OpenAI", "openai/a", own, 1, 1)
    fifty = RateLimits(rpm=50)

    assumed = AppliedLimits(fifty, "assumed", "provider")
    configured = AppliedLimits(fifty, "config", "provider")

    assert log.reserve("OpenAI", "openai/b", configured, 1, 1) == Grant(60.0, None)
    assert log.reserve("OpenAI", "openai/b", assumed, 1, 1) == Grant(0.0, 61)


def test_a_shared_limit_counts_the_models_that_share_it(
    tmp_path: Path, now: list[float]
) -> None:
    """Two a minute, of which `a` and `b` took one each, leave none to `a`.

    Fails if `b` is not counted, or if `c`, which has limits of its own, is.
    """
    log = _exact(tmp_path / "rate.db")
    two = RateLimits(rpm=2)
    alone = AppliedLimits(two, "learned", "model")
    for name in ("anthropic/a", "anthropic/c"):
        log.reserve("Anthropic", name, alone, 1, 1)
    shared = AppliedLimits(two, "learned", "family", frozenset({"anthropic/b"}))

    assert log.reserve("Anthropic", "anthropic/a", shared, 1, 1) == Grant(0.0, 3)
    log.release(3)
    log.reserve("Anthropic", "anthropic/b", alone, 1, 1)
    assert log.reserve("Anthropic", "anthropic/a", shared, 1, 1) == Grant(60.0, None)


def test_assumed_limits_still_count_the_rows_of_0_9_0(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if leaving out learned models also leaves out rows without a name."""
    path = tmp_path / "rate.db"
    _old_file(path, ("OpenAI", "*", START, 900, 0))
    log = _log(path)
    log.finish("openai/a", None, learned=RateLimits(rpm=600))

    assert log.reserve("OpenAI", "openai/b", LIMITS, 1, 0) == Grant(60.0, None)


def test_reading_does_not_create_a_file(tmp_path: Path) -> None:
    """Fails if asking what is known, or giving up a row, makes a file or folder."""
    log = _exact(tmp_path / "new" / "rate.db")

    assert log.learned() == {}
    assert log.speeds() == {}
    log.release(1)
    log.finish("openai/a", None)
    assert not (tmp_path / "new").exists()


def test_a_file_that_is_no_database_changes_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if any method raises on it, or writes over it."""
    path = tmp_path / "rate.db"
    path.write_text("not a database" * 100)
    log = _exact(path)
    caplog.set_level(logging.DEBUG)

    assert log.reserve("OpenAI", "openai/a", LIMITS, 1, 1) == Grant()
    caplog.clear()
    log.finish("openai/a", 1, tokens_out=1, seconds=1.0)
    log.release(1)
    assert log.learned() == {}
    assert log.speeds() == {}

    assert [r.levelno for r in caplog.records] == [logging.DEBUG] * 4
    assert path.read_text() == "not a database" * 100


@pytest.mark.parametrize("made_by", ["this version", "0.9.0"])
def test_a_locked_log_does_not_hold_up_a_reply(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, made_by: str
) -> None:
    """Fails if the write, or making the missing tables, waits the 5 s of a reservation."""
    path = tmp_path / "rate.db"
    if made_by == "0.9.0":
        _old_file(path)
    else:
        _exact(path).reserve("OpenAI", "openai/a", LIMITS, 1, 1)
    log = _exact(path)
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    caplog.set_level(logging.DEBUG)
    try:
        for call in (
            lambda: log.finish("openai/a", 1, tokens_out=1),
            lambda: log.release(1),
        ):
            caplog.clear()
            began = time.monotonic()
            call()
            assert time.monotonic() - began < 3.0
            assert [r.levelno for r in caplog.records] == [logging.DEBUG]
    finally:
        holder.close()


def test_a_log_that_cannot_be_read_does_not_hold_up_a_reply(tmp_path: Path) -> None:
    """Fails if a method waits 5 s, or 1 s for each statement, on a file locked for reading too."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    log.reserve("OpenAI", "openai/a", LIMITS, 1, 1)
    _query(
        path, "PRAGMA journal_mode=DELETE"
    )  # in WAL mode readers are never locked out
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        for call, expected in (
            (log.learned, {}),
            (log.speeds, {}),
            (lambda: log.finish("openai/a", 1, tokens_out=1), None),
            (lambda: log.release(1), None),
        ):
            began = time.monotonic()
            assert call() == expected
            assert time.monotonic() - began < 1.8
    finally:
        holder.close()


def test_a_model_still_counts_its_own_requests_once_it_has_learned_limits(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if requests that waited under assumed limits are all let through at once.

    Five rows fill the assumed 5 a minute; the first reply then teaches a limit.
    """
    log = _exact(tmp_path / "rate.db")
    five = AppliedLimits(RateLimits(rpm=5), "assumed", "provider")
    for _ in range(5):
        log.reserve("OpenAI", "openai/a", five, 1, 1)
    log.finish("openai/a", None, learned=RateLimits(rpm=3))

    assert log.reserve("OpenAI", "openai/a", five, 1, 1) == Grant(60.0, None)


def test_opening_a_file_in_use_waits_for_it_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if setting the journal mode waits, and then the write waits again."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    log.reserve("OpenAI", "openai/a", LIMITS, 1, 1)
    _query(path, "PRAGMA journal_mode=DELETE")
    reader = sqlite3.connect(path, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM requests").fetchall()
    monkeypatch.setattr(rate_log, "_SEND_WAIT", 1.0)  # 5 s, shortened for the test
    try:
        began = time.monotonic()
        assert log.reserve("OpenAI", "openai/a", LIMITS, 1, 1) == Grant()
        assert time.monotonic() - began < 1.6
    finally:
        reader.close()


def test_the_wait_for_a_lock_is_restored_after_the_journal_mode(
    tmp_path: Path,
) -> None:
    """Fails if the tables are then made without waiting for other programs."""
    conn = _exact(tmp_path / "rate.db")._open(5.0)
    with closing(conn):
        assert conn.execute("PRAGMA busy_timeout").fetchone() == (5000,)


def test_a_reply_corrects_the_prompt_and_replaces_learned_token_limits(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if tokens_in is not written, or a learned token limit is never updated."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    grant = log.reserve("OpenAI", "openai/a", OUT, 7, 800)
    log.finish("openai/a", None, learned=RateLimits(tpm_in=10, tpm_out=20))

    log.finish(
        "openai/a",
        grant.row,
        tokens_in=9,
        tokens_out=100,
        seconds=1.0,
        learned=RateLimits(tpm_in=30, tpm_out=40),
    )

    assert _query(path, "SELECT tokens_in, tokens_out FROM requests") == [(9, 100)]
    assert _query(path, "SELECT tokens_in, tokens_out FROM calls") == [(9, 100)]
    assert log.learned() == {"openai/a": RateLimits(tpm_in=30, tpm_out=40)}


@pytest.mark.parametrize("seconds", [float("inf"), float("nan"), "2"])
def test_a_time_that_is_no_time_stores_no_call(
    tmp_path: Path, now: list[float], seconds: Any
) -> None:
    """Fails if it raises, is stored, or takes the reply's count down with it."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    grant = log.reserve("OpenAI", "openai/a", OUT, 7, 800)

    log.finish("openai/a", grant.row, tokens_out=100, seconds=seconds)

    assert _query(path, "SELECT tokens_out FROM requests") == [(100,)]
    assert _query(path, "SELECT COUNT(*) FROM calls") == [(0,)]


@pytest.mark.parametrize("figure", ["5", 5.5, True, 2**63])
def test_a_figure_that_is_no_count_is_taken_as_not_given(
    tmp_path: Path, now: list[float], figure: Any
) -> None:
    """Fails if it raises, is stored, or makes SQLite refuse the other figures."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    grant = log.reserve("OpenAI", "openai/a", OUT, 7, 800)

    log.finish("openai/a", grant.row, tokens_in=figure, tokens_out=100)
    log.finish("openai/a", None, tokens_out=figure, seconds=1.0)

    assert _query(path, "SELECT tokens_in, tokens_out FROM requests") == [(7, 100)]
    assert _query(path, "SELECT COUNT(*) FROM calls") == [(0,)]


def test_a_learned_limit_too_large_to_store_does_not_lose_the_rest(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if one figure of 2**63 makes SQLite refuse the whole settlement."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    grant = log.reserve("OpenAI", "openai/a", OUT, 7, 800)

    log.finish(
        "openai/a",
        grant.row,
        tokens_out=100,
        learned=RateLimits(rpm=2**63, tpm_sum=2**63 - 1),
    )

    assert _query(path, "SELECT tokens_out FROM requests") == [(100,)]
    assert log.learned() == {"openai/a": RateLimits(tpm_sum=2**63 - 1)}


def test_requests_from_the_future_do_not_fill_the_window(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if, after the clock is set back an hour, a call waits for that hour."""
    log = _exact(tmp_path / "rate.db")
    now[0] = START + 3600
    assert log.reserve("P", "openai/a", PER_MODEL, 1000, 1).row is not None
    now[0] = START
    grant = log.reserve("P", "openai/a", PER_MODEL, 1000, 1)
    assert (grant.wait, grant.row is not None) == (0.0, True)


def test_a_reservation_of_the_same_instant_counts(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if only requests before now count, so that two programs both send."""
    path = tmp_path / "rate.db"
    assert _exact(path).reserve("P", "openai/a", PER_MODEL, 1000, 1).row is not None
    assert _exact(path).reserve("P", "openai/a", PER_MODEL, 1000, 1).wait == 60.0


def test_a_reply_from_the_future_does_not_set_what_is_expected(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if the longest recent reply is taken from after now (900, not 100)."""
    path = tmp_path / "rate.db"
    log = _exact(path)
    log.finish("openai/a", None, seconds=1.0, tokens_out=100)
    now[0] = START + 3600
    log.finish("openai/a", None, seconds=1.0, tokens_out=900)
    now[0] = START
    log.reserve("P", "openai/a", OUT, 1, 5000)
    assert _query(path, "SELECT tokens_out FROM requests") == [(100,)]


def test_a_call_from_the_future_does_not_count_for_the_speed(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if the median takes in a call after now: 300 instead of 100."""
    log = _log(tmp_path / "rate.db")
    log.finish("openai/a", None, seconds=1.0, tokens_out=100)
    now[0] = START + 3600
    log.finish("openai/a", None, seconds=1.0, tokens_out=500)
    now[0] = START
    assert log.speeds() == {"openai/a": 100.0}


def test_calls_from_the_future_do_not_push_out_new_ones(
    tmp_path: Path, now: list[float]
) -> None:
    """Fails if 20 calls from the future are kept as the latest, and each new one is deleted."""
    log = _log(tmp_path / "rate.db")
    now[0] = START + 3600
    for _ in range(rate_log.RECENT_CALLS):
        log.finish("openai/a", None, seconds=1.0, tokens_out=500)
    now[0] = START
    log.finish("openai/a", None, seconds=1.0, tokens_out=100)
    assert log.speeds() == {"openai/a": 100.0}
