"""The cross-process rate log: what it counts, what it keeps, and what it survives."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from emmykit.llm import LLMConfig, rate_log
from emmykit.llm.rate_limits import AppliedLimits, RateLimits
from emmykit.llm.rate_log import Grant, RateLog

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


@pytest.mark.parametrize("field", ["rpm", "tpm_in", "tpm_out", "tpm_sum"])
@pytest.mark.parametrize("value", [-1, True, 1.5, "50"])
def test_a_limit_that_is_no_count_is_refused(field: str, value: object) -> None:
    """Fails if a mistake in a limit is taken, and then limits nothing or breaks a request."""
    with pytest.raises(ValueError, match=rf"RateLimits\.{field} "):
        RateLimits(**{field: value})  # type: ignore[arg-type]


def test_a_limit_of_zero_or_more_is_taken() -> None:
    """Fails if 0, which means unlimited, is refused."""
    assert RateLimits(0, 1, 2, 3) == RateLimits(rpm=0, tpm_in=1, tpm_out=2, tpm_sum=3)
