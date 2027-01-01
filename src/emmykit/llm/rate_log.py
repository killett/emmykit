"""The SQLite log that all programs on a computer share, to keep to rate limits.

Each request is a row in the table `requests`. `model` is always "*" and `name`
holds the model, so that emmykit 0.9.0, which counts the rows with "*", can use
the same file. The table `limits` holds what each model's responses stated, and
`calls` how long its recent calls took. No problem with the file raises: the
request is then let through.
"""

from __future__ import annotations

import logging
import math
import os
import statistics
import time
from contextlib import closing, contextmanager, suppress
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from emmykit.llm.rate_limits import _MOST, AppliedLimits, RateLimits

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterator

RECENT_CALLS = 20  # per model; older ones are deleted
RECENT_DAYS = 30  # older calls are deleted, and never used
MIN_SPEED_TOKENS = 50  # a shorter reply says little about speed

_WINDOW = 60.0  # seconds
_DAY = 86_400.0  # seconds
_KEPT = _DAY  # requests older than this are deleted
# The longest waits for a lock, in seconds: before a request, and for everything else.
_SEND_WAIT = 5.0
_REPLY_WAIT = 1.0

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS requests(
    provider   TEXT NOT NULL,
    model      TEXT NOT NULL,   -- always '*'
    ts         REAL NOT NULL,   -- time.time()
    tokens_in  INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    name       TEXT             -- the model; NULL in rows of 0.9.0
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_req_scope ON requests(provider, model, ts)",
    """
    CREATE TABLE IF NOT EXISTS limits(
    model   TEXT PRIMARY KEY,
    rpm     INTEGER NOT NULL,   -- 0 in any of these: not stated
    tpm_in  INTEGER NOT NULL,
    tpm_out INTEGER NOT NULL,
    tpm_sum INTEGER NOT NULL,
    ts      REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calls(
    model      TEXT,
    ts         REAL,
    seconds    REAL,
    tokens_in  INTEGER,
    tokens_out INTEGER
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_calls_model ON calls(model, ts)",
)


def default_rate_db_path() -> Path:
    """Return where the rate log is kept unless a config says otherwise."""
    return (Path.home() / ".univ_defs_llms_rate_tracking.db").resolve()


@dataclass(frozen=True)
class Grant:
    """The answer to a wish to send a request.

    Attributes:
        wait: If more than 0, there is no room yet, for that many seconds, and nothing is reserved.
        row: The id of the reservation; None if nothing was logged.
    """

    wait: float = 0.0
    row: int | None = None


class RateLog:
    """The rate log in one file."""

    def __init__(self, path: Path, *, headroom: float = 1.0) -> None:
        """Say which file to use and how much of a limit to use.

        Args:
            path: The SQLite file; it and its folder are made when needed.
            headroom: The share of each limit to use, above 0 and at most 1. An unusable value counts as 1.
        """
        self.path = path
        try:
            share = float(headroom or 1.0)
        except (TypeError, ValueError):
            share = 1.0
        self.headroom = share if 0.0 < share <= 1.0 else 1.0

    def reserve(
        self,
        provider: str,
        model: str,
        applied: AppliedLimits,
        tokens_in: int,
        tokens_out: int,
    ) -> Grant:
        """Log a request if the limits have room for it in the last 60 seconds.

        The reply is expected to be no longer than the model's longest recent one.
        With assumed limits, other models that have learned their own are not counted.
        A request that is too large for any window is let through once the window is empty.

        Args:
            provider: The display name of the model's host.
            model: The model's canonical name.
            applied: The limits that hold, and whose requests count.
            tokens_in: Tokens of the prompt.
            tokens_out: The longest reply asked for.

        Returns:
            The reservation, or how long to wait before asking again.
        """
        # Apply headroom so we don't run into boundary flapping.
        # 0 means not limited, so a limit must not be cut down to it.
        capped = RateLimits(
            *(
                max(1, int(limit * self.headroom)) if limit else 0
                for limit in astuple(applied.limits)
            )
        )
        if capped == RateLimits():  # nothing is limited, so there is nothing to log
            return Grant()
        try:
            self._open(_SEND_WAIT).close()
        except Exception as error:  # noqa: BLE001 - fail open
            logging.warning(  # noqa: LOG015 - as in llm/__init__
                "Rate throttling skipped: can't use the rate log at %s: %s",
                self.path,
                error,
            )
            return Grant()
        try:
            return self._reserve(
                provider, model, capped, applied, int(tokens_in), int(tokens_out)
            )
        except Exception as error:  # noqa: BLE001 - fail open
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logging.debug(  # noqa: LOG015 - as in llm/__init__
                    "Rate throttling skipped for %s/%s: %s", provider, model, error
                )
            return Grant()

    def finish(
        self,
        model: str,
        row: int | None,
        *,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        seconds: float | None = None,
        learned: RateLimits | None = None,
    ) -> None:
        """Record, in one transaction, what a reply showed.

        SQLite gives the ids of deleted rows out again, so a row is corrected only
        if it is the model's. The caller must settle a reservation only once.
        A figure that is not a finite number of 0 or more that SQLite can hold, or
        a count that is not a whole number, counts as not given.

        Args:
            model: The model's canonical name.
            row: The reservation's id, or None if nothing was reserved.
            tokens_in: Tokens of the prompt, if stated.
            tokens_out: Tokens of the reply, if stated.
            seconds: How long the call took; it is kept if tokens_out is given too.
            learned: The limits the response stated; a field of 0 changes nothing.
        """
        tokens_in, tokens_out = _count(tokens_in), _count(tokens_out)
        if not isinstance(seconds, (int, float)) or not 0.0 <= seconds < math.inf:
            seconds = None
        corrected = row is not None and (tokens_in, tokens_out) != (None, None)
        timed = seconds is not None and tokens_out is not None
        figures = (
            (0,) * 4
            if learned is None
            else tuple(_count(figure) or 0 for figure in astuple(learned))
        )
        stated = any(figures)
        if not (corrected or timed or stated):
            return
        try:
            with self._writing() as conn:
                now = time.time()
                if corrected:
                    conn.execute(
                        "UPDATE requests SET tokens_in=COALESCE(?, tokens_in), "
                        "tokens_out=COALESCE(?, tokens_out) WHERE rowid=? AND name=?",
                        (tokens_in, tokens_out, row, model),
                    )
                if timed:
                    conn.execute(
                        "INSERT INTO calls(model, ts, seconds, tokens_in, tokens_out) "
                        "VALUES (?,?,?,?,?)",
                        (model, now, seconds, tokens_in, tokens_out),
                    )
                    conn.execute(
                        "DELETE FROM calls WHERE ts < ?", (now - RECENT_DAYS * _DAY,)
                    )
                    conn.execute(
                        "DELETE FROM calls WHERE model=? AND rowid NOT IN ("
                        "SELECT rowid FROM calls WHERE model=? "
                        # those from after now, as when the clock was set back, go first
                        "ORDER BY ts <= ? DESC, ts DESC, rowid DESC LIMIT ?)",
                        (model, model, now, RECENT_CALLS),
                    )
                if stated:
                    conn.execute(
                        "INSERT INTO limits(model, rpm, tpm_in, tpm_out, tpm_sum, ts) "
                        "VALUES (?,?,?,?,?,?) ON CONFLICT(model) DO UPDATE SET "
                        "rpm=COALESCE(NULLIF(excluded.rpm, 0), rpm), "
                        "tpm_in=COALESCE(NULLIF(excluded.tpm_in, 0), tpm_in), "
                        "tpm_out=COALESCE(NULLIF(excluded.tpm_out, 0), tpm_out), "
                        "tpm_sum=COALESCE(NULLIF(excluded.tpm_sum, 0), tpm_sum), "
                        "ts=excluded.ts",
                        (model, *figures, now),
                    )
        except Exception as error:  # noqa: BLE001 - fail open
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logging.debug(  # noqa: LOG015 - as in llm/__init__
                    "Rate log not updated for %s: %s", model, error
                )

    def release(self, row: int | None) -> None:
        """Remove the reservation of a request that was never sent.

        SQLite gives the ids of deleted rows out again, so the caller must
        release or finish a reservation only once.

        Args:
            row: The reservation's id, or None if nothing was reserved.
        """
        if row is None:
            return
        try:
            if not self.path.is_file():
                return
            with self._writing() as conn:
                conn.execute("DELETE FROM requests WHERE rowid=?", (row,))
        except Exception as error:  # noqa: BLE001 - fail open
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logging.debug(  # noqa: LOG015 - as in llm/__init__
                    "Rate log reservation not released: %s", error
                )

    def learned(self) -> dict[str, RateLimits]:
        """Return the limits that responses have stated.

        Returns:
            The limits by canonical model name; empty if the file cannot be read.
        """
        try:
            rows = self._read("SELECT model, rpm, tpm_in, tpm_out, tpm_sum FROM limits")
            return {model: RateLimits(*figures) for model, *figures in rows}
        except Exception as error:  # noqa: BLE001 - fail open
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logging.debug(  # noqa: LOG015 - as in llm/__init__
                    "Learned rate limits not read: %s", error
                )
            return {}

    def speeds(self) -> dict[str, float]:
        """Return how fast each model has replied lately.

        Returns:
            The median output tokens per second by canonical model name, over the
            recent calls with at least MIN_SPEED_TOKENS; empty if the file cannot
            be read.
        """
        try:
            rates: dict[str, list[float]] = {}
            now = time.time()
            for model, tokens, seconds in self._read(
                "SELECT model, tokens_out, seconds FROM calls "
                "WHERE ts BETWEEN ? AND ? AND tokens_out >= ? AND seconds > 0",
                now - RECENT_DAYS * _DAY,
                now,
                MIN_SPEED_TOKENS,
            ):
                rates.setdefault(model, []).append(tokens / seconds)
            return {model: statistics.median(found) for model, found in rates.items()}
        except Exception as error:  # noqa: BLE001 - fail open
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logging.debug(  # noqa: LOG015 - as in llm/__init__
                    "Model speeds not read: %s", error
                )
            return {}

    def _connect(self, wait: float) -> sqlite3.Connection:
        """Open the file, with transactions left to the caller.

        Args:
            wait: The longest wait for a lock, in seconds.

        Returns:
            The connection.
        """
        import sqlite3  # not at import time: a Python built without it can still call models

        return sqlite3.connect(os.fspath(self.path), timeout=wait, isolation_level=None)

    def _open(self, wait: float) -> sqlite3.Connection:
        """Open the file, after making the folder and whatever tables it lacks.

        Args:
            wait: The longest wait for a lock, in seconds.

        Returns:
            The connection.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect(wait)
        try:
            # Read first: a file that is locked against reading ends here, after one wait.
            new = not conn.execute("PRAGMA table_info(requests)").fetchall()
            # Only for a new file and before a request. After a reply, a file keeps the mode it has.
            if new or wait >= _SEND_WAIT:
                # It fails at once if programs make the file together; any mode works.
                # Without waiting: the statements that follow wait if they must.
                conn.execute("PRAGMA busy_timeout=0")
                with suppress(Exception):
                    conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(f"PRAGMA busy_timeout={int(wait * 1000)}")
            for statement in _SCHEMA:
                conn.execute(statement)
            if not _has_name_column(conn):
                # Closing the connection rolls back, if this fails.
                conn.execute("BEGIN IMMEDIATE")
                # Another program may have added it meanwhile.
                if not _has_name_column(conn):
                    conn.execute("ALTER TABLE requests ADD COLUMN name TEXT")
                conn.execute("COMMIT")
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def _writing(self) -> Iterator[sqlite3.Connection]:
        """Give a connection inside one transaction, for work after a reply.

        Yields:
            The connection; what was done is kept only if nothing raised.
        """
        with closing(self._open(_REPLY_WAIT)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")

    def _read(self, sql: str, *params: object) -> list[tuple[Any, ...]]:
        """Return the rows of a query, without making a missing file.

        Args:
            sql: The query.
            *params: Its parameters.

        Returns:
            The rows; none if there is no file.
        """
        if not self.path.is_file():
            return []
        with closing(self._connect(_REPLY_WAIT)) as conn:
            return conn.execute(sql, params).fetchall()

    def _reserve(
        self,
        provider: str,
        model: str,
        capped: RateLimits,
        applied: AppliedLimits,
        tokens_in: int,
        tokens_out: int,
    ) -> Grant:
        """Check and insert under one write lock; see reserve().

        Args:
            provider: The display name of the model's host.
            model: The model's canonical name.
            capped: The limits with the headroom taken off.
            applied: Where the limits come from, and whose requests count.
            tokens_in: Tokens of the prompt.
            tokens_out: The longest reply asked for.

        Returns:
            The reservation, or how long to wait.
        """
        conn = self._connect(_SEND_WAIT)
        try:
            conn.execute("BEGIN IMMEDIATE")  # lock to make check+insert atomic
            now = time.time()  # after the lock, which may have taken a while
            longest = conn.execute(
                "SELECT MAX(tokens_out) FROM calls WHERE model=? AND ts BETWEEN ? AND ?",
                (model, now - RECENT_DAYS * _DAY, now),
            ).fetchone()[0]
            if longest:  # no recent call, or only empty replies: expect what was asked
                tokens_out = min(tokens_out, longest)
            # Rows from after now are left over from before the clock was set back.
            where = "provider=? AND model='*' AND ts BETWEEN ? AND ?"
            params: tuple[object, ...] = (provider, now - _WINDOW, now)
            if applied.scope != "provider":
                names = (model, *sorted(applied.sharing))
                where += f" AND name IN ({','.join('?' * len(names))})"
                params += names
            if applied.source == "assumed":
                # Other models with limits of their own do not use up the assumed ones.
                # The asking model counts: its requests may have waited since before
                # it learned any.
                where += (
                    " AND (name IS NULL OR name=? "
                    "OR name NOT IN (SELECT model FROM limits))"
                )
                params += (model,)
            rows: list[tuple[float, int, int]] = conn.execute(
                f"SELECT ts, tokens_in, tokens_out FROM requests WHERE {where} ORDER BY ts",
                params,
            ).fetchall()

            wait = 0.0
            # Wait until the oldest of the last rpm requests leaves.
            if capped.rpm and len(rows) >= capped.rpm:
                wait = rows[-capped.rpm][0] + _WINDOW - now
            oversized = False
            for cap, new, used in (
                (capped.tpm_in, tokens_in, [(ts, i) for ts, i, _ in rows]),
                (capped.tpm_out, tokens_out, [(ts, o) for ts, _, o in rows]),
                (
                    capped.tpm_sum,
                    tokens_in + tokens_out,
                    [(ts, i + o) for ts, i, o in rows],
                ),
            ):
                if not cap:
                    continue
                oversized = oversized or new > cap
                wait = max(wait, _wait_for_room(used, cap, new, now))

            if wait > 0.0:
                conn.execute("COMMIT")  # release lock while the caller waits
                return Grant(wait=wait)
            if oversized:
                logging.warning(  # noqa: LOG015 - as in llm/__init__
                    "%s/%s: this request alone exceeds the per-minute token cap (with %.0f%% headroom); "
                    "sending it now that the rate window is empty, though the provider may still refuse it.",
                    provider,
                    model,
                    self.headroom * 100,
                )
            conn.execute("DELETE FROM requests WHERE ts < ?", (now - _KEPT,))
            row = conn.execute(
                "INSERT INTO requests(provider, model, ts, tokens_in, tokens_out, name) VALUES (?,'*',?,?,?,?)",
                (provider, now, tokens_in, tokens_out, model),
            ).lastrowid
            conn.execute("COMMIT")
            return Grant(row=row)
        except Exception:
            with suppress(Exception):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()


def _count(value: int | None) -> int | None:
    """Return a whole number of 0 or more that SQLite can hold, and None for anything else."""
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    return value if 0 <= value <= _MOST else None


def _has_name_column(conn: sqlite3.Connection) -> bool:
    """Return whether the table has the column that 0.9.0 did not make."""
    return any(
        column[1] == "name" for column in conn.execute("PRAGMA table_info(requests)")
    )


def _wait_for_room(
    used: list[tuple[float, int]], cap: int, new: int, now: float
) -> float:
    """Return the seconds until the window has room for `new` more tokens under `cap`.

    A request bigger than `cap` on its own can never fit; it waits for an empty window instead.

    Args:
        used: Time and tokens of each request in the window, oldest first.
        cap: The most tokens in a window.
        new: The tokens of the request.
        now: The current time.

    Returns:
        0.0 if there is room now.
    """
    total = sum(tokens for _, tokens in used)
    if total + new <= cap:
        return 0.0
    if new > cap:
        return used[-1][0] + _WINDOW - now if used else 0.0
    # Wait until enough of the oldest requests have left the window.
    for ts, tokens in used:
        total -= tokens
        if total + new <= cap:
            return ts + _WINDOW - now
    return 0.0  # unreachable: with every row gone, total + new = new <= cap
