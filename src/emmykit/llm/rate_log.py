"""The SQLite log of requests that all programs on a computer share, to keep to rate limits.

Each request is a row in the table `requests`. `model` is always "*" and `name`
holds the model, so that emmykit 0.9.0, which counts the rows with "*", can use
the same file. No problem with the file raises: the request is then let through.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import suppress
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from emmykit.llm.rate_limits import AppliedLimits, RateLimits

if TYPE_CHECKING:
    import sqlite3

_WINDOW = 60.0  # seconds
_KEPT = 86_400.0  # seconds; older rows are deleted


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
        # Apply headroom so we don't run into boundary flapping
        capped = RateLimits(
            *(int(limit * self.headroom) for limit in astuple(applied.limits))
        )
        if capped == RateLimits():  # nothing is limited, so there is nothing to log
            return Grant()
        try:
            self._prepare_file()
        except Exception as error:  # noqa: BLE001 - fail open
            logging.warning(  # noqa: LOG015 - as in llm/__init__
                "Rate throttling skipped: can't use the rate log at %s: %s",
                self.path,
                error,
            )
            return Grant()
        try:
            return self._reserve(
                provider, model, capped, applied.scope, int(tokens_in), int(tokens_out)
            )
        except Exception as error:  # noqa: BLE001 - fail open
            logging.debug(  # noqa: LOG015 - as in llm/__init__
                "Rate throttling skipped for %s/%s: %s", provider, model, error
            )
            return Grant()

    def _connect(self) -> sqlite3.Connection:
        """Open the file, with transactions left to the caller."""
        import sqlite3  # not at import time: a Python built without it can still call models

        return sqlite3.connect(os.fspath(self.path), timeout=5.0, isolation_level=None)

    def _prepare_file(self) -> None:
        """Make the folder, the table and the index, and add what an earlier version did not make."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS requests(
                provider   TEXT NOT NULL,
                model      TEXT NOT NULL,   -- always '*'
                ts         REAL NOT NULL,   -- time.time()
                tokens_in  INTEGER NOT NULL,
                tokens_out INTEGER NOT NULL,
                name       TEXT             -- the model; NULL in rows of 0.9.0
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_req_scope ON requests(provider, model, ts)"
            )
            if not _has_name_column(conn):
                conn.execute(
                    "BEGIN IMMEDIATE"
                )  # closing the connection rolls back, if this fails
                if not _has_name_column(
                    conn
                ):  # another program may have added it meanwhile
                    conn.execute("ALTER TABLE requests ADD COLUMN name TEXT")
                conn.execute("COMMIT")
        finally:
            conn.close()

    def _reserve(
        self,
        provider: str,
        model: str,
        capped: RateLimits,
        scope: str,
        tokens_in: int,
        tokens_out: int,
    ) -> Grant:
        """Check and insert under one write lock; see reserve().

        Args:
            provider: The display name of the model's host.
            model: The model's canonical name.
            capped: The limits with the headroom taken off.
            scope: "provider" or "model".
            tokens_in: Tokens of the prompt.
            tokens_out: The longest reply asked for.

        Returns:
            The reservation, or how long to wait.
        """
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")  # lock to make check+insert atomic
            where = "provider=? AND model='*' AND ts>=?"
            params: tuple[object, ...] = (provider, now - _WINDOW)
            if scope == "model":
                where += " AND name=?"
                params += (model,)
            rows: list[tuple[float, int, int]] = conn.execute(
                f"SELECT ts, tokens_in, tokens_out FROM requests WHERE {where} ORDER BY ts",
                params,
            ).fetchall()

            wait = 0.0
            if (
                capped.rpm and len(rows) >= capped.rpm
            ):  # until the oldest of the last rpm requests leaves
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
