"""Tests for the catalogue cache layers and refresh."""

from __future__ import annotations

import email.message
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Self

import pytest

from emmykit.llm.catalogue import Catalogue
from emmykit.llm.models_dev import CatalogueDataError, reduce_models_dev
from emmykit.llm.refresh import (
    CACHE_FILENAME,
    CLOCK_SKEW_TOLERANCE,
    FAILED_FILENAME,
    FETCH_TIMEOUT_SECONDS,
    LOCK_FILENAME,
    MODELS_DEV_URL,
    REFRESH_RETRY_AFTER,
    SNAPSHOT_HOSTS,
    SNAPSHOT_PATH,
    FetchResult,
    default_cache_dir,
    http_fetch,
    load_catalogue,
    refresh_cache,
    write_snapshot,
)
from tests._llm_samples import FETCHED, models_dev_sample

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)
DAY = timedelta(hours=24)
OLD = NOW - timedelta(days=2)
LOGGER = "emmykit.llm.refresh"
_MODULE = sys.modules[http_fetch.__module__]


class _Fetch:
    """A fetcher that records its calls and returns, or raises, `result`."""

    def __init__(self, result: FetchResult | BaseException) -> None:
        """Remember what to return or raise."""
        self.result = result
        self.calls: list[tuple[str, str | None, float]] = []

    def __call__(self, url: str, etag: str | None, timeout: float) -> FetchResult:
        """Record the call, then answer it."""
        self.calls.append((url, etag, timeout))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _body(sample: object = None) -> bytes:
    """Encode a models.dev document, by default the sample one."""
    return json.dumps(models_dev_sample() if sample is None else sample).encode()


def _data(*, fetched_at: datetime = FETCHED) -> dict[str, Any]:
    """A valid catalogue file for the sample data, tagged ``"v1"``."""
    return reduce_models_dev(models_dev_sample(), fetched_at=fetched_at, etag='"v1"')


def _write(cache_dir: Path, content: str) -> bytes:
    """Write the cache file as given and return its bytes."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / CACHE_FILENAME).write_text(content)
    return (cache_dir / CACHE_FILENAME).read_bytes()


def _seed(cache_dir: Path, *, fetched_at: datetime) -> bytes:
    """Write a valid cache file and return its bytes."""
    return _write(cache_dir, json.dumps(_data(fetched_at=fetched_at)))


def _stored(cache_dir: Path) -> dict[str, Any]:
    """Decode the cache file."""
    data: dict[str, Any] = json.loads((cache_dir / CACHE_FILENAME).read_text())
    return data


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The messages of the warnings the module logged."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == LOGGER and record.levelno == logging.WARNING
    ]


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    """A valid bundled snapshot holding the owner's three hosts."""
    path = tmp_path / "snapshot.json"
    data = reduce_models_dev(
        models_dev_sample(),
        fetched_at=FETCHED,
        hosts=["openai", "anthropic", "mistral"],
    )
    path.write_text(json.dumps(data))
    return path


def _load(
    cache_dir: Path,
    snapshot: Path,
    fetch: _Fetch,
    *,
    refresh: str = "auto",
) -> Catalogue:
    """Call ``load_catalogue`` with the usual age limit and time."""
    return load_catalogue(
        cache_dir,
        max_age=DAY,
        refresh=refresh,
        now=NOW,
        fetch=fetch,
        snapshot_path=snapshot,
    )


def test_a_fresh_cache_is_used_without_fetching(tmp_path: Path, snapshot: Path) -> None:
    """Fails if a cache younger than ``max_age`` still causes a download."""
    _seed(tmp_path / "c", fetched_at=NOW - timedelta(hours=1))
    fetch = _Fetch(OSError("must not be called"))
    cat = _load(tmp_path / "c", snapshot, fetch)
    assert cat.layer == "cache"
    assert cat.fetched_at == NOW - timedelta(hours=1)
    assert fetch.calls == []


def test_an_old_cache_is_refreshed_with_its_etag(
    tmp_path: Path, snapshot: Path
) -> None:
    """Fails if the request is unconditional or the new data is not used."""
    _seed(tmp_path / "c", fetched_at=OLD)
    sample = models_dev_sample()
    sample["openai"]["name"] = "Renamed upstream"
    fetch = _Fetch(FetchResult(200, _body(sample), '"v2"'))
    cat = _load(tmp_path / "c", snapshot, fetch)
    assert fetch.calls == [(MODELS_DEV_URL, '"v1"', FETCH_TIMEOUT_SECONDS)]
    assert cat.layer == "cache"
    assert cat.fetched_at == NOW
    assert cat.hosts["openai"].name == "Renamed upstream"
    assert _stored(tmp_path / "c")["etag"] == '"v2"'
    assert not (tmp_path / "c" / LOCK_FILENAME).exists()


def test_a_missing_cache_is_downloaded_and_written(
    tmp_path: Path, snapshot: Path
) -> None:
    """Fails if a first run keeps the snapshot or cannot create the folder."""
    fetch = _Fetch(FetchResult(200, _body(), '"v2"'))
    cat = _load(tmp_path / "a" / "b", snapshot, fetch)
    assert fetch.calls == [(MODELS_DEV_URL, None, FETCH_TIMEOUT_SECONDS)]
    assert cat.layer == "cache"
    assert _stored(tmp_path / "a" / "b")["fetched_at"] == NOW.isoformat()


@pytest.mark.parametrize(
    "result",
    [
        OSError("down"),
        RuntimeError("not an OSError"),
        FetchResult(500),
        FetchResult(500, _body()),
        FetchResult(200, b"{not json"),
        FetchResult(200, b"[1, 2]"),
        FetchResult(200),
        FetchResult(200, json.dumps({"openai": {}}).encode()),
    ],
    ids=[
        "network",
        "unexpected",
        "status",
        "status-with-body",
        "json",
        "not-an-object",
        "no-body",
        "invalid",
    ],
)
def test_a_failed_refresh_keeps_the_last_good_copy(
    tmp_path: Path,
    snapshot: Path,
    caplog: pytest.LogCaptureFixture,
    result: FetchResult | BaseException,
) -> None:
    """Fails if a bad download raises, replaces the cache or warns twice."""
    before = _seed(tmp_path / "c", fetched_at=OLD)
    cat = _load(tmp_path / "c", snapshot, _Fetch(result))
    assert cat.layer == "stale-cache"
    assert cat.fetched_at == OLD
    assert (tmp_path / "c" / CACHE_FILENAME).read_bytes() == before
    assert len(_warnings(caplog)) == 1
    assert not (tmp_path / "c" / LOCK_FILENAME).exists()


def _seed_bulk(cache_dir: Path, *, fetched_at: datetime) -> bytes:
    """Write a cache with many more rows than the sample and return its bytes."""
    data = _data(fetched_at=fetched_at)
    row = next(iter(data["hosts"]["openai"]["models"].values()))
    data["hosts"]["bulk"] = {"models": {f"m{i}": row for i in range(200)}}
    return _write(cache_dir, json.dumps(data))


def test_a_download_with_under_half_the_cached_rows_is_rejected(
    tmp_path: Path, snapshot: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the new file is validated without comparing it to the old one."""
    before = _seed_bulk(tmp_path / "c", fetched_at=OLD)
    cat = _load(tmp_path / "c", snapshot, _Fetch(FetchResult(200, _body())))
    assert cat.layer == "stale-cache"
    assert (tmp_path / "c" / CACHE_FILENAME).read_bytes() == before
    assert "under half" in _warnings(caplog)[0]


@pytest.mark.parametrize(
    ("age", "accepted"),
    [(timedelta(days=30), False), (timedelta(days=30, seconds=1), True)],
    ids=["thirty-days", "older"],
)
def test_a_much_smaller_download_replaces_only_a_very_old_cache(
    tmp_path: Path, age: timedelta, accepted: bool
) -> None:
    """Fails if a real drop upstream freezes the cache for good, or is taken at once."""
    before = _seed_bulk(tmp_path, fetched_at=NOW - age)
    fetch = _Fetch(FetchResult(200, _body()))
    assert refresh_cache(tmp_path, now=NOW, fetch=fetch) is accepted
    assert ("bulk" not in _stored(tmp_path)["hosts"]) is accepted
    assert ((tmp_path / CACHE_FILENAME).read_bytes() != before) is accepted


def test_with_no_cache_and_no_network_the_snapshot_is_used(
    tmp_path: Path, snapshot: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a first run without a network raises or writes a cache."""
    cat = _load(tmp_path / "c", snapshot, _Fetch(OSError("down")))
    assert cat.layer == "snapshot"
    assert set(cat.hosts) == {"openai", "anthropic", "mistral"}
    assert not (tmp_path / "c" / CACHE_FILENAME).exists()
    assert len(_warnings(caplog)) == 1


def test_never_means_no_fetch_at_any_age(tmp_path: Path, snapshot: Path) -> None:
    """Fails if ``refresh="never"`` downloads for a stale or missing cache."""
    fetch = _Fetch(OSError("must not be called"))
    assert _load(tmp_path / "c", snapshot, fetch, refresh="never").layer == "snapshot"
    _seed(tmp_path / "c", fetched_at=OLD)
    cat = _load(tmp_path / "c", snapshot, fetch, refresh="never")
    assert cat.layer == "stale-cache"
    assert fetch.calls == []


def test_an_unknown_refresh_mode_is_a_value_error(
    tmp_path: Path, snapshot: Path
) -> None:
    """Fails if a misspelt mode is silently treated as one of the real ones."""
    _seed(tmp_path / "c", fetched_at=NOW)
    fetch = _Fetch(OSError("must not be called"))
    with pytest.raises(ValueError, match="'sometimes'"):
        _load(tmp_path / "c", snapshot, fetch, refresh="sometimes")
    assert fetch.calls == []


def test_not_modified_keeps_the_rows_and_counts_as_fresh(
    tmp_path: Path, snapshot: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a 304 is treated as an error or does not renew the cache date."""
    _seed(tmp_path / "c", fetched_at=OLD)
    before = _stored(tmp_path / "c")
    cat = _load(tmp_path / "c", snapshot, _Fetch(FetchResult(304)))
    assert cat.layer == "cache"
    assert cat.fetched_at == NOW
    assert _stored(tmp_path / "c") == {**before, "fetched_at": NOW.isoformat()}
    again = _Fetch(OSError("must not be called"))
    assert _load(tmp_path / "c", snapshot, again).layer == "cache"
    assert again.calls == []
    assert _warnings(caplog) == []


def test_not_modified_without_a_cache_is_a_failure(
    tmp_path: Path, snapshot: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if an unasked-for 304 raises or writes an empty cache."""
    cat = _load(tmp_path / "c", snapshot, _Fetch(FetchResult(304)))
    assert cat.layer == "snapshot"
    assert not (tmp_path / "c" / CACHE_FILENAME).exists()
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize(
    "content",
    ['{"format": 1, "hos', "[1, 2]", "null", '{"format": 99}'],
    ids=["truncated", "list", "null", "wrong-format"],
)
def test_a_truncated_cache_is_treated_as_missing(
    tmp_path: Path,
    snapshot: Path,
    caplog: pytest.LogCaptureFixture,
    content: str,
) -> None:
    """Fails if a damaged cache raises, is parsed anyway or goes unreported."""
    _write(tmp_path / "c", content)
    fetch = _Fetch(OSError("must not be called"))
    cat = _load(tmp_path / "c", snapshot, fetch, refresh="never")
    assert cat.layer == "snapshot"
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert str(tmp_path / "c" / CACHE_FILENAME) in warnings[0]


def test_a_damaged_cache_is_replaced_without_sending_its_etag(
    tmp_path: Path, snapshot: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if an unusable file's tag is sent, so a 304 could keep it forever."""
    data = _data(fetched_at=OLD)
    data["family_labs"] = {}
    _write(tmp_path / "c", json.dumps(data))
    fetch = _Fetch(FetchResult(200, _body()))
    cat = _load(tmp_path / "c", snapshot, fetch)
    assert fetch.calls == [(MODELS_DEV_URL, None, FETCH_TIMEOUT_SECONDS)]
    assert cat.layer == "cache"
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize(
    "stamp",
    ["2026-12-25T11:00:00", "yesterday", None],
    ids=["naive", "unreadable", "missing"],
)
def test_a_cache_of_unknown_age_is_stale(
    tmp_path: Path, snapshot: Path, stamp: str | None
) -> None:
    """Fails if a bad timestamp raises on comparison or counts as fresh."""
    data = _data()
    data["fetched_at"] = stamp
    _write(tmp_path / "c", json.dumps(data))
    fetch = _Fetch(OSError("down"))
    assert _load(tmp_path / "c", snapshot, fetch).layer == "stale-cache"
    assert len(fetch.calls) == 1


def test_an_unwritable_cache_folder_does_not_raise(
    tmp_path: Path, snapshot: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a folder that cannot be made raises or warns twice."""
    (tmp_path / "file").write_text("not a folder")
    cat = _load(tmp_path / "file" / "c", snapshot, _Fetch(FetchResult(200, _body())))
    assert cat.layer == "snapshot"
    assert len(_warnings(caplog)) == 1


def test_a_failed_write_keeps_the_last_good_copy(
    tmp_path: Path,
    snapshot: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a write error raises, damages the cache or leaves files behind."""
    before = _seed(tmp_path / "c", fetched_at=OLD)

    def refuse(*_args: object) -> None:
        raise PermissionError("read-only")

    monkeypatch.setattr(os, "replace", refuse)
    cat = _load(tmp_path / "c", snapshot, _Fetch(FetchResult(200, _body())))
    assert cat.layer == "stale-cache"
    assert (tmp_path / "c" / CACHE_FILENAME).read_bytes() == before
    assert [path.name for path in (tmp_path / "c").iterdir()] == [CACHE_FILENAME]
    assert len(_warnings(caplog)) == 1


def test_an_interrupt_propagates_and_releases_the_lock(tmp_path: Path) -> None:
    """Fails if Ctrl-C is swallowed or leaves the lock behind."""
    with pytest.raises(KeyboardInterrupt):
        refresh_cache(tmp_path, now=NOW, fetch=_Fetch(KeyboardInterrupt()))
    assert not (tmp_path / LOCK_FILENAME).exists()


def _mark(cache_dir: Path, content: bytes) -> None:
    """Write the marker of a failed refresh as given."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / FAILED_FILENAME).write_bytes(content)


def test_a_failed_refresh_is_not_repeated_by_the_next_load(
    tmp_path: Path, snapshot: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if every process waits for a server that is known to be down."""
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    fetch = _Fetch(TimeoutError("timed out"))
    assert _load(tmp_path / "c", snapshot, fetch).layer == "snapshot"
    marker = tmp_path / "c" / "catalogue.failed"
    assert datetime.fromisoformat(marker.read_text()) == NOW
    caplog.clear()

    assert _load(tmp_path / "c", snapshot, fetch).layer == "snapshot"

    assert len(fetch.calls) == 1
    [record] = [r for r in caplog.records if r.name == LOGGER]
    assert record.levelno == logging.DEBUG


@pytest.mark.parametrize(
    ("age", "tried"),
    [
        (REFRESH_RETRY_AFTER, 0),
        (REFRESH_RETRY_AFTER + timedelta(seconds=1), 1),
        (-CLOCK_SKEW_TOLERANCE, 0),
        (-CLOCK_SKEW_TOLERANCE - timedelta(seconds=1), 1),
    ],
    ids=["at-limit", "over", "skewed", "future"],
)
def test_a_failure_is_remembered_for_an_hour(
    tmp_path: Path, snapshot: Path, age: timedelta, tried: int
) -> None:
    """Fails if a refresh is held back too briefly, for good, or by a wrong clock."""
    assert timedelta(hours=1) == REFRESH_RETRY_AFTER
    _seed(tmp_path / "c", fetched_at=OLD)
    _mark(tmp_path / "c", (NOW - age).isoformat().encode())
    fetch = _Fetch(FetchResult(200, _body()))
    cat = _load(tmp_path / "c", snapshot, fetch)
    assert len(fetch.calls) == tried
    assert cat.layer == ("cache" if tried else "stale-cache")


@pytest.mark.parametrize(
    "content",
    [b"", b"yesterday", b"\xff\xfe", NOW.replace(tzinfo=None).isoformat().encode()],
    ids=["empty", "text", "binary", "no-zone"],
)
def test_an_unusable_failure_marker_is_ignored(
    tmp_path: Path, snapshot: Path, content: bytes
) -> None:
    """Fails if a damaged marker stops refreshes or raises."""
    _mark(tmp_path / "c", content)
    fetch = _Fetch(FetchResult(200, _body()))
    assert _load(tmp_path / "c", snapshot, fetch).layer == "cache"


def test_a_successful_refresh_removes_the_failure_marker(tmp_path: Path) -> None:
    """Fails if an explicit refresh is held back, or an old failure outlives it."""
    _mark(tmp_path, NOW.isoformat().encode())
    fetch = _Fetch(FetchResult(200, _body()))
    assert refresh_cache(tmp_path, now=NOW, fetch=fetch) is True
    assert not (tmp_path / FAILED_FILENAME).exists()


def test_a_held_lock_is_not_a_failure(tmp_path: Path) -> None:
    """Fails if another process's download stops this one from trying later."""
    (tmp_path / LOCK_FILENAME).touch()
    fetch = _Fetch(OSError("must not be called"))
    assert refresh_cache(tmp_path, now=NOW, fetch=fetch) is False
    assert not (tmp_path / FAILED_FILENAME).exists()


def test_a_marker_that_cannot_be_written_changes_nothing_else(
    tmp_path: Path, snapshot: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a problem with the marker raises or hides the real failure."""
    (tmp_path / "c" / FAILED_FILENAME).mkdir(parents=True)
    fetch = _Fetch(OSError("down"))
    assert _load(tmp_path / "c", snapshot, fetch).layer == "snapshot"
    assert ["down" in warning for warning in _warnings(caplog)] == [True]


def test_a_recent_lock_skips_the_refresh_and_an_old_one_does_not(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a held lock is ignored, removed or warned about, or never expires."""
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    lock = tmp_path / LOCK_FILENAME
    lock.touch()
    recent = time.time() - 100
    os.utime(lock, (recent, recent))
    fetch = _Fetch(FetchResult(200, _body()))
    assert refresh_cache(tmp_path, now=NOW, fetch=fetch) is False
    assert fetch.calls == []
    assert lock.exists()
    assert _warnings(caplog) == []
    assert [r.levelno for r in caplog.records if r.name == LOGGER] == [logging.DEBUG]

    old = time.time() - 121
    os.utime(lock, (old, old))
    assert refresh_cache(tmp_path, now=NOW, fetch=fetch) is True
    assert len(fetch.calls) == 1
    assert not lock.exists()


def _date_lock(lock: Path, seconds_from_now: float) -> None:
    """Set the modification time of a lock, or of the link at its path."""
    stamp = time.time() + seconds_from_now
    os.utime(lock, (stamp, stamp), follow_symlinks=False)


@pytest.mark.parametrize(
    ("seconds_ahead", "refreshed"),
    [(3600, True), (60, False)],
    ids=["hour-ahead", "minute-ahead"],
)
def test_a_lock_dated_in_the_future(
    tmp_path: Path, seconds_ahead: int, refreshed: bool
) -> None:
    """Fails if a lock from a wrong clock blocks refreshes, or skew frees one."""
    lock = tmp_path / LOCK_FILENAME
    lock.touch()
    _date_lock(lock, seconds_ahead)
    fetch = _Fetch(FetchResult(200, _body()))
    assert refresh_cache(tmp_path, now=NOW, fetch=fetch) is refreshed
    assert len(fetch.calls) == int(refreshed)


def test_an_abandoned_dangling_symlink_lock_is_cleared(tmp_path: Path) -> None:
    """Fails if the lock's age is read through the link and so never found."""
    lock = tmp_path / LOCK_FILENAME
    lock.symlink_to(tmp_path / "nowhere")
    _date_lock(lock, -121)
    fetch = _Fetch(FetchResult(200, _body()))
    assert refresh_cache(tmp_path, now=NOW, fetch=fetch) is True
    assert not lock.is_symlink()
    assert not (tmp_path / "nowhere").exists()


@pytest.mark.parametrize(
    "ahead",
    [timedelta(days=1), timedelta(minutes=5, seconds=1)],
    ids=["day", "just-over"],
)
def test_a_cache_dated_beyond_the_clock_tolerance_is_stale(
    tmp_path: Path, snapshot: Path, ahead: timedelta
) -> None:
    """Fails if a date from a wrong clock stops refreshes until it is reached."""
    _seed(tmp_path / "c", fetched_at=NOW + ahead)
    fetch = _Fetch(OSError("down"))
    cat = _load(tmp_path / "c", snapshot, fetch, refresh="never")
    assert cat.layer == "stale-cache"
    assert fetch.calls == []
    assert _load(tmp_path / "c", snapshot, fetch).layer == "stale-cache"
    assert len(fetch.calls) == 1


@pytest.mark.parametrize(
    "ahead",
    [timedelta(minutes=2), timedelta(minutes=5)],
    ids=["two-minutes", "at-limit"],
)
def test_a_cache_dated_within_the_clock_tolerance_is_fresh(
    tmp_path: Path, snapshot: Path, ahead: timedelta
) -> None:
    """Fails if ordinary clock skew between machines forces a download."""
    _seed(tmp_path / "c", fetched_at=NOW + ahead)
    fetch = _Fetch(OSError("must not be called"))
    assert _load(tmp_path / "c", snapshot, fetch).layer == "cache"
    assert fetch.calls == []


@pytest.mark.parametrize(
    ("age", "expected"),
    [(timedelta(days=30), []), (timedelta(days=31), ["31 days"])],
    ids=["thirty", "thirty-one"],
)
def test_data_older_than_thirty_days_is_warned_about(
    tmp_path: Path,
    snapshot: Path,
    caplog: pytest.LogCaptureFixture,
    age: timedelta,
    expected: list[str],
) -> None:
    """Fails if old data goes unmentioned, or the limit is off by a day."""
    _seed(tmp_path / "c", fetched_at=NOW - age)
    fetch = _Fetch(OSError("must not be called"))
    _load(tmp_path / "c", snapshot, fetch, refresh="never")
    warnings = _warnings(caplog)
    assert len(warnings) == len(expected)
    assert all(text in warning for text, warning in zip(expected, warnings))


def test_an_old_snapshot_is_warned_about(
    tmp_path: Path, snapshot: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the age check covers only the cache."""
    load_catalogue(
        tmp_path / "c",
        max_age=DAY,
        refresh="never",
        now=FETCHED + timedelta(days=45),
        snapshot_path=snapshot,
    )
    assert len(_warnings(caplog)) == 1
    assert "45 days" in _warnings(caplog)[0]


@pytest.mark.parametrize("content", [None, "[1]"], ids=["missing", "damaged"])
def test_an_unusable_snapshot_with_no_cache_names_its_path(
    tmp_path: Path, content: str | None
) -> None:
    """Fails if the last layer fails with an error that does not say which file."""
    path = tmp_path / "gone.json"
    if content is not None:
        path.write_text(content)
    with pytest.raises(CatalogueDataError, match="gone.json"):
        _load(tmp_path / "c", path, _Fetch(OSError("down")))


def test_the_snapshot_path_is_inside_the_package() -> None:
    """Fails if the default points somewhere the build does not ship."""
    assert SNAPSHOT_PATH.parts[-4:] == (
        "emmykit",
        "llm",
        "data",
        "catalogue_snapshot.json",
    )


def test_write_snapshot_keeps_only_the_named_hosts_and_all_family_labs(
    tmp_path: Path,
) -> None:
    """Fails if other hosts are kept, or family evidence is lost with them."""
    dest = tmp_path / "data" / "s.json"
    fetch = _Fetch(FetchResult(200, _body(), '"v2"'))
    write_snapshot(dest, now=NOW, hosts=["openai"], fetch=fetch)
    data = json.loads(dest.read_text())
    assert fetch.calls == [(MODELS_DEV_URL, None, FETCH_TIMEOUT_SECONDS)]
    assert list(data["hosts"]) == ["openai"]
    assert data["family_labs"]["mistral-small"] == "mistral"
    assert data["fetched_at"] == NOW.isoformat()
    assert dest.read_text().endswith("\n")


def test_the_order_of_a_download_does_not_reach_the_file(tmp_path: Path) -> None:
    """Fails if rows that only moved at the source show up as changes.

    models.dev does not keep its hosts and models in a fixed order.
    """
    sample = models_dev_sample()
    moved = {
        host: {**fields, "models": dict(reversed(fields["models"].items()))}
        for host, fields in reversed(sample.items())
    }
    assert list(moved) != list(sample)
    for name, content in (("a.json", sample), ("b.json", moved)):
        fetch = _Fetch(FetchResult(200, _body(content)))
        write_snapshot(
            tmp_path / name, now=NOW, hosts=["openai", "mistral"], fetch=fetch
        )
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


@pytest.mark.parametrize(
    ("result", "error"),
    [
        (OSError("down"), OSError),
        (FetchResult(500, _body()), CatalogueDataError),
        (FetchResult(200, b"{not json"), ValueError),
        (FetchResult(200, _body({"openai": {}})), CatalogueDataError),
    ],
    ids=["network", "status", "json", "invalid"],
)
def test_write_snapshot_raises_when_the_download_fails(
    tmp_path: Path,
    result: FetchResult | BaseException,
    error: type[Exception],
) -> None:
    """Fails if a release step succeeds while writing nothing or bad data."""
    dest = tmp_path / "s.json"
    dest.write_text("previous")
    with pytest.raises(error):
        write_snapshot(dest, now=NOW, hosts=["openai"], fetch=_Fetch(result))
    assert dest.read_text() == "previous"


def _snapshot_sample() -> dict[str, Any]:
    """The sample with a row on every host that a snapshot holds."""
    sample = models_dev_sample()
    for host_id in SNAPSHOT_HOSTS:
        sample.setdefault(host_id, {**sample["mistral"], "id": host_id})
    return sample


def _without_prices(host: dict[str, Any]) -> dict[str, Any]:
    """Copy a models.dev host whose models have no prices."""
    models = {
        key: {field: value for field, value in row.items() if field != "cost"}
        for key, row in host["models"].items()
    }
    return {**host, "models": models}


def test_write_snapshot_accepts_incomplete_rows_on_a_host_that_is_not_required(
    tmp_path: Path,
) -> None:
    """Fails if unpriced image models on Groq can block a release."""
    sample = _snapshot_sample()
    sample["groq"] = _without_prices(sample["groq"])
    dest = tmp_path / "s.json"
    write_snapshot(dest, now=NOW, fetch=_Fetch(FetchResult(200, _body(sample))))
    assert set(json.loads(dest.read_text())["hosts"]) == set(SNAPSHOT_HOSTS)


def test_write_snapshot_refuses_incomplete_rows_on_a_required_host(
    tmp_path: Path,
) -> None:
    """Fails if a main host may lose its prices in a release."""
    sample = _snapshot_sample()
    sample["mistral"] = _without_prices(sample["mistral"])
    fetch = _Fetch(FetchResult(200, _body(sample)))
    with pytest.raises(CatalogueDataError, match="'mistral' has both prices on only 0"):
        write_snapshot(tmp_path / "s.json", now=NOW, fetch=fetch)


@pytest.mark.parametrize("models", [None, {}], ids=["missing", "empty"])
def test_write_snapshot_refuses_a_host_without_rows(
    tmp_path: Path, models: dict[str, Any] | None
) -> None:
    """Fails if a host can drop out of the snapshot unnoticed."""
    sample = _snapshot_sample()
    if models is None:
        del sample["groq"]
    else:
        sample["groq"]["models"] = models
    fetch = _Fetch(FetchResult(200, _body(sample)))
    with pytest.raises(CatalogueDataError, match="no models for host 'groq'"):
        write_snapshot(tmp_path / "s.json", now=NOW, fetch=fetch)
    assert not (tmp_path / "s.json").exists()


def test_default_cache_dir_honours_the_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if a variable is ignored, read at import or ranked wrongly."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("EMMYKIT_LLM_CACHE_DIR", str(tmp_path / "mine"))
    assert default_cache_dir() == tmp_path / "mine"
    monkeypatch.delenv("EMMYKIT_LLM_CACHE_DIR")
    assert default_cache_dir() == tmp_path / "xdg" / "emmykit" / "llm"


@pytest.mark.parametrize(
    ("platform", "folder"), [("linux", ".cache"), ("darwin", "Library/Caches")]
)
def test_default_cache_dir_without_variables_is_under_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str, folder: str
) -> None:
    """Fails if the platform default is wrong."""
    monkeypatch.delenv("EMMYKIT_LLM_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("sys.platform", platform)
    assert default_cache_dir() == tmp_path / folder / "emmykit" / "llm"


class _Clock:
    """A monotonic clock that only moves when a test moves it."""

    def __init__(self) -> None:
        """Start at an arbitrary time."""
        self.now = 1000.0

    def __call__(self) -> float:
        """Return the time."""
        return self.now


class _Response:
    """A minimal stand-in for what ``urlopen`` returns."""

    status = 200

    def __init__(
        self,
        chunks: tuple[bytes, ...] = (b"body",),
        clock: _Clock | None = None,
        seconds_per_chunk: float = 0.0,
    ) -> None:
        """Serve a body in chunks, each taking some time, with an entity tag."""
        self.headers = email.message.Message()
        self.headers["ETag"] = '"v9"'
        self.chunks = list(chunks)
        self.clock = clock
        self.seconds_per_chunk = seconds_per_chunk

    def __enter__(self) -> Self:
        """Enter the context."""
        return self

    def __exit__(self, *_args: object) -> None:
        """Leave the context."""

    def read1(self, _size: int = -1) -> bytes:
        """Return the next chunk, as one read from the network would."""
        if not self.chunks:
            return b""
        if self.clock:
            self.clock.now += self.seconds_per_chunk
        return self.chunks.pop(0)

    def read(self, _size: int = -1) -> bytes:
        """Return all that is left, as a read that waits for everything would."""
        return b"".join(iter(self.read1, b""))


def _stub_urlopen(
    monkeypatch: pytest.MonkeyPatch, answer: Callable[[], _Response]
) -> list[tuple[urllib.request.Request, float]]:
    """Replace ``urlopen`` and record the requests it is given."""
    seen: list[tuple[urllib.request.Request, float]] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> _Response:
        seen.append((request, timeout))
        return answer()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return seen


@pytest.mark.parametrize("etag", ['"v1"', None], ids=["conditional", "plain"])
def test_http_fetch_returns_the_body_and_etag(
    monkeypatch: pytest.MonkeyPatch, etag: str | None
) -> None:
    """Fails if a header, the timeout, the body or the tag is dropped."""
    seen = _stub_urlopen(monkeypatch, _Response)
    result = http_fetch("https://example.invalid/api.json", etag, 7.0)
    assert result == FetchResult(200, b"body", '"v9"')
    ((request, timeout),) = seen
    assert request.full_url == "https://example.invalid/api.json"
    assert timeout == 7.0
    assert request.get_header("User-agent") == "emmykit"
    assert request.get_header("If-none-match") == etag


def _http_error(code: int) -> Callable[[], _Response]:
    """An answer that raises the error urllib raises for a status."""

    def answer() -> _Response:
        raise urllib.error.HTTPError(
            "https://example.invalid", code, "status", email.message.Message(), None
        )

    return answer


def test_http_fetch_reports_not_modified(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails if urllib's exception for a 304 reaches the caller."""
    _stub_urlopen(monkeypatch, _http_error(304))
    assert http_fetch("https://example.invalid", '"v1"', 1.0) == FetchResult(304)


@pytest.mark.parametrize("code", [404, 500])
def test_http_fetch_raises_other_statuses(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """Fails if every HTTP error is mistaken for "not modified"."""
    _stub_urlopen(monkeypatch, _http_error(code))
    with pytest.raises(urllib.error.HTTPError) as caught:
        http_fetch("https://example.invalid", None, 1.0)
    assert caught.value.code == code


def test_http_fetch_returns_a_chunked_body_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if chunks are lost or reordered, or a body at the cap is refused."""
    monkeypatch.setattr(_MODULE, "FETCH_MAX_BYTES", 6, raising=False)
    _stub_urlopen(monkeypatch, lambda: _Response((b"ab", b"cd", b"ef")))
    result = http_fetch("https://example.invalid", None, 1.0)
    assert result.body == b"abcdef"


def test_http_fetch_stops_a_body_over_the_size_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if an endless body is collected in memory without limit."""
    monkeypatch.setattr(_MODULE, "FETCH_MAX_BYTES", 5, raising=False)
    response = _Response((b"ab",) * 10)
    _stub_urlopen(monkeypatch, lambda: response)
    with pytest.raises(OSError, match="size limit of 5 bytes"):
        http_fetch("https://example.invalid", None, 1.0)
    assert len(response.chunks) == 7


def test_http_fetch_stops_a_trickled_body_at_the_time_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a slow server can hold a caller for as long as it likes."""
    clock = _Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    monkeypatch.setattr(_MODULE, "FETCH_TOTAL_SECONDS", 10, raising=False)
    response = _Response((b"a",) * 10, clock, seconds_per_chunk=4.0)
    _stub_urlopen(monkeypatch, lambda: response)
    with pytest.raises(OSError, match="time limit of 10 seconds"):
        http_fetch("https://example.invalid", None, 1.0)
    assert len(response.chunks) == 7


def test_http_fetch_counts_the_wait_for_the_response_in_the_time_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if the clock starts only when the body starts to arrive."""
    clock = _Clock()
    monkeypatch.setattr(time, "monotonic", clock)

    def answer() -> _Response:
        clock.now += 61
        return _Response()

    _stub_urlopen(monkeypatch, answer)
    with pytest.raises(OSError, match="time limit"):
        http_fetch("https://example.invalid", None, 1.0)


def test_http_fetch_lets_a_network_error_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a network failure is turned into a result."""

    def answer() -> _Response:
        raise urllib.error.URLError("no route")

    _stub_urlopen(monkeypatch, answer)
    with pytest.raises(OSError, match="no route"):
        http_fetch("https://example.invalid", None, 1.0)
