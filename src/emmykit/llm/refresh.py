"""Loading the downloaded documents from their cache layers, and refreshing them.

There are three documents: the catalogue, and two that hold scores (Epoch's index
and models.dev's benchmarks). Each has its own files, and one implementation
serves them all. Three layers are tried in this order: a fresh copy in the cache
folder, the last good copy there, and a snapshot bundled in the package. A
refresh never raises into a caller: whatever goes wrong, the last good copy is
left as it was. For the benchmarks, a snapshot made for the scoring rule in force
comes before a cached copy that was made for another one.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

from emmykit.file_io import _replace_atomically
from emmykit.llm.catalogue import DEFAULT_HOSTS, Catalogue
from emmykit.llm.models_dev import (
    REQUIRED_HOSTS,
    CatalogueDataError,
    parse_catalogue_file,
    reduce_models_dev,
    validate_catalogue_file,
)
from emmykit.llm.scores_data import (
    BENCHMARKS_URL,
    EPOCH_URL,
    Benchmarks,
    EpochIndex,
    MetricId,
    ScoresData,
    ScoresDataError,
    parse_benchmarks_file,
    parse_epoch_index_file,
    reduce_benchmarks,
    reduce_epoch_index,
    validate_benchmarks_file,
    validate_epoch_index_file,
)

MODELS_DEV_URL: Final = "https://models.dev/api.json"
CACHE_FILENAME: Final = "catalogue.json"
LOCK_FILENAME: Final = "catalogue.lock"
FAILED_FILENAME: Final = "catalogue.failed"
REFRESH_RETRY_AFTER: Final = timedelta(hours=1)
# Skills move slowly, and the two scores downloads are large.
SCORES_MAX_AGE: Final = timedelta(days=7)
LOCK_STALE_SECONDS: Final = 120.0
FETCH_TIMEOUT_SECONDS: Final = 15.0
# Under LOCK_STALE_SECONDS, so a download normally ends before its lock goes
# stale. It can still outlive it: the limit is not checked while the server is
# sending its status line and headers, which it can do as slowly as it likes.
FETCH_TOTAL_SECONDS: Final = 60.0
FETCH_MAX_BYTES: Final = 64 * 1024 * 1024
CLOCK_SKEW_TOLERANCE: Final = timedelta(minutes=5)
_CHUNK_BYTES: Final = 64 * 1024
STALE_WARNING_AGE: Final = timedelta(days=30)
SNAPSHOT_PATH: Final = Path(__file__).parent / "data" / "catalogue_snapshot.json"
SNAPSHOT_HOSTS: Final = DEFAULT_HOSTS
EPOCH_CACHE_FILENAME: Final = "epoch_index.json"
BENCHMARKS_CACHE_FILENAME: Final = "benchmarks.json"
EPOCH_SNAPSHOT_PATH: Final = (
    Path(__file__).parent / "data" / "epoch_index_snapshot.json"
)
BENCHMARKS_SNAPSHOT_PATH: Final = (
    Path(__file__).parent / "data" / "benchmarks_snapshot.json"
)

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FetchResult:
    """The answer to a download request.

    Attributes:
        status: HTTP status code.
        body: The content, when there is any.
        etag: The entity tag it was served with.
    """

    status: int
    body: bytes | None = None
    etag: str | None = None


# Called with (url, etag, timeout).
type Fetcher = Callable[[str, str | None, float], FetchResult]

# Called with a finished message about a problem.
type _Report = Callable[[str], object]


def default_cache_dir() -> Path:
    """Find the folder that holds the cached documents.

    Returns:
        ``$EMMYKIT_LLM_CACHE_DIR`` if set, else ``<cache>/emmykit/llm``, where
        ``<cache>`` is ``$XDG_CACHE_HOME``, else ``~/Library/Caches`` on macOS
        or ``~/.cache`` elsewhere.
    """
    override = os.environ.get("EMMYKIT_LLM_CACHE_DIR")
    if override:
        return Path(override)
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / (
        "Library/Caches" if sys.platform == "darwin" else ".cache"
    )
    return Path(cache) / "emmykit" / "llm"


def _read_body(response: Any, deadline: float) -> bytes:
    """Read a response body within the time and size limits.

    Args:
        response: An open response from ``urlopen``.
        deadline: The ``time.monotonic`` value by which it must have arrived.

    Returns:
        The whole body.

    Raises:
        OSError: A limit was reached, or reading failed.
    """
    body = bytearray()
    while True:
        if time.monotonic() > deadline:
            raise OSError(
                f"Download exceeded the time limit of {FETCH_TOTAL_SECONDS:g} seconds"
            )
        # read1 returns what one network read gives; read would wait to fill
        # the chunk, and a trickling server could then hold it for hours.
        chunk = response.read1(_CHUNK_BYTES)
        if not chunk:
            return bytes(body)
        body += chunk
        if len(body) > FETCH_MAX_BYTES:
            raise OSError(
                f"Download exceeded the size limit of {FETCH_MAX_BYTES} bytes"
            )


def http_fetch(url: str, etag: str | None, timeout: float) -> FetchResult:
    """Download a URL, conditionally when an entity tag is given.

    Args:
        url: What to download.
        etag: Entity tag of the copy already held, if any.
        timeout: Seconds to wait for each network operation. The whole download
            is also limited to ``FETCH_TOTAL_SECONDS``, checked once the
            response headers are in and then between reads.

    Returns:
        The response; status 304 means the held copy is still current.

    Raises:
        OSError: The server cannot be reached, answers with an error status, or
            takes longer or sends more than the limits allow.
    """
    headers = {"User-Agent": "emmykit"}
    if etag:
        headers["If-None-Match"] = etag
    request = urllib.request.Request(url, headers=headers)
    deadline = time.monotonic() + FETCH_TOTAL_SECONDS
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = _read_body(response, deadline)
            return FetchResult(response.status, body, response.headers.get("ETag"))
    except urllib.error.HTTPError as error:
        if error.code == 304:
            return FetchResult(304)
        raise


@dataclass(frozen=True)
class _Document[T: (Catalogue, EpochIndex, Benchmarks)]:
    """What sets one cached document apart; every other rule is common to all.

    Attributes:
        label: What log messages call it.
        noun: What the error about a missing copy calls it.
        url: Where it is downloaded from.
        cache_filename: Its file in the cache folder.
        lock_filename: Its lock file there.
        failed_filename: Its marker of a failed refresh there.
        error: Raised for a download or a snapshot that cannot be used.
        reduce: Turns a downloaded body, the fetch time and the entity tag into
            the content of the cache file.
        validate: Raises if a file is unfit to be used, or to replace the
            previous one when that is given. The last argument says that the
            previous one is over ``STALE_WARNING_AGE`` old: a source that has
            really become much smaller must not freeze it for good.
        parse: Turns a file into its parsed form, marked with a layer.
        suits: Whether a cached copy holds what is asked for. One that does not
            is never fresh, and is replaced by a full download. Until then a
            snapshot that suits is used in its place.
        guards_snapshot: Whether a download has to be fit to replace the
            snapshot too, when that is the copy in use.
    """

    label: str
    noun: str
    url: str
    cache_filename: str
    lock_filename: str
    failed_filename: str
    error: type[ValueError]
    reduce: Callable[[bytes, datetime, str | None], dict[str, Any]]
    validate: Callable[[dict[str, Any], dict[str, Any] | None, bool], None]
    parse: Callable[[dict[str, Any], str], T]
    suits: Callable[[T], bool] = lambda _parsed: True
    guards_snapshot: bool = False


_CATALOGUE: Final = _Document[Catalogue](
    label="LLM catalogue",
    noun="catalogue",
    url=MODELS_DEV_URL,
    cache_filename=CACHE_FILENAME,
    lock_filename=LOCK_FILENAME,
    failed_filename=FAILED_FILENAME,
    error=CatalogueDataError,
    reduce=lambda body, now, etag: reduce_models_dev(
        json.loads(body), fetched_at=now, etag=etag
    ),
    validate=lambda data, previous, outdated: validate_catalogue_file(
        data, previous=None if outdated else previous
    ),
    parse=lambda data, layer: parse_catalogue_file(data, layer=layer),
)

_EPOCH_INDEX: Final = _Document[EpochIndex](
    label="Epoch index",
    noun="Epoch index",
    url=EPOCH_URL,
    cache_filename=EPOCH_CACHE_FILENAME,
    lock_filename="epoch_index.lock",
    failed_filename="epoch_index.failed",
    error=ScoresDataError,
    reduce=lambda body, now, etag: reduce_epoch_index(body, fetched_at=now, etag=etag),
    validate=lambda data, previous, outdated: validate_epoch_index_file(
        data, previous=None if outdated else previous
    ),
    parse=lambda data, layer: parse_epoch_index_file(data, layer=layer),
    guards_snapshot=True,
)


def _benchmarks_document(code_metrics: Collection[MetricId]) -> _Document[Benchmarks]:
    """Describe the benchmarks document for the metrics of a scoring rule.

    Args:
        code_metrics: The metrics that the rule reads. A copy reduced with any
            others does not suit.

    Returns:
        The document.
    """
    metrics = frozenset(code_metrics)
    return _Document(
        label="benchmarks",
        noun="benchmarks",
        url=BENCHMARKS_URL,
        cache_filename=BENCHMARKS_CACHE_FILENAME,
        lock_filename="benchmarks.lock",
        failed_filename="benchmarks.failed",
        error=ScoresDataError,
        reduce=lambda body, now, etag: reduce_benchmarks(
            body, code_metrics=metrics, fetched_at=now, etag=etag
        ),
        validate=lambda data, previous, outdated: validate_benchmarks_file(
            data, previous=previous, outdated=outdated
        ),
        parse=lambda data, layer: parse_benchmarks_file(data, layer=layer),
        suits=lambda benchmarks: benchmarks.metrics.keys() == metrics,
        guards_snapshot=True,
    )


def _read_file[T: (Catalogue, EpochIndex, Benchmarks)](
    document: _Document[T], path: Path
) -> tuple[dict[str, Any], T]:
    """Read, validate and parse a cache or snapshot file.

    Args:
        document: The document it holds.
        path: The file.

    Returns:
        The decoded file and its parsed form. The layer of the parsed form is
        always ``"stale-cache"``, for a snapshot too: the caller sets the one
        that holds.

    Raises:
        Exception: Whatever makes the file unreadable or unfit for use.
    """
    data = json.loads(path.read_bytes())
    document.validate(data, None, False)
    return data, document.parse(data, "stale-cache")


def _read_cache[T: (Catalogue, EpochIndex, Benchmarks)](
    document: _Document[T], path: Path, report: _Report
) -> tuple[dict[str, Any], T] | None:
    """Read the cache file if it is there and usable.

    Args:
        document: The document it holds.
        path: The cache file.
        report: Told about a file that cannot be used.

    Returns:
        The decoded file and its parsed form, or ``None``.
    """
    try:
        return _read_file(document, path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except Exception as error:  # noqa: BLE001 - any failure means unusable
        report(f"Ignoring unusable {document.label} {path}: {error!r}")
        return None


def _checked_body(result: FetchResult, error: type[ValueError]) -> bytes:
    """Return the content of a successful response.

    Args:
        result: The response.
        error: What to raise if there is none.

    Returns:
        The body.

    Raises:
        ValueError: The status is not 200 or there is no content; of the type
            given by ``error``.
    """
    if result.status != 200 or result.body is None:
        size = len(result.body or b"")
        raise error(f"Unusable download: status {result.status}, {size} bytes")
    return result.body


def _write_file(path: Path, data: dict[str, Any]) -> None:
    """Replace a cache or snapshot file atomically.

    Keys are sorted, because the sources do not keep theirs in a fixed order:
    rows that only moved would look like changes, and could settle a tie
    between two models differently.

    Args:
        path: The file to replace; its folder must exist.
        data: The new content.
    """
    payload = (json.dumps(data, indent=1, sort_keys=True) + "\n").encode()
    _replace_atomically(path, payload, append=False)


def _better_snapshot[T: (Catalogue, EpochIndex, Benchmarks)](
    document: _Document[T], cached: T | None, path: Path
) -> tuple[dict[str, Any], T] | None:
    """Read the snapshot if it is to be used in place of the cached copy.

    Args:
        document: The document.
        cached: The cached copy, fresh or not, if there is a usable one.
        path: The snapshot file.

    Returns:
        The decoded snapshot and its parsed form, or ``None`` if the cached copy
        suits, if the snapshot is unusable, or if neither of them suits.
    """
    if cached is not None and document.suits(cached):
        return None
    found = _read_cache(document, path, _logger.debug)
    if found and (cached is None or document.suits(found[1])):
        return found
    return None


def _update_cache[T: (Catalogue, EpochIndex, Benchmarks)](
    document: _Document[T],
    path: Path,
    now: datetime,
    fetch: Fetcher,
    snapshot_path: Path,
) -> None:
    """Fetch a document and replace its cache file if the result is good.

    Args:
        document: The document.
        path: The cache file.
        now: Time to record as the fetch time.
        fetch: Downloads the document.
        snapshot_path: The snapshot file.

    Raises:
        Exception: The download, its content or the write failed; the cache
            file is then unchanged.
    """
    # An unusable file is reported by whoever loads it, so only note it here.
    found = _read_cache(document, path, _logger.debug)
    # A copy that does not suit must not be renewed by a "not modified" answer.
    renewable = found[0] if found and document.suits(found[1]) else None
    etag = renewable.get("etag") if renewable else None
    result = fetch(document.url, etag, FETCH_TIMEOUT_SECONDS)
    if result.status == 304 and renewable is not None:
        data = {**renewable, "fetched_at": now.isoformat()}
    else:
        data = document.reduce(_checked_body(result, document.error), now, result.etag)
        in_use = found
        if document.guards_snapshot:
            cached = found[1] if found else None
            in_use = _better_snapshot(document, cached, snapshot_path) or found
        age = _age(in_use[1], now) if in_use else None
        outdated = age is not None and age > STALE_WARNING_AGE
        document.validate(data, in_use[0] if in_use else None, outdated)
    _write_file(path, data)


def _acquire_lock(lock: Path) -> bool:
    """Create the lock file, replacing one that has been left behind.

    Args:
        lock: The lock file.

    Returns:
        ``False`` if another process holds the lock: one dated within
        ``LOCK_STALE_SECONDS`` of now, on either side.

    Raises:
        OSError: The lock file cannot be created.
    """
    for _ in range(2):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except FileExistsError:
            with contextlib.suppress(FileNotFoundError):
                # lstat, so a dangling link has an age too.
                if abs(time.time() - lock.lstat().st_mtime) < LOCK_STALE_SECONDS:
                    return False
                lock.unlink()
    return False


def _record_failure(marker: Path, now: datetime) -> None:
    """Note when a refresh failed; not being able to is no further problem."""
    with contextlib.suppress(OSError):
        _replace_atomically(marker, now.isoformat().encode(), append=False)


def _failed_recently(marker: Path, now: datetime) -> bool:
    """Say whether a refresh failed so recently that it is too early for another.

    Args:
        marker: The file that ``_record_failure`` writes.
        now: The current time, with a time zone.

    Returns:
        ``True`` if the time in the marker is at most ``REFRESH_RETRY_AFTER``
        ago and at most ``CLOCK_SKEW_TOLERANCE`` ahead. ``False`` if there is
        no marker, or none that can be read.
    """
    try:
        failed_at = datetime.fromisoformat(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if failed_at.utcoffset() is None:
        return False
    return -CLOCK_SKEW_TOLERANCE <= now - failed_at <= REFRESH_RETRY_AFTER


def _refresh[T: (Catalogue, EpochIndex, Benchmarks)](
    document: _Document[T],
    cache_dir: Path,
    *,
    now: datetime,
    fetch: Fetcher,
    snapshot_path: Path,
    report: _Report,
) -> bool:
    """Bring one cached document up to date, recording a failure.

    Args:
        document: The document.
        cache_dir: The cache folder; created if missing.
        now: The current time, with a time zone.
        fetch: Downloads the document.
        snapshot_path: The snapshot file.
        report: Told about a failure.

    Returns:
        ``True`` if the cache file was updated. ``False`` if another process is
        refreshing it, or if anything failed.
    """
    lock = cache_dir / document.lock_filename
    marker = cache_dir / document.failed_filename
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if not _acquire_lock(lock):
            _logger.debug("%s refresh skipped: %s is held", document.label, lock)
            return False
        try:
            path = cache_dir / document.cache_filename
            _update_cache(document, path, now, fetch, snapshot_path)
        finally:
            with contextlib.suppress(OSError):
                lock.unlink()
    except Exception as error:  # noqa: BLE001 - a refresh never raises
        report(f"Could not refresh the {document.label}: {error!r}")
        _record_failure(marker, now)
        return False
    with contextlib.suppress(OSError):
        marker.unlink(missing_ok=True)
    return True


def _refresh_if_due[T: (Catalogue, EpochIndex, Benchmarks)](
    document: _Document[T],
    cache_dir: Path,
    *,
    now: datetime,
    fetch: Fetcher,
    snapshot_path: Path,
    report: _Report,
) -> bool:
    """Refresh one cached document unless that failed recently.

    Args:
        document: The document.
        cache_dir: The cache folder.
        now: The current time, with a time zone.
        fetch: Downloads the document.
        snapshot_path: The snapshot file.
        report: Told about a failure.

    Returns:
        Whether the cache file was updated.
    """
    if _failed_recently(cache_dir / document.failed_filename, now):
        _logger.debug(
            "%s refresh skipped: it failed less than an hour ago", document.label
        )
        return False
    return _refresh(
        document,
        cache_dir,
        now=now,
        fetch=fetch,
        snapshot_path=snapshot_path,
        report=report,
    )


def _age(
    parsed: Catalogue | EpochIndex | Benchmarks, now: datetime
) -> timedelta | None:
    """Return how old a document's data is, or ``None`` if that is unknown."""
    fetched_at = parsed.fetched_at
    if fetched_at is None or fetched_at.utcoffset() is None:
        return None
    return now - fetched_at


def _load_snapshot[T: (Catalogue, EpochIndex, Benchmarks)](
    document: _Document[T], path: Path
) -> T:
    """Load the snapshot, the layer with nothing left behind it.

    Args:
        document: The document it holds.
        path: The snapshot file.

    Returns:
        Its parsed form.

    Raises:
        ValueError: The file is missing or unusable; of the document's ``error``
            type.
    """
    try:
        parsed = _read_file(document, path)[1]
    except Exception as error:
        raise document.error(
            f"No usable cached {document.noun}, and the snapshot {path} is unusable: "
            f"{error!r}"
        ) from error
    return replace(parsed, layer="snapshot")


def _check_refresh_mode(refresh: str) -> None:
    """Raise ``ValueError`` unless ``refresh`` is ``"auto"`` or ``"never"``."""
    if refresh not in ("auto", "never"):
        raise ValueError(f"refresh must be 'auto' or 'never', not {refresh!r}")


def _load[T: (Catalogue, EpochIndex, Benchmarks)](
    document: _Document[T],
    cache_dir: Path,
    *,
    max_age: timedelta,
    refresh: str,
    now: datetime,
    fetch: Fetcher,
    snapshot_path: Path,
    report: _Report,
) -> T:
    """Load one document from the best layer available.

    Args:
        document: The document.
        cache_dir: The cache folder.
        max_age: A cache younger than this is fresh, unless it is dated more
            than ``CLOCK_SKEW_TOLERANCE`` in the future or does not suit.
        refresh: ``"auto"`` to refresh a cache that is not fresh, unless that
            failed within ``REFRESH_RETRY_AFTER``; ``"never"`` to make no
            request.
        now: The current time, with a time zone.
        fetch: Downloads the document.
        snapshot_path: The file to use when there is no usable cache, or none
            that suits.
        report: Told about each problem that the caller's user should know of.

    Returns:
        The parsed document, with ``layer`` set to ``"cache"``,
        ``"stale-cache"`` or ``"snapshot"``.

    Raises:
        ValueError: There is no usable cache and the snapshot is missing or
            unusable; of the document's ``error`` type.
    """
    path = cache_dir / document.cache_filename
    found = _read_cache(document, path, report)
    parsed = found[1] if found else None
    age = _age(parsed, now) if parsed else None
    if (
        parsed
        and age is not None
        and -CLOCK_SKEW_TOLERANCE <= age < max_age
        and document.suits(parsed)
    ):
        parsed = replace(parsed, layer="cache")
    elif refresh == "auto" and _refresh_if_due(
        document,
        cache_dir,
        now=now,
        fetch=fetch,
        snapshot_path=snapshot_path,
        report=report,
    ):
        updated = _read_cache(document, path, report)
        if updated:
            parsed = replace(updated[1], layer="cache")
    if parsed is None:
        parsed = _load_snapshot(document, snapshot_path)
    elif better := _better_snapshot(document, parsed, snapshot_path):
        parsed = replace(better[1], layer="snapshot")
    age = _age(parsed, now)
    if age is not None and age > STALE_WARNING_AGE:
        report(f"The {document.label} data is {age.days} days old")
    return parsed


def refresh_cache(
    cache_dir: Path, *, now: datetime, fetch: Fetcher = http_fetch
) -> bool:
    """Bring the cached catalogue up to date.

    A failure is recorded in the cache folder, for ``load_catalogue``.

    Args:
        cache_dir: The cache folder; created if missing.
        now: The current time, with a time zone.
        fetch: Downloads the document.

    Returns:
        ``True`` if the cache file was updated. ``False`` if another process is
        refreshing it, or if anything failed, which is logged as a warning.
    """
    return _refresh(
        _CATALOGUE,
        cache_dir,
        now=now,
        fetch=fetch,
        snapshot_path=SNAPSHOT_PATH,
        report=_logger.warning,
    )


def load_catalogue(
    cache_dir: Path,
    *,
    max_age: timedelta,
    refresh: str,
    now: datetime,
    fetch: Fetcher = http_fetch,
    snapshot_path: Path = SNAPSHOT_PATH,
) -> Catalogue:
    """Load the catalogue from the best layer available.

    Args:
        cache_dir: The cache folder.
        max_age: A cache younger than this is fresh, unless it is dated more
            than ``CLOCK_SKEW_TOLERANCE`` in the future.
        refresh: ``"auto"`` to refresh a cache that is not fresh, unless that
            failed within ``REFRESH_RETRY_AFTER``; ``"never"`` to make no
            request.
        now: The current time, with a time zone.
        fetch: Downloads the document.
        snapshot_path: The catalogue to use when there is no usable cache.

    Returns:
        The catalogue, with ``layer`` set to ``"cache"``, ``"stale-cache"`` or
        ``"snapshot"``.

    Raises:
        ValueError: ``refresh`` is neither ``"auto"`` nor ``"never"``.
        CatalogueDataError: There is no usable cache and the snapshot is
            missing or unusable.
    """
    _check_refresh_mode(refresh)
    return _load(
        _CATALOGUE,
        cache_dir,
        max_age=max_age,
        refresh=refresh,
        now=now,
        fetch=fetch,
        snapshot_path=snapshot_path,
        report=_logger.warning,
    )


def write_snapshot(
    dest: Path,
    *,
    now: datetime,
    hosts: Collection[str] = SNAPSHOT_HOSTS,
    fetch: Fetcher = http_fetch,
) -> None:
    """Download the catalogue and write a snapshot of some of its hosts.

    Args:
        dest: The file to write.
        now: Time to record as the fetch time.
        hosts: Hosts to keep. Each must have at least one row, and those in
            ``REQUIRED_HOSTS`` must be at least half complete.
        fetch: Downloads the document.

    Raises:
        OSError: The download or the write failed.
        ValueError: The download is not a usable catalogue.
    """
    result = fetch(MODELS_DEV_URL, None, FETCH_TIMEOUT_SECONDS)
    data = reduce_models_dev(
        json.loads(_checked_body(result, CatalogueDataError)),
        fetched_at=now,
        etag=result.etag,
        hosts=hosts,
    )
    validate_catalogue_file(
        data,
        required_hosts=[host for host in hosts if host in REQUIRED_HOSTS],
        present_hosts=hosts,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    _write_file(dest, data)


def _load_or_none[T: (EpochIndex, Benchmarks)](
    document: _Document[T],
    cache_dir: Path,
    *,
    max_age: timedelta,
    refresh: str,
    now: datetime,
    fetch: Fetcher,
    snapshot_path: Path,
) -> T | None:
    """Load a document that callers can do without.

    Args:
        document: The document.
        cache_dir: The cache folder.
        max_age: The age from which a cache is no longer fresh.
        refresh: ``"auto"`` or ``"never"``.
        now: The current time, with a time zone.
        fetch: Downloads the document.
        snapshot_path: The file to use when there is no usable cache.

    Returns:
        The parsed document, or ``None`` if no layer has a usable copy. One
        warning then tells everything that went wrong.
    """
    problems: list[str] = []
    try:
        parsed = _load(
            document,
            cache_dir,
            max_age=max_age,
            refresh=refresh,
            now=now,
            fetch=fetch,
            snapshot_path=snapshot_path,
            report=problems.append,
        )
    except document.error as error:
        reasons = "; ".join([*problems, str(error)])
        _logger.warning("Continuing without the %s: %s", document.label, reasons)
        return None
    for problem in problems:
        _logger.warning("%s", problem)
    return parsed


def load_scores(
    cache_dir: Path,
    *,
    max_age: timedelta,
    refresh: str,
    now: datetime,
    code_metrics: Collection[MetricId],
    fetch: Fetcher = http_fetch,
    epoch_snapshot: Path = EPOCH_SNAPSHOT_PATH,
    benchmarks_snapshot: Path = BENCHMARKS_SNAPSHOT_PATH,
) -> ScoresData:
    """Load both scores documents, each from the best layer available.

    The layers and their rules are those of ``load_catalogue``. In addition, a
    cached benchmarks file that was reduced with other metrics than
    ``code_metrics`` is never fresh, and gives way to a snapshot reduced with
    these. A download that is not fit to replace the copy in use, the snapshot
    included, counts as failed.

    Args:
        cache_dir: The cache folder.
        max_age: A cache younger than this is fresh, unless it is dated more
            than ``CLOCK_SKEW_TOLERANCE`` in the future.
        refresh: ``"auto"`` to refresh a cache that is not fresh, unless that
            failed within ``REFRESH_RETRY_AFTER``; ``"never"`` to make no
            request.
        now: The current time, with a time zone.
        code_metrics: The metrics that the scoring rule reads.
        fetch: Downloads the documents.
        epoch_snapshot: The index to use when there is no usable cache.
        benchmarks_snapshot: The benchmarks to use when there is no usable
            cache reduced with ``code_metrics``.

    Returns:
        The scores. A document with no usable copy in any layer is ``None``,
        which is logged as one warning.

    Raises:
        ValueError: ``refresh`` is neither ``"auto"`` nor ``"never"``.
    """
    _check_refresh_mode(refresh)
    return ScoresData(
        epoch=_load_or_none(
            _EPOCH_INDEX,
            cache_dir,
            max_age=max_age,
            refresh=refresh,
            now=now,
            fetch=fetch,
            snapshot_path=epoch_snapshot,
        ),
        benchmarks=_load_or_none(
            _benchmarks_document(code_metrics),
            cache_dir,
            max_age=max_age,
            refresh=refresh,
            now=now,
            fetch=fetch,
            snapshot_path=benchmarks_snapshot,
        ),
    )


def refresh_scores(
    cache_dir: Path,
    *,
    now: datetime,
    code_metrics: Collection[MetricId],
    fetch: Fetcher = http_fetch,
    epoch_snapshot: Path = EPOCH_SNAPSHOT_PATH,
    benchmarks_snapshot: Path = BENCHMARKS_SNAPSHOT_PATH,
) -> dict[str, bool]:
    """Bring both cached scores documents up to date, each on its own.

    A failure is recorded in the cache folder, for ``load_scores``.

    Args:
        cache_dir: The cache folder; created if missing.
        now: The current time, with a time zone.
        code_metrics: The metrics that the scoring rule reads.
        fetch: Downloads the documents.
        epoch_snapshot: The index in use when there is no usable cache.
        benchmarks_snapshot: The benchmarks in use when there is no usable
            cache reduced with ``code_metrics``.

    Returns:
        Whether each cache file was updated, under ``"Epoch index"`` and
        ``"benchmarks"``. ``False`` if another process is refreshing it, if the
        download is not fit to replace the copy in use, or if anything failed;
        the last two are logged as a warning.
    """
    documents: tuple[tuple[_Document[Any], Path], ...] = (
        (_EPOCH_INDEX, epoch_snapshot),
        (_benchmarks_document(code_metrics), benchmarks_snapshot),
    )
    return {
        document.label: _refresh(
            document,
            cache_dir,
            now=now,
            fetch=fetch,
            snapshot_path=snapshot_path,
            report=_logger.warning,
        )
        for document, snapshot_path in documents
    }


def write_scores_snapshots(
    dest_dir: Path,
    *,
    now: datetime,
    code_metrics: Collection[MetricId],
    fetch: Fetcher = http_fetch,
) -> None:
    """Download both scores documents and write a snapshot of each.

    Nothing is written unless both downloads are usable.

    Args:
        dest_dir: The folder to write to; created if missing.
        now: Time to record as the fetch time.
        code_metrics: The metrics that the scoring rule reads.
        fetch: Downloads the documents.

    Raises:
        OSError: A download or a write failed.
        ScoresDataError: A download is not usable.
    """
    snapshots: dict[str, dict[str, Any]] = {}
    for document, filename in (
        (_EPOCH_INDEX, EPOCH_SNAPSHOT_PATH.name),
        (_benchmarks_document(code_metrics), BENCHMARKS_SNAPSHOT_PATH.name),
    ):
        result = fetch(document.url, None, FETCH_TIMEOUT_SECONDS)
        body = _checked_body(result, document.error)
        data = document.reduce(body, now, result.etag)
        document.validate(data, None, False)
        snapshots[filename] = data
    dest_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in snapshots.items():
        _write_file(dest_dir / filename, data)
