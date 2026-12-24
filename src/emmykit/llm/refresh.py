"""Loading the catalogue from its cache layers, and refreshing them.

Three layers are tried in this order: a fresh copy in the cache folder, the last
good copy there, and a snapshot bundled in the package. A refresh never raises
into a caller: whatever goes wrong, the last good copy is left as it was.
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

MODELS_DEV_URL: Final = "https://models.dev/api.json"
CACHE_FILENAME: Final = "catalogue.json"
LOCK_FILENAME: Final = "catalogue.lock"
FAILED_FILENAME: Final = "catalogue.failed"
REFRESH_RETRY_AFTER: Final = timedelta(hours=1)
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


def default_cache_dir() -> Path:
    """Find the folder that holds the cached catalogue.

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


def _read_file(path: Path) -> tuple[dict[str, Any], Catalogue]:
    """Read, validate and parse a catalogue file.

    Args:
        path: The file.

    Returns:
        The decoded file and the catalogue in it.

    Raises:
        Exception: Whatever makes the file unreadable or unfit for use.
    """
    data = json.loads(path.read_bytes())
    validate_catalogue_file(data)
    return data, parse_catalogue_file(data, layer="stale-cache")


def _read_cache(path: Path, level: int) -> tuple[dict[str, Any], Catalogue] | None:
    """Read the cache file if it is there and usable.

    Args:
        path: The cache file.
        level: Logging level for reporting a file that cannot be used.

    Returns:
        The decoded file and its catalogue, or ``None``.
    """
    try:
        return _read_file(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except Exception as error:  # noqa: BLE001 - any failure means unusable
        _logger.log(level, "Ignoring unusable LLM catalogue %s: %r", path, error)
        return None


def _decode_download(result: FetchResult) -> Any:
    """Decode the document in a successful response.

    Args:
        result: The response.

    Returns:
        The decoded JSON.

    Raises:
        CatalogueDataError: The status is not 200 or there is no content.
        ValueError: The content is not JSON.
    """
    if result.status != 200 or result.body is None:
        size = len(result.body or b"")
        raise CatalogueDataError(
            f"Unusable download: status {result.status}, {size} bytes"
        )
    return json.loads(result.body)


def _write_file(path: Path, data: dict[str, Any]) -> None:
    """Replace a catalogue file atomically.

    Args:
        path: The file to replace; its folder must exist.
        data: The new content.
    """
    payload = (json.dumps(data, indent=1) + "\n").encode()
    _replace_atomically(path, payload, append=False)


def _update_cache(path: Path, now: datetime, fetch: Fetcher) -> None:
    """Fetch the catalogue and replace the cache file if the result is good.

    Args:
        path: The cache file.
        now: Time to record as the fetch time.
        fetch: Downloads the document.

    Raises:
        Exception: The download, its content or the write failed; the cache
            file is then unchanged.
    """
    # An unusable file is reported by whoever loads it, so only note it here.
    found = _read_cache(path, logging.DEBUG)
    previous = found[0] if found else None
    etag = previous.get("etag") if previous else None
    result = fetch(MODELS_DEV_URL, etag, FETCH_TIMEOUT_SECONDS)
    if result.status == 304 and previous is not None:
        data = {**previous, "fetched_at": now.isoformat()}
    else:
        data = reduce_models_dev(
            _decode_download(result), fetched_at=now, etag=result.etag
        )
        # The size rule guards against one bad download. It must not keep an old
        # cache for good if the source really has become much smaller.
        age = _age(found[1], now) if found else None
        outdated = age is not None and age > STALE_WARNING_AGE
        validate_catalogue_file(data, previous=None if outdated else previous)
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
    lock = cache_dir / LOCK_FILENAME
    marker = cache_dir / FAILED_FILENAME
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if not _acquire_lock(lock):
            _logger.debug("LLM catalogue refresh skipped: %s is held", lock)
            return False
        try:
            _update_cache(cache_dir / CACHE_FILENAME, now, fetch)
        finally:
            with contextlib.suppress(OSError):
                lock.unlink()
    except Exception as error:  # noqa: BLE001 - a refresh never raises
        _logger.warning("Could not refresh the LLM catalogue: %r", error)
        _record_failure(marker, now)
        return False
    with contextlib.suppress(OSError):
        marker.unlink(missing_ok=True)
    return True


def _refresh_if_due(cache_dir: Path, *, now: datetime, fetch: Fetcher) -> bool:
    """Refresh the cache unless that failed recently.

    Args:
        cache_dir: The cache folder.
        now: The current time, with a time zone.
        fetch: Downloads the document.

    Returns:
        Whether the cache file was updated.
    """
    if _failed_recently(cache_dir / FAILED_FILENAME, now):
        _logger.debug("LLM catalogue refresh skipped: it failed less than an hour ago")
        return False
    return refresh_cache(cache_dir, now=now, fetch=fetch)


def _age(catalogue: Catalogue, now: datetime) -> timedelta | None:
    """Return how old a catalogue's data is, or ``None`` if that is unknown."""
    fetched_at = catalogue.fetched_at
    if fetched_at is None or fetched_at.utcoffset() is None:
        return None
    return now - fetched_at


def _load_snapshot(path: Path) -> Catalogue:
    """Load the snapshot, the layer with nothing left behind it.

    Args:
        path: The snapshot file.

    Returns:
        Its catalogue.

    Raises:
        CatalogueDataError: The file is missing or unusable.
    """
    try:
        catalogue = _read_file(path)[1]
    except Exception as error:
        raise CatalogueDataError(
            f"No usable cached catalogue, and the snapshot {path} is unusable: "
            f"{error!r}"
        ) from error
    return replace(catalogue, layer="snapshot")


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
    if refresh not in ("auto", "never"):
        raise ValueError(f"refresh must be 'auto' or 'never', not {refresh!r}")
    path = cache_dir / CACHE_FILENAME
    found = _read_cache(path, logging.WARNING)
    catalogue = found[1] if found else None
    age = _age(catalogue, now) if catalogue else None
    if catalogue and age is not None and -CLOCK_SKEW_TOLERANCE <= age < max_age:
        catalogue = replace(catalogue, layer="cache")
    elif refresh == "auto" and _refresh_if_due(cache_dir, now=now, fetch=fetch):
        updated = _read_cache(path, logging.WARNING)
        if updated:
            catalogue = replace(updated[1], layer="cache")
    if catalogue is None:
        catalogue = _load_snapshot(snapshot_path)
    age = _age(catalogue, now)
    if age is not None and age > STALE_WARNING_AGE:
        _logger.warning("The LLM catalogue data is %d days old", age.days)
    return catalogue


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
        _decode_download(result), fetched_at=now, etag=result.etag, hosts=hosts
    )
    validate_catalogue_file(
        data,
        required_hosts=[host for host in hosts if host in REQUIRED_HOSTS],
        present_hosts=hosts,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    _write_file(dest, data)
