"""Tests for the cache layers and refresh of the two scores documents."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Collection, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from emmykit.llm.refresh import (
    BENCHMARKS_CACHE_FILENAME,
    BENCHMARKS_SNAPSHOT_PATH,
    EPOCH_CACHE_FILENAME,
    EPOCH_SNAPSHOT_PATH,
    FETCH_TIMEOUT_SECONDS,
    REFRESH_RETRY_AFTER,
    FetchResult,
    load_scores,
    refresh_scores,
    write_scores_snapshots,
)
from emmykit.llm.scores_data import (
    BENCHMARKS_URL,
    EPOCH_URL,
    Benchmarks,
    EpochIndex,
    MetricId,
    ScoresData,
    ScoresDataError,
    reduce_benchmarks,
    reduce_epoch_index,
    validate_benchmarks_file,
    validate_epoch_index_file,
)
from tests._llm_samples import (
    EPOCH_SAMPLE,
    epoch_zip_sample,
    full_models_json_sample,
    models_json_sample,
)

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)
YOUNG = NOW - timedelta(hours=1)
OLD = NOW - timedelta(days=2)
LOGGER = "emmykit.llm.refresh"
TB_MAX = MetricId("Terminal-Bench", "4.1", "max effort")
DEEP_SWE = MetricId("DeepSWE", "1.1")
METRICS = (TB_MAX, DEEP_SWE)

EPOCH = "Epoch index"
BENCHMARKS = "benchmarks"
URLS = {EPOCH: EPOCH_URL, BENCHMARKS: BENCHMARKS_URL}
FILES = {EPOCH: "epoch_index.json", BENCHMARKS: "benchmarks.json"}
LOCKS = {EPOCH: "epoch_index.lock", BENCHMARKS: "benchmarks.lock"}
MARKERS = {EPOCH: "epoch_index.failed", BENCHMARKS: "benchmarks.failed"}
SNAPSHOTS = {
    EPOCH: "epoch_index_snapshot.json",
    BENCHMARKS: "benchmarks_snapshot.json",
}
OLD_TAGS = {EPOCH: '"e1"', BENCHMARKS: '"b1"'}
OTHER = {EPOCH: BENCHMARKS, BENCHMARKS: EPOCH}

each_document = pytest.mark.parametrize("label", [EPOCH, BENCHMARKS])


def _models_json() -> bytes:
    """The sample ``models.json`` with one more entry than the seeded caches."""
    sample = models_json_sample()
    sample["newlab/new-1"] = {"name": "New 1"}
    return json.dumps(sample).encode()


def _downloads() -> dict[str, FetchResult | BaseException]:
    """Good answers by label, each with a model that the seeded caches lack."""
    return {
        EPOCH: FetchResult(
            200, epoch_zip_sample({**EPOCH_SAMPLE, "New 1": 170.0}), '"e2"'
        ),
        BENCHMARKS: FetchResult(200, _models_json(), '"b2"'),
    }


class _Fetch:
    """A fetcher that answers by document and records its calls."""

    def __init__(
        self, answers: Mapping[str, FetchResult | BaseException] | None = None
    ) -> None:
        """Serve good downloads, except where ``answers`` says otherwise."""
        by_label = {**_downloads(), **(answers or {})}
        self.answers = {URLS[label]: answer for label, answer in by_label.items()}
        self.calls: list[tuple[str, str | None, float]] = []

    def __call__(self, url: str, etag: str | None, timeout: float) -> FetchResult:
        """Record the call, then answer it."""
        self.calls.append((url, etag, timeout))
        answer = self.answers[url]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    @property
    def tags(self) -> dict[str, str | None]:
        """The entity tag sent for each requested URL; no URL may repeat."""
        assert len({url for url, _, _ in self.calls}) == len(self.calls)
        return {url: etag for url, etag, _ in self.calls}


def _file(
    label: str, *, fetched_at: datetime, metrics: Collection[MetricId] = METRICS
) -> dict[str, Any]:
    """A valid file of one document, made from the sample data."""
    if label == EPOCH:
        return reduce_epoch_index(
            epoch_zip_sample(), fetched_at=fetched_at, etag=OLD_TAGS[EPOCH]
        )
    return reduce_benchmarks(
        json.dumps(models_json_sample()).encode(),
        code_metrics=metrics,
        fetched_at=fetched_at,
        etag=OLD_TAGS[BENCHMARKS],
    )


def _seed(
    cache_dir: Path, *, fetched_at: datetime, metrics: Collection[MetricId] = METRICS
) -> dict[str, bytes]:
    """Write both cache files and return their bytes by label."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for label, filename in FILES.items():
        data = _file(label, fetched_at=fetched_at, metrics=metrics)
        (cache_dir / filename).write_text(json.dumps(data))
    return {label: _bytes(cache_dir, label) for label in FILES}


def _bytes(cache_dir: Path, label: str) -> bytes:
    """The content of one cache file."""
    return (cache_dir / FILES[label]).read_bytes()


def _load(
    cache_dir: Path,
    fetch: _Fetch,
    *,
    refresh: str = "auto",
    metrics: Collection[MetricId] = METRICS,
    snapshots: Path | None = None,
) -> ScoresData:
    """Call ``load_scores``; without ``snapshots`` there is no snapshot file."""
    folder = snapshots or cache_dir / "no-snapshots"
    return load_scores(
        cache_dir,
        max_age=timedelta(hours=24),
        refresh=refresh,
        now=NOW,
        code_metrics=metrics,
        fetch=fetch,
        epoch_snapshot=folder / SNAPSHOTS[EPOCH],
        benchmarks_snapshot=folder / SNAPSHOTS[BENCHMARKS],
    )


def _refresh(
    cache_dir: Path, fetch: _Fetch, *, snapshots: Path | None = None
) -> dict[str, bool]:
    """Call ``refresh_scores``; without ``snapshots`` there is no snapshot file."""
    folder = snapshots or cache_dir / "no-snapshots"
    return refresh_scores(
        cache_dir,
        now=NOW,
        code_metrics=METRICS,
        fetch=fetch,
        epoch_snapshot=folder / SNAPSHOTS[EPOCH],
        benchmarks_snapshot=folder / SNAPSHOTS[BENCHMARKS],
    )


def _part(scores: ScoresData, label: str) -> EpochIndex | Benchmarks:
    """One document of the scores, which must be there."""
    part = scores.epoch if label == EPOCH else scores.benchmarks
    assert part is not None
    return part


def _is_new(scores: ScoresData, label: str) -> bool:
    """Whether a document holds the model that only the downloads have."""
    part = _part(scores, label)
    if isinstance(part, EpochIndex):
        return "New 1" in part.scores
    return "newlab/new-1" in part.entries


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The messages of the warnings the module logged."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == LOGGER and record.levelno == logging.WARNING
    ]


def test_the_file_names_and_snapshot_paths() -> None:
    """Fails if a file is renamed or a snapshot is outside the shipped folder."""
    assert EPOCH_CACHE_FILENAME == "epoch_index.json"
    assert BENCHMARKS_CACHE_FILENAME == "benchmarks.json"
    folder = ("emmykit", "llm", "data")
    assert EPOCH_SNAPSHOT_PATH.parts[-4:] == (*folder, SNAPSHOTS[EPOCH])
    assert BENCHMARKS_SNAPSHOT_PATH.parts[-4:] == (*folder, SNAPSHOTS[BENCHMARKS])


def test_fresh_caches_are_used_without_a_request(tmp_path: Path) -> None:
    """Fails if a young cache is downloaded again or not marked as fresh."""
    _seed(tmp_path, fetched_at=YOUNG)
    fetch = _Fetch()
    scores = _load(tmp_path, fetch)
    assert fetch.calls == []
    assert scores.epoch == EpochIndex(EPOCH_SAMPLE, YOUNG, "cache")
    assert scores.benchmarks is not None
    assert scores.benchmarks.layer == "cache"
    assert set(scores.benchmarks.metrics) == set(METRICS)
    assert set(scores.benchmarks.entries) == set(models_json_sample())


def test_old_caches_are_refreshed_with_their_etags(tmp_path: Path) -> None:
    """Fails if a tag is dropped or swapped, or the new data is not used or kept."""
    _seed(tmp_path, fetched_at=OLD)
    fetch = _Fetch()
    scores = _load(tmp_path, fetch)
    assert sorted(fetch.calls) == sorted(
        (URLS[label], OLD_TAGS[label], FETCH_TIMEOUT_SECONDS) for label in FILES
    )
    for label, tag in {EPOCH: '"e2"', BENCHMARKS: '"b2"'}.items():
        assert _part(scores, label).layer == "cache"
        assert _part(scores, label).fetched_at == NOW
        assert _is_new(scores, label)
        assert json.loads(_bytes(tmp_path, label))["etag"] == tag
    assert {path.name for path in tmp_path.iterdir()} == set(FILES.values())


def test_not_modified_keeps_the_data_and_renews_the_date(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a 304 counts as a failure, loses data or leaves the old date."""
    before = _seed(tmp_path, fetched_at=OLD)
    fetch = _Fetch({EPOCH: FetchResult(304), BENCHMARKS: FetchResult(304)})
    scores = _load(tmp_path, fetch)
    for label in FILES:
        assert _part(scores, label).layer == "cache"
        assert json.loads(_bytes(tmp_path, label)) == {
            **json.loads(before[label]),
            "fetched_at": NOW.isoformat(),
        }
    assert _warnings(caplog) == []


@each_document
def test_a_failed_download_keeps_the_last_good_copy(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, label: str
) -> None:
    """Fails if a failure raises, changes the file, or is logged without a name."""
    before = _seed(tmp_path, fetched_at=OLD)
    scores = _load(tmp_path, _Fetch({label: FetchResult(500)}))
    assert _part(scores, label).layer == "stale-cache"
    assert _part(scores, label).fetched_at == OLD
    assert _bytes(tmp_path, label) == before[label]
    [warning] = _warnings(caplog)
    assert warning == (
        f"Could not refresh the {label}: "
        "ScoresDataError('Unusable download: status 500, 0 bytes')"
    )


@each_document
def test_one_document_failing_does_not_touch_the_other(
    tmp_path: Path, label: str
) -> None:
    """Fails if the first failure ends the refresh, or files are shared."""
    before = _seed(tmp_path, fetched_at=OLD)
    fetch = _Fetch({label: OSError("down")})
    updated = _refresh(tmp_path, fetch)
    assert updated == {label: False, OTHER[label]: True}
    assert _bytes(tmp_path, label) == before[label]
    assert _bytes(tmp_path, OTHER[label]) != before[OTHER[label]]
    assert (tmp_path / MARKERS[label]).exists()
    assert not (tmp_path / MARKERS[OTHER[label]]).exists()


@pytest.mark.parametrize(
    ("label", "body"),
    [(EPOCH, b"not a zip"), (BENCHMARKS, b"[1, 2]"), (BENCHMARKS, b"{}")],
    ids=["not-a-zip", "json-list", "no-entries"],
)
def test_a_malformed_download_is_not_written(
    tmp_path: Path, label: str, body: bytes
) -> None:
    """Fails if a download is stored without being reduced and validated."""
    fetch = _Fetch({label: FetchResult(200, body)})
    updated = _refresh(tmp_path, fetch)
    assert updated == {label: False, OTHER[label]: True}
    assert not (tmp_path / FILES[label]).exists()


def test_an_archive_without_the_member_is_not_written(tmp_path: Path) -> None:
    """Fails if a readable zip that lacks the index table is accepted."""
    body = epoch_zip_sample().replace(b"eci_scores.csv", b"eci_absent.csv")
    fetch = _Fetch({EPOCH: FetchResult(200, body)})
    updated = _refresh(tmp_path, fetch)
    assert updated == {EPOCH: False, BENCHMARKS: True}
    assert not (tmp_path / FILES[EPOCH]).exists()


def _write_snapshots(folder: Path) -> None:
    """Write both snapshot files, from the sample data."""
    folder.mkdir()
    for label, filename in SNAPSHOTS.items():
        (folder / filename).write_text(json.dumps(_file(label, fetched_at=OLD)))


def test_without_a_cache_the_snapshot_is_used(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if the last layer is skipped, mislabelled, or hides the failure."""
    _write_snapshots(tmp_path / "s")
    fetch = _Fetch({EPOCH: OSError("down"), BENCHMARKS: OSError("down")})
    scores = _load(tmp_path / "c", fetch, snapshots=tmp_path / "s")
    for label, filename in FILES.items():
        assert _part(scores, label).layer == "snapshot"
        assert _part(scores, label).fetched_at == OLD
        assert not (tmp_path / "c" / filename).exists()
    assert _warnings(caplog) == [
        "Could not refresh the Epoch index: OSError('down')",
        "Could not refresh the benchmarks: OSError('down')",
    ]


def test_with_nothing_usable_the_part_is_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if missing scores raise, or one document causes several warnings."""
    fetch = _Fetch({EPOCH: OSError("down"), BENCHMARKS: OSError("down")})
    assert _load(tmp_path, fetch) == ScoresData(None, None)
    warnings = _warnings(caplog)
    assert len(warnings) == 2
    for label, warning in zip((EPOCH, BENCHMARKS), warnings, strict=True):
        assert f"without the {label}" in warning
        assert "OSError('down')" in warning
        assert SNAPSHOTS[label] in warning


@each_document
def test_a_damaged_cache_with_nothing_behind_it_gives_one_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, label: str
) -> None:
    """Fails if a damaged file raises, hides the other one, or warns twice."""
    _seed(tmp_path, fetched_at=YOUNG)
    (tmp_path / FILES[label]).write_text('{"format": 1, "sco')
    scores = _load(tmp_path, _Fetch(), refresh="never")
    assert (scores.epoch is None) is (label == EPOCH)
    assert (scores.benchmarks is None) is (label == BENCHMARKS)
    [warning] = _warnings(caplog)
    assert str(tmp_path / FILES[label]) in warning


def test_refresh_never_makes_no_request(tmp_path: Path) -> None:
    """Fails if ``"never"`` downloads for a missing or an old cache."""
    fetch = _Fetch()
    assert _load(tmp_path, fetch, refresh="never") == ScoresData(None, None)
    _seed(tmp_path, fetched_at=OLD)
    scores = _load(tmp_path, fetch, refresh="never")
    assert [_part(scores, label).layer for label in FILES] == ["stale-cache"] * 2
    assert fetch.calls == []


def test_an_unknown_refresh_mode_is_a_value_error(tmp_path: Path) -> None:
    """Fails if a misspelt mode is swallowed as if the data were missing."""
    _seed(tmp_path, fetched_at=YOUNG)
    with pytest.raises(ValueError, match="'sometimes'"):
        _load(tmp_path, _Fetch(), refresh="sometimes")


def test_other_rule_metrics_force_a_full_download(tmp_path: Path) -> None:
    """Fails if a young file lacking a metric is used, or could earn a 304."""
    _seed(tmp_path, fetched_at=YOUNG, metrics=[TB_MAX])
    fetch = _Fetch()

    kept = _load(tmp_path, fetch, refresh="never").benchmarks
    assert kept is not None
    assert set(kept.metrics) == {TB_MAX}
    assert kept.layer == "stale-cache"
    assert fetch.calls == []

    renewed = _load(tmp_path, fetch).benchmarks
    assert renewed is not None
    assert set(renewed.metrics) == set(METRICS)
    assert renewed.layer == "cache"
    assert fetch.tags == {BENCHMARKS_URL: None}


def test_the_same_metrics_in_another_form_are_fresh(tmp_path: Path) -> None:
    """Fails if order, repeats or the collection's type force a download."""
    _seed(tmp_path, fetched_at=YOUNG)
    fetch = _Fetch()
    metrics = [DEEP_SWE, TB_MAX, DEEP_SWE]
    assert _part(_load(tmp_path, fetch, metrics=metrics), BENCHMARKS).layer == "cache"
    assert fetch.calls == []


def test_not_modified_never_renews_a_file_with_other_metrics(
    tmp_path: Path,
) -> None:
    """Fails if an unasked-for 304 marks a file without the metric as current."""
    before = _seed(tmp_path, fetched_at=YOUNG, metrics=[TB_MAX])
    scores = _load(tmp_path, _Fetch({BENCHMARKS: FetchResult(304)}))
    assert _part(scores, BENCHMARKS).layer == "stale-cache"
    assert _bytes(tmp_path, BENCHMARKS) == before[BENCHMARKS]


def test_other_metrics_do_not_override_the_failure_marker(
    tmp_path: Path,
) -> None:
    """Fails if a rule change makes every process wait for a server that is down."""
    _seed(tmp_path, fetched_at=YOUNG, metrics=[TB_MAX])
    (tmp_path / MARKERS[BENCHMARKS]).write_text(NOW.isoformat())
    fetch = _Fetch()
    assert _part(_load(tmp_path, fetch), BENCHMARKS).layer == "stale-cache"
    assert fetch.calls == []


@each_document
def test_a_held_lock_skips_one_document_only(tmp_path: Path, label: str) -> None:
    """Fails if the documents share a lock, or a lock is ignored or removed."""
    before = _seed(tmp_path, fetched_at=OLD)
    (tmp_path / LOCKS[label]).touch()
    fetch = _Fetch()
    updated = _refresh(tmp_path, fetch)
    assert updated == {label: False, OTHER[label]: True}
    assert set(fetch.tags) == {URLS[OTHER[label]]}
    assert _bytes(tmp_path, label) == before[label]
    assert (tmp_path / LOCKS[label]).exists()
    assert not (tmp_path / MARKERS[label]).exists()


@each_document
def test_a_failed_refresh_is_not_retried_within_the_hour(
    tmp_path: Path, label: str
) -> None:
    """Fails if a failure is forgotten, never expires, or holds back the other."""
    _seed(tmp_path, fetched_at=OLD)
    _load(tmp_path, _Fetch({label: OSError("down")}))
    marker = tmp_path / MARKERS[label]
    assert datetime.fromisoformat(marker.read_text()) == NOW

    _seed(tmp_path, fetched_at=OLD)
    held = _Fetch()
    scores = _load(tmp_path, held)
    assert set(held.tags) == {URLS[OTHER[label]]}
    assert _part(scores, label).layer == "stale-cache"
    assert _part(scores, OTHER[label]).layer == "cache"

    marker.write_text((NOW - REFRESH_RETRY_AFTER - timedelta(seconds=1)).isoformat())
    later = _Fetch()
    assert _part(_load(tmp_path, later), label).layer == "cache"
    assert set(later.tags) == {URLS[label]}


@each_document
def test_an_explicit_refresh_ignores_and_removes_the_marker(
    tmp_path: Path, label: str
) -> None:
    """Fails if ``refresh_scores`` is held back, or an old failure outlives it."""
    (tmp_path / MARKERS[label]).write_text(NOW.isoformat())
    updated = _refresh(tmp_path, _Fetch())
    assert updated == {EPOCH: True, BENCHMARKS: True}
    assert not (tmp_path / MARKERS[label]).exists()


@each_document
@pytest.mark.parametrize(
    ("age", "accepted"),
    [(timedelta(days=30), False), (timedelta(days=30, seconds=1), True)],
    ids=["thirty-days", "older"],
)
def test_a_half_size_download_is_accepted_once_the_copy_is_stale(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    label: str,
    age: timedelta,
    accepted: bool,
) -> None:
    """Fails if a collapse is taken at once, or freezes the cache for good."""
    data = _file(label, fetched_at=NOW - age)
    if label == EPOCH:
        data["scores"].update({f"Bulk {i}": 1.0 for i in range(100)})
    else:
        data["entries"].update({f"bulk/{i}": {"name": f"B{i}"} for i in range(100)})
    (tmp_path / FILES[label]).write_text(json.dumps(data))
    before = _bytes(tmp_path, label)
    updated = _refresh(tmp_path, _Fetch())
    assert updated == {label: accepted, OTHER[label]: True}
    assert (_bytes(tmp_path, label) != before) is accepted
    assert ["under half" in text for text in _warnings(caplog)] == [True] * (
        not accepted
    )


@each_document
def test_data_older_than_thirty_days_is_warned_about(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, label: str
) -> None:
    """Fails if old scores go unmentioned or the message names no document."""
    _seed(tmp_path, fetched_at=YOUNG)
    data = _file(label, fetched_at=NOW - timedelta(days=31))
    (tmp_path / FILES[label]).write_text(json.dumps(data))
    _load(tmp_path, _Fetch(), refresh="never")
    assert _warnings(caplog) == [f"The {label} data is 31 days old"]


def test_the_order_of_the_scores_does_not_reach_the_files(tmp_path: Path) -> None:
    """Fails if models that only moved at the source show up as changes."""
    models = models_json_sample()
    assert len(models) > 1
    for folder, entries, index in (
        ("a", models, EPOCH_SAMPLE),
        ("b", dict(reversed(models.items())), dict(reversed(EPOCH_SAMPLE.items()))),
    ):
        answers = {
            EPOCH_URL: FetchResult(200, epoch_zip_sample(index)),
            BENCHMARKS_URL: FetchResult(200, json.dumps(entries).encode()),
        }
        write_scores_snapshots(
            tmp_path / folder,
            now=NOW,
            code_metrics=METRICS,
            fetch=lambda url, etag, timeout, answers=answers: answers[url],  # type: ignore[misc]
        )
    for name in SNAPSHOTS.values():
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes()


def test_write_scores_snapshots_writes_two_valid_files(tmp_path: Path) -> None:
    """Fails if a file is missing, misnamed, unfit for use or lacks a benchmark."""
    dest = tmp_path / "a" / "data"
    fetch = _Fetch()
    write_scores_snapshots(dest, now=NOW, code_metrics=METRICS, fetch=fetch)
    assert fetch.tags == {EPOCH_URL: None, BENCHMARKS_URL: None}
    assert {path.name for path in dest.iterdir()} == set(SNAPSHOTS.values())
    epoch, benchmarks = (
        json.loads((dest / SNAPSHOTS[label]).read_text()) for label in FILES
    )
    validate_epoch_index_file(epoch)
    validate_benchmarks_file(benchmarks)
    assert epoch["scores"] == {**EPOCH_SAMPLE, "New 1": 170.0}
    assert [m["name"] for m in benchmarks["metrics"]] == ["DeepSWE", "Terminal-Bench"]
    assert epoch["fetched_at"] == benchmarks["fetched_at"] == NOW.isoformat()


@each_document
@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (OSError("down"), OSError),
        (FetchResult(500), ScoresDataError),
        (FetchResult(200, b"{}"), ScoresDataError),
    ],
    ids=["network", "status", "invalid"],
)
def test_a_failed_snapshot_download_writes_neither_file(
    tmp_path: Path,
    label: str,
    answer: FetchResult | BaseException,
    error: type[Exception],
) -> None:
    """Fails if a release step hides a failure or leaves one new file behind."""
    for filename in SNAPSHOTS.values():
        (tmp_path / filename).write_text("previous")
    with pytest.raises(error):
        write_scores_snapshots(
            tmp_path, now=NOW, code_metrics=METRICS, fetch=_Fetch({label: answer})
        )
    for filename in SNAPSHOTS.values():
        assert (tmp_path / filename).read_text() == "previous"


# --- downloads that the rule cannot read ---------------------------------------


def _full_file(
    age: timedelta, *, metrics: Collection[MetricId] = METRICS
) -> dict[str, Any]:
    """A benchmarks file whose rule metrics have enough scores."""
    return reduce_benchmarks(
        json.dumps(full_models_json_sample()).encode(),
        code_metrics=metrics,
        fetched_at=NOW - age,
        etag=OLD_TAGS[BENCHMARKS],
    )


def _relabelled() -> bytes:
    """The full document after "max effort" was renamed to "max"."""
    text = json.dumps(full_models_json_sample())
    assert '"max effort"' in text
    return text.replace('"max effort"', '"max"').encode()


def _moved() -> bytes:
    """The full document after its ``benchmarks`` field was moved."""
    text = json.dumps(full_models_json_sample())
    return text.replace('"benchmarks"', '"results"').encode()


def _full_snapshots(folder: Path, age: timedelta = timedelta(days=2)) -> Path:
    """Write both snapshots, the benchmarks one with enough scores."""
    _write_snapshots(folder)
    (folder / SNAPSHOTS[BENCHMARKS]).write_text(json.dumps(_full_file(age)))
    return folder


@pytest.mark.parametrize("days", [1, 40])
@pytest.mark.parametrize("body", [_relabelled, _moved])
def test_a_download_without_the_rules_scores_does_not_replace_the_cache(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    body: Callable[[], bytes],
    days: int,
) -> None:
    """Fails if a relabelled variant or a moved field costs the good scores."""
    path = tmp_path / FILES[BENCHMARKS]
    path.write_text(json.dumps(_full_file(timedelta(days=days))))
    before = path.read_bytes()

    scores = _load(tmp_path, _Fetch({BENCHMARKS: FetchResult(200, body())}))

    assert path.read_bytes() == before
    part = _part(scores, BENCHMARKS)
    assert isinstance(part, Benchmarks)
    assert part.layer == "stale-cache"
    assert len(part.metrics[TB_MAX]) == 13
    assert (tmp_path / MARKERS[BENCHMARKS]).exists()
    assert "Could not refresh the benchmarks" in _warnings(caplog)[0]


@pytest.mark.parametrize("days", [2, 40])
@pytest.mark.parametrize("body", [_relabelled, _moved])
def test_a_first_download_without_the_rules_scores_yields_to_the_snapshot(
    tmp_path: Path, body: Callable[[], bytes], days: int
) -> None:
    """Fails if a first run stores a file that hides the snapshot's scores."""
    snapshots = _full_snapshots(tmp_path / "s", timedelta(days=days))
    fetch = _Fetch({BENCHMARKS: FetchResult(200, body())})

    scores = _load(tmp_path / "c", fetch, snapshots=snapshots)

    part = _part(scores, BENCHMARKS)
    assert isinstance(part, Benchmarks)
    assert part.layer == "snapshot"
    assert len(part.metrics[TB_MAX]) == 13
    assert not (tmp_path / "c" / FILES[BENCHMARKS]).exists()


def test_an_explicit_refresh_refuses_a_file_worse_than_the_snapshot(
    tmp_path: Path,
) -> None:
    """Fails if only ``load_scores`` looks at the snapshot."""
    snapshots = _full_snapshots(tmp_path / "s")
    fetch = _Fetch({BENCHMARKS: FetchResult(200, _moved())})
    updated = _refresh(tmp_path / "c", fetch, snapshots=snapshots)
    assert updated == {EPOCH: True, BENCHMARKS: False}


@pytest.mark.parametrize("cached", [False, True], ids=["no-cache", "damaged-cache"])
def test_a_collapsed_first_epoch_download_yields_to_the_snapshot(
    tmp_path: Path, cached: bool
) -> None:
    """Fails if, with no usable cache, a truncated table is accepted."""
    _write_snapshots(tmp_path / "s")
    data = _file(EPOCH, fetched_at=OLD)
    data["scores"].update({f"Bulk {i}": 1.0 for i in range(100)})
    (tmp_path / "s" / SNAPSHOTS[EPOCH]).write_text(json.dumps(data))
    if cached:
        (tmp_path / FILES[EPOCH]).write_text("{")

    scores = _load(tmp_path, _Fetch(), snapshots=tmp_path / "s")

    assert _part(scores, EPOCH).layer == "snapshot"
    assert _part(scores, BENCHMARKS).layer == "cache"


@pytest.mark.parametrize("refresh", ["never", "auto"])
def test_a_snapshot_for_the_rule_wins_over_a_cache_for_another(
    tmp_path: Path, refresh: str
) -> None:
    """Fails if a machine that cannot refresh loses the scores the wheel has."""
    snapshots = _full_snapshots(tmp_path / "s")
    _seed(tmp_path, fetched_at=YOUNG, metrics=[TB_MAX])
    fetch = _Fetch({BENCHMARKS: OSError("down")})

    scores = _load(tmp_path, fetch, refresh=refresh, snapshots=snapshots)

    part = _part(scores, BENCHMARKS)
    assert isinstance(part, Benchmarks)
    assert part.layer == "snapshot"
    assert set(part.metrics) == set(METRICS)
    assert _part(scores, EPOCH).layer == "cache"


def test_a_cache_for_another_rule_is_kept_if_the_snapshot_is_no_better(
    tmp_path: Path,
) -> None:
    """Fails if any snapshot replaces the cache, suited to the rule or not."""
    snapshots = _full_snapshots(tmp_path / "s")
    data = _full_file(timedelta(days=2), metrics=[DEEP_SWE])
    (snapshots / SNAPSHOTS[BENCHMARKS]).write_text(json.dumps(data))
    _seed(tmp_path, fetched_at=YOUNG, metrics=[TB_MAX])

    scores = _load(tmp_path, _Fetch(), refresh="never", snapshots=snapshots)

    part = _part(scores, BENCHMARKS)
    assert isinstance(part, Benchmarks)
    assert part.layer == "stale-cache"
    assert set(part.metrics) == {TB_MAX}


def test_a_download_is_compared_with_the_copy_in_use(tmp_path: Path) -> None:
    """Fails if a cache for another rule lets a bad download hide the snapshot."""
    snapshots = _full_snapshots(tmp_path / "s")
    _seed(tmp_path, fetched_at=YOUNG, metrics=[MetricId("Old", "1")])
    before = _bytes(tmp_path, BENCHMARKS)

    scores = _load(
        tmp_path,
        _Fetch({BENCHMARKS: FetchResult(200, _moved())}),
        snapshots=snapshots,
    )

    assert _part(scores, BENCHMARKS).layer == "snapshot"
    assert _bytes(tmp_path, BENCHMARKS) == before


def test_a_file_of_the_old_format_is_replaced_without_its_etag(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if a format 1 file is used, or could be renewed by a 304."""
    _seed(tmp_path, fetched_at=YOUNG)
    old = {**_file(BENCHMARKS, fetched_at=YOUNG), "format": 1}
    (tmp_path / FILES[BENCHMARKS]).write_text(json.dumps(old))
    fetch = _Fetch()

    scores = _load(tmp_path, fetch)

    assert fetch.tags == {BENCHMARKS_URL: None}
    assert _is_new(scores, BENCHMARKS)
    assert json.loads(_bytes(tmp_path, BENCHMARKS))["format"] == 2
    [warning] = _warnings(caplog)
    assert "Unsupported scores file format: 1" in warning
