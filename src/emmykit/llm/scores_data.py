"""Reading Epoch's capability index and models.dev's benchmarks.

Two public downloads say how skilled a model is: Epoch AI's archive, which holds
one index value per model, and models.dev's ``models.json``, which lists
benchmark scores for each lab's models. Each is reduced here to a small file
format, then validated and parsed. A download or file that is not fit to be used
raises ``ScoresDataError``.

Of the benchmarks, only the metrics that the scoring rule reads keep their
scores; the other metrics of the same benchmarks keep a count. Scores whose
stated source mentions a site that does not allow redistribution
(``EXCLUDED_SOURCES``), or with no stated source, are neither stored nor counted.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final
from urllib.parse import urlsplit

EPOCH_URL: Final = "https://epoch.ai/data/benchmark_data.zip"
EPOCH_MEMBER: Final = "epoch_capabilities_index/eci_scores.csv"
EPOCH_MEMBER_MAX_BYTES: Final = 8 * 1024 * 1024
BENCHMARKS_URL: Final = "https://models.dev/models.json"
EXCLUDED_SOURCES: Final = (
    "artificialanalysis.ai",
    "openrouter.ai",
)  # no redistribution
EPOCH_FORMAT: Final = 1
BENCHMARKS_FORMAT: Final = 2
# With fewer scored models, a benchmark metric is not fit to rank by.
MIN_METRIC_MODELS: Final = 8


class ScoresDataError(ValueError):
    """A scores download or file is not fit to be used."""


@dataclass(frozen=True)
class MetricId:
    """One benchmark as measured one way; only equal ids are comparable.

    Attributes:
        name: The benchmark.
        version: Its version, if the source names one.
        variant: The setting it was run at, if the source names one.
        dataset: The task set, when the source names one.
    """

    name: str
    version: str | None = None
    variant: str | None = None
    dataset: str | None = None

    @property
    def label(self) -> str:
        """The metric in words, for messages and for ordering."""
        version = "no version" if self.version is None else self.version
        variant = "no variant" if self.variant is None else self.variant
        label = f"{self.name} / {version} / {variant}"
        return label if self.dataset is None else f"{label} / task set: {self.dataset}"


@dataclass(frozen=True)
class LabEntry:
    """One models.dev per-lab entry.

    Attributes:
        key: The entry's ``"lab/model"`` identifier.
        name: The display name.
        family: The model family, if stated.
        release_date: The release date as stated, if stated.
    """

    key: str
    name: str
    family: str | None
    release_date: str | None

    @property
    def lab(self) -> str:
        """The lab: the text before the first ``"/"``."""
        return self.key.partition("/")[0]


@dataclass(frozen=True)
class EpochIndex:
    """Epoch's capability index.

    Attributes:
        scores: Index value by display name.
        fetched_at: When the download was made, if known.
        layer: Where this copy came from.
    """

    scores: Mapping[str, float]
    fetched_at: datetime | None = None
    layer: str = "memory"


@dataclass(frozen=True)
class Benchmarks:
    """models.dev's per-lab entries and their benchmark scores.

    Attributes:
        entries: Every entry, by key.
        metrics: For each rule metric the file was reduced with, raw score by
            entry key. A metric that nothing scores is there, and empty.
        counts: How many models each other metric of the same benchmarks scores.
        fetched_at: When the download was made, if known.
        layer: Where this copy came from.
    """

    entries: Mapping[str, LabEntry]
    metrics: Mapping[MetricId, Mapping[str, float]]
    counts: Mapping[MetricId, int] = field(default_factory=dict)
    fetched_at: datetime | None = None
    layer: str = "memory"


@dataclass(frozen=True)
class ScoresData:
    """Both scores documents; ``None`` means there is no usable copy anywhere.

    Attributes:
        epoch: Epoch's index.
        benchmarks: models.dev's benchmarks.
    """

    epoch: EpochIndex | None = None
    benchmarks: Benchmarks | None = None


def _mapping(value: object) -> Mapping[str, Any]:
    """Return ``value`` if it is a mapping, else an empty one."""
    return value if isinstance(value, Mapping) else {}


def _text(value: object) -> str | None:
    """Return ``value`` if it is a string, else ``None``."""
    return value if isinstance(value, str) else None


def _mappings(value: object) -> list[Mapping[str, Any]]:
    """Return the items of ``value`` as mappings if it is a list, else none."""
    return [_mapping(item) for item in value] if isinstance(value, list) else []


def _number(value: object) -> float | None:
    """Return ``value`` as a float if it is a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    # The bounds also reject NaN, infinity and integers too big for a float.
    if not -sys.float_info.max <= value <= sys.float_info.max:
        return None
    return float(value)


def _parse_time(value: object) -> datetime | None:
    """Read an ISO 8601 time, or ``None`` if it cannot be read."""
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _file(
    version: int, source: str, fetched_at: datetime, etag: str | None, **content: Any
) -> dict[str, Any]:
    """Build a scores file: the common header followed by ``content``."""
    return {
        "format": version,
        "source": source,
        "fetched_at": fetched_at.isoformat(),
        "etag": etag,
        **content,
    }


def _epoch_table(body: bytes) -> str:
    """Return the text of the index table in Epoch's archive.

    Args:
        body: The zip.

    Returns:
        The table, without any byte order mark.

    Raises:
        ScoresDataError: The archive or the member cannot be read, the member is
            missing, or it is larger than ``EPOCH_MEMBER_MAX_BYTES``.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            if EPOCH_MEMBER not in archive.namelist():
                raise ScoresDataError(f"Epoch's archive has no {EPOCH_MEMBER}")
            # The declared size bounds what reading the member can return.
            if archive.getinfo(EPOCH_MEMBER).file_size > EPOCH_MEMBER_MAX_BYTES:
                raise ScoresDataError(
                    f"{EPOCH_MEMBER} is larger than {EPOCH_MEMBER_MAX_BYTES} bytes"
                )
            return archive.read(EPOCH_MEMBER).decode("utf-8-sig")
    except ScoresDataError:
        raise
    # zipfile documents no closed set of errors for damaged input (it raises a
    # bare ValueError for some), so whatever it raises means the same thing.
    except Exception as error:
        raise ScoresDataError(f"Epoch's zip archive cannot be read: {error}") from error


def reduce_epoch_index(
    body: bytes, *, fetched_at: datetime, etag: str | None = None
) -> dict[str, Any]:
    """Turn Epoch's benchmark archive into the index file format.

    Args:
        body: The zip as downloaded.
        fetched_at: When it was fetched.
        etag: The entity tag it was served with.

    Returns:
        A JSON-serialisable mapping in format ``EPOCH_FORMAT``. A row with a
        blank name or without a finite index value is left out.

    Raises:
        ScoresDataError: The archive or its table cannot be read, the table lacks
            a needed column, names a model twice or has no usable row.
    """
    scores: dict[str, float] = {}
    try:
        rows = csv.DictReader(io.StringIO(_epoch_table(body), newline=""))
        for column in ("Display name", "eci"):
            if column not in (rows.fieldnames or ()):
                raise ScoresDataError(f"Epoch's table has no {column!r} column")
        for row in rows:
            name = (row["Display name"] or "").strip()
            try:
                value = _number(float(row["eci"] or ""))
            except ValueError:
                continue
            if not name or value is None:
                continue
            if name in scores:
                raise ScoresDataError(f"Epoch's table lists {name!r} twice")
            scores[name] = value
    except csv.Error as error:
        raise ScoresDataError(f"Epoch's table cannot be read: {error}") from error
    if not scores:
        raise ScoresDataError("Epoch's table has no usable row")
    return _file(EPOCH_FORMAT, EPOCH_URL, fetched_at, etag, scores=scores)


def _check_format(data: Mapping[str, Any], expected: int) -> None:
    """Reject a scores file of another format.

    Args:
        data: The file.
        expected: The format this version reads.

    Raises:
        ScoresDataError: The format is not ``expected``.
    """
    version = data.get("format")
    if version != expected:
        raise ScoresDataError(f"Unsupported scores file format: {version!r}")


def _check_scores(scores: Mapping[str, Any], where: str) -> None:
    """Reject scores that are not all finite numbers.

    Args:
        scores: Score by name or key.
        where: What holds them, for the error message.

    Raises:
        ScoresDataError: A score is not a finite number.
    """
    for key, value in scores.items():
        if _number(value) is None:
            raise ScoresDataError(f"{where} has no usable score for {key!r}")


def _check_size(
    data: Mapping[str, Any],
    previous: Mapping[str, Any] | None,
    key: str,
    label: str,
) -> None:
    """Reject a file that has collapsed against the one it would replace.

    Args:
        data: The new file.
        previous: The file in use, if any.
        key: The field whose size is compared.
        label: What that field counts, for the error message.

    Raises:
        ScoresDataError: There are fewer than half as many as before.
    """
    if previous is None:
        return
    count, before = len(data[key]), len(_mapping(previous.get(key)))
    if count * 2 < before:
        raise ScoresDataError(
            f"Scores file has {count} {label}, under half of the previous {before}"
        )


def validate_epoch_index_file(
    data: Mapping[str, Any], *, previous: Mapping[str, Any] | None = None
) -> None:
    """Check that an index file is fit to replace the one in use.

    Args:
        data: The file to check.
        previous: The file it would replace, if any.

    Raises:
        ScoresDataError: The format is not ``EPOCH_FORMAT``, ``scores`` is not a
            mapping of at least two names to finite numbers, or it has fewer than
            half as many names as ``previous``.
    """
    _check_format(data, EPOCH_FORMAT)
    scores = data.get("scores")
    if not isinstance(scores, Mapping):
        raise ScoresDataError("Epoch index 'scores' is not a mapping")
    if len(scores) < 2:
        raise ScoresDataError("Epoch index has fewer than two scores")
    _check_scores(scores, "Epoch index")
    _check_size(data, previous, "scores", "names")


def parse_epoch_index_file(data: Mapping[str, Any], *, layer: str) -> EpochIndex:
    """Parse an index file.

    Args:
        data: A file in the index format, already validated.
        layer: Where the data came from.

    Returns:
        The index.
    """
    return EpochIndex(
        scores={
            name: score
            for name, value in _mapping(data.get("scores")).items()
            if (score := _number(value)) is not None
        },
        fetched_at=_parse_time(data.get("fetched_at")),
        layer=layer,
    )


def _redistributable(source: object) -> bool:
    """Say whether ``source`` is a URL that mentions no excluded site."""
    if not isinstance(source, str):
        return False
    try:
        host = urlsplit(source).hostname
    except ValueError:
        return False
    # Anywhere in the text, so that an archived copy of a page is excluded too.
    text = source.lower()
    return bool(host) and not any(site in text for site in EXCLUDED_SOURCES)


def _metric_of(fields: Mapping[str, Any]) -> MetricId | None:
    """Return the metric of an item, or ``None`` if a part of it is unreadable."""
    name = _text(fields.get("name"))
    if name is None:
        return None
    parts = [fields.get(key) for key in ("version", "variant", "dataset")]
    # Reading a non-string as absent would mix it up with "no version".
    if not all(part is None or isinstance(part, str) for part in parts):
        return None
    return MetricId(name, *parts)


def _metric_fields(metric: MetricId) -> dict[str, str | None]:
    """Return a metric as the file states it; ``_metric_of`` reads it back."""
    return {
        "name": metric.name,
        "version": metric.version,
        "variant": metric.variant,
        "dataset": metric.dataset,
    }


def reduce_benchmarks(
    body: bytes,
    *,
    code_metrics: Collection[MetricId],
    fetched_at: datetime,
    etag: str | None = None,
) -> dict[str, Any]:
    """Turn models.dev's ``models.json`` into the benchmarks file format.

    Args:
        body: The document as downloaded.
        code_metrics: The metrics that the scoring rule reads.
        fetched_at: When it was fetched.
        etag: The entity tag it was served with.

    Returns:
        A JSON-serialisable mapping in format ``BENCHMARKS_FORMAT``. Every
        entry with a name is kept. ``metrics`` lists each rule metric, scored
        or not, with its scores: of several for one model, the highest.
        ``other_metrics`` lists the other metrics of the same benchmarks with
        the number of models they score. ``excluded`` counts the items of these
        benchmarks that could not be used.

    Raises:
        ScoresDataError: The document is not a JSON object.
    """
    try:
        document = json.loads(body)
    except (ValueError, RecursionError) as error:
        raise ScoresDataError(f"models.json is not JSON: {error}") from error
    if not isinstance(document, Mapping):
        raise ScoresDataError("models.json is not a JSON object")
    entries: dict[str, dict[str, str | None]] = {}
    names = {metric.name for metric in code_metrics}
    metrics: dict[MetricId, dict[str, float]] = {metric: {} for metric in code_metrics}
    excluded = 0
    for key, entry in document.items():
        fields = _mapping(entry)
        name = _text(fields.get("name"))
        if not name:
            continue
        entries[key] = {
            "name": name,
            "family": _text(fields.get("family")),
            "release_date": _text(fields.get("release_date")),
        }
        items = fields.get("benchmarks")
        for item in map(_mapping, items if isinstance(items, list) else ()):
            benchmark = _text(item.get("name"))
            if benchmark is None or benchmark not in names:
                continue
            score = _number(item.get("score"))
            metric = _metric_of(item)
            if (
                score is None
                or metric is None
                or not _redistributable(item.get("source"))
            ):
                excluded += 1
                continue
            scores = metrics.setdefault(metric, {})
            scores[key] = max(score, scores.get(key, score))
    ordered = sorted(metrics, key=lambda metric: metric.label)
    return _file(
        BENCHMARKS_FORMAT,
        BENCHMARKS_URL,
        fetched_at,
        etag,
        excluded=excluded,
        entries=entries,
        metrics=[
            {**_metric_fields(metric), "scores": metrics[metric]}
            for metric in ordered
            if metric in code_metrics
        ],
        other_metrics=[
            {**_metric_fields(metric), "count": len(metrics[metric])}
            for metric in ordered
            if metric not in code_metrics
        ],
    )


def _rule_counts(data: Mapping[str, Any]) -> dict[MetricId, int]:
    """Count the scores of each rule metric of a benchmarks file."""
    return {
        metric: len(_mapping(fields.get("scores")))
        for fields in _mappings(data.get("metrics"))
        if (metric := _metric_of(fields)) is not None
    }


def _other_counts(data: Mapping[str, Any]) -> dict[MetricId, int]:
    """Read how many models each other metric of a benchmarks file scores."""
    return {
        metric: count
        for fields in _mappings(data.get("other_metrics"))
        if (metric := _metric_of(fields)) is not None
        and (count := _count(fields.get("count"))) is not None
    }


def _count(value: object) -> int | None:
    """Return ``value`` if it is an integer from zero up."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _check_rule_metrics(data: Mapping[str, Any], previous: Mapping[str, Any]) -> None:
    """Reject a benchmarks file that the rule can no longer read.

    Args:
        data: The new file.
        previous: The file in use.

    Raises:
        ScoresDataError: A rule metric has fewer than ``MIN_METRIC_MODELS``
            scores, and that many or more in ``previous``.
    """
    before = _rule_counts(previous)
    for metric, count in _rule_counts(data).items():
        if count < MIN_METRIC_MODELS <= before.get(metric, 0):
            raise ScoresDataError(
                f"Benchmark metric {metric.label} has {count} scores, and "
                f"{before[metric]} in the copy in use"
            )


def _check_scores_kept(data: Mapping[str, Any], previous: Mapping[str, Any]) -> None:
    """Reject a benchmarks file that has lost its scores.

    Args:
        data: The new file.
        previous: The file in use. It is compared only if it was reduced with
            the same rule metrics.

    Raises:
        ScoresDataError: There are fewer than half as many scores as before,
            those that are only counted included.
    """
    rule, rule_before = _rule_counts(data), _rule_counts(previous)
    if rule.keys() != rule_before.keys():
        return
    count = sum(rule.values()) + sum(_other_counts(data).values())
    before = sum(rule_before.values()) + sum(_other_counts(previous).values())
    if count * 2 < before:
        raise ScoresDataError(
            f"Scores file has {count} scores, under half of the previous {before}"
        )


def validate_benchmarks_file(
    data: Mapping[str, Any],
    *,
    previous: Mapping[str, Any] | None = None,
    outdated: bool = False,
) -> None:
    """Check that a benchmarks file is fit to replace the one in use.

    Args:
        data: The file to check.
        previous: The file it would replace, if any.
        outdated: ``previous`` is so old that a much smaller file may replace
            it. One that the rule cannot read still may not.

    Raises:
        ScoresDataError: The format is not ``BENCHMARKS_FORMAT``, ``entries`` is
            not a mapping or is empty, ``metrics`` is not a list of metrics with
            finite scores or ``other_metrics`` one of metrics with counts. Or a
            rule metric has fewer than ``MIN_METRIC_MODELS`` scores but not in
            ``previous``. Or, unless ``outdated``, there are fewer than half as
            many entries as in ``previous``, or it was reduced with the same
            rule metrics and there are fewer than half as many scores in all.
    """
    _check_format(data, BENCHMARKS_FORMAT)
    entries = data.get("entries")
    if not isinstance(entries, Mapping) or not entries:
        raise ScoresDataError("Benchmarks 'entries' is empty or not a mapping")
    for key in ("metrics", "other_metrics"):
        if not isinstance(data.get(key), list):
            raise ScoresDataError(f"Benchmarks {key!r} is not a list")
    for fields in _mappings(data["metrics"]):
        metric, scores = _metric_of(fields), fields.get("scores")
        if metric is None or not isinstance(scores, Mapping):
            raise ScoresDataError(f"Benchmarks has a malformed metric: {fields!r}")
        _check_scores(scores, f"Benchmark {metric.name!r}")
    for fields in _mappings(data["other_metrics"]):
        if _metric_of(fields) is None or _count(fields.get("count")) is None:
            raise ScoresDataError(f"Benchmarks has a malformed metric: {fields!r}")
    if previous is None:
        return
    _check_rule_metrics(data, previous)
    if not outdated:
        _check_size(data, previous, "entries", "entries")
        _check_scores_kept(data, previous)


def parse_benchmarks_file(data: Mapping[str, Any], *, layer: str) -> Benchmarks:
    """Parse a benchmarks file.

    Args:
        data: A file in the benchmarks format, already validated.
        layer: Where the data came from.

    Returns:
        The benchmarks.
    """
    entries: dict[str, LabEntry] = {}
    for key, entry in _mapping(data.get("entries")).items():
        fields = _mapping(entry)
        entries[key] = LabEntry(
            key=key,
            name=_text(fields.get("name")) or key,
            family=_text(fields.get("family")),
            release_date=_text(fields.get("release_date")),
        )
    metrics: dict[MetricId, Mapping[str, float]] = {}
    for item in _mappings(data.get("metrics")):
        metric = _metric_of(item)
        if metric is not None:
            metrics[metric] = {
                key: score
                for key, value in _mapping(item.get("scores")).items()
                if (score := _number(value)) is not None
            }
    return Benchmarks(
        entries=entries,
        metrics=metrics,
        counts=_other_counts(data),
        fetched_at=_parse_time(data.get("fetched_at")),
        layer=layer,
    )
