"""Tests for reading Epoch's index and models.dev's benchmarks."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Collection
from typing import Any

import pytest

from emmykit.llm.scores_data import (
    BENCHMARKS_URL,
    EPOCH_MEMBER,
    EPOCH_MEMBER_MAX_BYTES,
    EPOCH_URL,
    Benchmarks,
    LabEntry,
    MetricId,
    ScoresDataError,
    parse_benchmarks_file,
    parse_epoch_index_file,
    reduce_benchmarks,
    reduce_epoch_index,
    validate_benchmarks_file,
    validate_epoch_index_file,
)
from tests._llm_samples import (
    EPOCH_SAMPLE,
    FETCHED,
    epoch_zip_sample,
    models_json_sample,
    sample_scores,
)

NAMES = frozenset({"Terminal-Bench", "DeepSWE"})
TB_MAX = MetricId("Terminal-Bench", "4.1", "max effort")


def _zip(text: str | bytes, member: str = EPOCH_MEMBER) -> bytes:
    """A compressed archive that holds one member."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, text)
    return buffer.getvalue()


def _damaged_zip() -> bytes:
    """An archive whose member no longer matches its checksum."""
    return epoch_zip_sample().replace(b"GPT-6 Sol", b"GPT-6 Sox")


def _inflated_offset_zip() -> bytes:
    """An archive whose end record puts its directory far past where it is.

    ``zipfile`` then places the member before the start of the file and raises a
    bare ``ValueError`` on seeking to it.
    """
    body = bytearray(epoch_zip_sample())
    # The end record is the last 22 bytes; the directory offset is 6 from the end.
    offset = int.from_bytes(body[-6:-2], "little")
    body[-6:-2] = (offset + 100_000).to_bytes(4, "little")
    return bytes(body)


def _epoch_file() -> dict[str, Any]:
    """The Epoch sample in its file format."""
    return reduce_epoch_index(epoch_zip_sample(), fetched_at=FETCHED, etag='"e"')


def _benchmarks_file(
    document: dict[str, Any] | None = None, names: Collection[str] = NAMES
) -> dict[str, Any]:
    """A ``models.json`` document (the sample by default) in its file format."""
    return reduce_benchmarks(
        json.dumps(models_json_sample() if document is None else document).encode(),
        benchmark_names=names,
        fetched_at=FETCHED,
        etag='"b"',
    )


def _benchmarks_of(*items: object) -> Benchmarks:
    """Parse a document with one model that has ``items``."""
    document = {"lab/model": {"name": "Model", "benchmarks": list(items)}}
    return parse_benchmarks_file(_benchmarks_file(document), layer="memory")


def _item(**changes: object) -> dict[str, object]:
    """A usable Terminal-Bench item, with ``changes``."""
    item: dict[str, object] = {
        "name": "Terminal-Bench",
        "score": 10.0,
        "version": "4.1",
        "variant": "max effort",
        "source": "https://www.tbench.ai/a",
    }
    item.update(changes)
    return item


def test_the_epoch_sample_reduces_to_its_names_and_values() -> None:
    """Fails if a row is lost, or another archive member leaks into the scores."""
    data = _epoch_file()
    assert data == {
        "format": 1,
        "source": EPOCH_URL,
        "fetched_at": "2026-12-24T12:00:00+00:00",
        "etag": '"e"',
        "scores": EPOCH_SAMPLE,
    }


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"not a zip", "zip"),
        (_zip("Display name,eci\nA,1\n", "other.csv"), "has no.*eci_scores"),
        (_zip("Display name,date\nA,1\n"), "eci"),
        (_zip("Model,eci\nA,1\n"), "Display name"),
        (_zip("Display name,eci\nA,1\nA,2\n"), "'A' twice"),
        (_zip("Display name,eci\n,1\nA,\nB,n/a\nC,inf\n"), "no usable row"),
        (_zip(b"Display name,eci\n\xff\xfe,1\n"), "cannot be read"),
        (_damaged_zip(), "cannot be read"),
        (_inflated_offset_zip(), "cannot be read"),
        (_zip("Display name,eci\n" + "x" * 200_000 + ",1\n"), "cannot be read"),
        (_zip(b"x" * (EPOCH_MEMBER_MAX_BYTES + 1)), "larger than"),
    ],
    ids=[
        "not-a-zip",
        "no-member",
        "no-eci",
        "no-display-name",
        "duplicate-name",
        "no-usable-row",
        "not-utf-8",
        "bad-checksum",
        "bad-offset",
        "oversized-field",
        "too-large",
    ],
)
def test_a_malformed_archive_is_rejected(body: bytes, message: str) -> None:
    """Fails if a bad archive is accepted or escapes as some other exception."""
    with pytest.raises(ScoresDataError, match=message):
        reduce_epoch_index(body, fetched_at=FETCHED)


@pytest.mark.parametrize("row", ["Odd,", "Odd,nan", "Odd,-inf", ",5", "  ,5", "Odd"])
def test_an_unscored_epoch_row_is_skipped(row: str) -> None:
    """Fails if a blank or non-finite row is stored, or spoils the good rows."""
    body = _zip(f"Display name,eci\nA,1\n{row}\nB,2\n")
    assert reduce_epoch_index(body, fetched_at=FETCHED)["scores"] == {
        "A": 1.0,
        "B": 2.0,
    }


def test_a_byte_order_mark_does_not_hide_a_column() -> None:
    """Fails if the mark stays glued to the first column name."""
    body = _zip("\ufeffDisplay name,eci\nA,1\n".encode())
    assert reduce_epoch_index(body, fetched_at=FETCHED)["scores"] == {"A": 1.0}


def test_the_benchmarks_sample_keeps_only_the_named_benchmarks() -> None:
    """Fails if an unasked benchmark or excluded source gets in, or a model is lost."""
    data = _benchmarks_file()
    assert {k: data[k] for k in ("format", "source", "fetched_at", "etag")} == {
        "format": 1,
        "source": BENCHMARKS_URL,
        "fetched_at": "2026-12-24T12:00:00+00:00",
        "etag": '"b"',
    }
    assert data["benchmark_names"] == ["DeepSWE", "Terminal-Bench"]
    assert data["excluded"] == 2
    assert [metric["variant"] for metric in data["metrics"]] == [
        None,
        "max effort",
        "xhigh effort",
    ]
    parsed = parse_benchmarks_file(data, layer="cache")
    assert parsed.names == NAMES
    assert parsed.layer == "cache"
    assert parsed.fetched_at == FETCHED
    assert parsed.metrics == {
        TB_MAX: {
            "openai/gpt-6-sol": 60.0,
            "openai/gpt-6-luna": 30.0,
            "openai/gpt-5-luna": 20.0,
            "anthropic/claude-sonnet-5-6": 60.0,
            "zhipuai/glm-5.4": 45.0,
        },
        MetricId("DeepSWE", "1.1"): {
            "anthropic/claude-sonnet-5-6": 70.0,
            "anthropic/claude-haiku-5": 40.0,
            "mistral/mistral-large-4": 50.0,
        },
        MetricId("Terminal-Bench", "4.1", "xhigh effort"): {
            "mistral/mistral-large-4": 80.0
        },
    }
    assert parsed.entries == {
        key: LabEntry(key, name, family, released)
        for key, name, family, released in [
            ("openai/gpt-6-sol", "GPT-6 Sol", "gpt-sol", "2026-06-01"),
            ("openai/gpt-6-luna", "GPT-6 Luna", "gpt-luna", "2026-06-01"),
            ("openai/gpt-5-luna", "GPT-5 Luna", "gpt-luna", "2025-12-01"),
            (
                "anthropic/claude-sonnet-5-6",
                "Claude Sonnet 5.6",
                "claude-sonnet",
                "2026-06-01",
            ),
            (
                "anthropic/claude-haiku-5",
                "Claude Haiku 5",
                "claude-haiku",
                "2026-01-15",
            ),
            (
                "mistral/mistral-large-4",
                "Mistral Large 4",
                "mistral-large",
                "2026-06-01",
            ),
            (
                "mistral/mistral-small-3-1",
                "Mistral Small 3.1 24B",
                "mistral-small",
                "2025-03-17",
            ),
            ("zhipuai/glm-5.4", "GLM-5.4", "glm", "2026-06-01"),
        ]
    }
    assert parsed.entries["zhipuai/glm-5.4"].lab == "zhipuai"


def test_the_sample_helper_holds_both_documents() -> None:
    """Fails if the helper later tasks share drops or swaps a document."""
    scores = sample_scores()
    assert scores.epoch is not None
    assert scores.benchmarks is not None
    assert scores.epoch.scores == EPOCH_SAMPLE
    assert scores.epoch.fetched_at == FETCHED
    assert scores.benchmarks.names == NAMES


@pytest.mark.parametrize(
    "source",
    [
        None,
        "",
        "not a url",
        42,
        "https://[half",
        "https://openrouter.ai/a",
        "https://www.artificialanalysis.ai/a",
        "https://ArtificialAnalysis.ai:443/a",
        "https://openrouter.ai./a",
    ],
)
def test_an_item_without_a_usable_source_is_dropped(source: object) -> None:
    """Fails if a score that may not be redistributed gets into the file."""
    item = _item(source=source)
    if source is None:
        del item["source"]
    parsed = _benchmarks_of(item)
    assert parsed.metrics == {}


@pytest.mark.parametrize(
    "source",
    ["https://notopenrouter.ai/a", "https://example.com/openrouter.ai"],
)
def test_a_lookalike_source_is_kept(source: str) -> None:
    """Fails if exclusion matches text in the URL instead of the host."""
    assert _benchmarks_of(_item(source=source)).metrics == {TB_MAX: {"lab/model": 10.0}}


@pytest.mark.parametrize(
    "changes",
    [
        {"score": None},
        {"score": "10"},
        {"score": True},
        {"score": float("nan")},
        {"score": float("inf")},
        {"score": 10**400},
        {"version": 4.1},
        {"variant": ["max effort"]},
        {"dataset": 1},
    ],
)
def test_an_unreadable_item_is_dropped(changes: dict[str, object]) -> None:
    """Fails if a bad score is stored, or a bad version passes as "no version"."""
    assert _benchmarks_of(_item(**changes)).metrics == {}


def test_the_highest_score_of_a_metric_wins() -> None:
    """Fails if the first or the last item wins instead of the highest."""
    parsed = _benchmarks_of(_item(score=10), _item(score=30), _item(score=20))
    assert parsed.metrics == {TB_MAX: {"lab/model": 30.0}}


def test_a_task_set_makes_a_separate_metric() -> None:
    """Fails if scores on different task sets are merged into one metric."""
    parsed = _benchmarks_of(_item(score=10), _item(score=30, dataset="public"))
    assert parsed.metrics == {
        TB_MAX: {"lab/model": 10.0},
        MetricId("Terminal-Bench", "4.1", "max effort", "public"): {"lab/model": 30.0},
    }


def test_unusable_entries_and_items_do_not_spoil_the_rest() -> None:
    """Fails if a nameless entry is kept or odd shapes raise."""
    document: dict[str, Any] = {
        "lab/text": "nonsense",
        "lab/nameless": {"benchmarks": [_item()]},
        "lab/empty": {"name": "", "benchmarks": [_item()]},
        "lab/odd": {"name": "Odd", "family": 3, "benchmarks": "nonsense"},
        "lab/good": {"name": "Good", "benchmarks": ["nonsense", _item()]},
    }
    parsed = parse_benchmarks_file(_benchmarks_file(document), layer="memory")
    assert parsed.entries == {
        "lab/odd": LabEntry("lab/odd", "Odd", None, None),
        "lab/good": LabEntry("lab/good", "Good", None, None),
    }
    assert parsed.metrics == {TB_MAX: {"lab/good": 10.0}}


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"{not json", "not JSON"),
        (b"\xff\xfe\x00", "not JSON"),
        (b"[" * 100_000, "not JSON"),
        (b"[1, 2]", "not a JSON object"),
    ],
    ids=["syntax", "encoding", "too-deep", "array"],
)
def test_a_malformed_models_document_is_rejected(body: bytes, message: str) -> None:
    """Fails if a bad download escapes as some other exception."""
    with pytest.raises(ScoresDataError, match=message):
        reduce_benchmarks(body, benchmark_names=NAMES, fetched_at=FETCHED)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"format": 2}, "format"),
        ({"scores": None}, "scores"),
        ({"scores": {"A": 1.0}}, "two"),
        ({"scores": {"A": 1.0, "B": True}}, "'B'"),
        ({"scores": {"A": 1.0, "B": float("nan")}}, "'B'"),
        ({"scores": {"A": 1.0, "B": "2"}}, "'B'"),
    ],
)
def test_an_unfit_epoch_file_is_rejected(
    changes: dict[str, object], message: str
) -> None:
    """Fails if a file that cannot give percentiles replaces a good one."""
    with pytest.raises(ScoresDataError, match=message):
        validate_epoch_index_file({**_epoch_file(), **changes})


def _metric(score: object) -> dict[str, object]:
    """A metric in the file format with one score."""
    return {"name": "DeepSWE", "scores": {"lab/model": score}}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"format": 2}, "format"),
        ({"entries": {}}, "entries"),
        ({"entries": []}, "entries"),
        ({"metrics": None}, "metrics"),
        ({"metrics": ["nonsense"]}, "metric"),
        ({"metrics": [{"scores": {}}]}, "metric"),
        ({"metrics": [{"name": "DeepSWE", "scores": []}]}, "metric"),
        ({"metrics": [_metric(True)]}, "lab/model"),
        ({"metrics": [_metric(float("inf"))]}, "lab/model"),
    ],
)
def test_an_unfit_benchmarks_file_is_rejected(
    changes: dict[str, object], message: str
) -> None:
    """Fails if a broken file is accepted and replaces a good one."""
    with pytest.raises(ScoresDataError, match=message):
        validate_benchmarks_file({**_benchmarks_file(), **changes})


def test_a_collapsed_download_is_rejected_for_the_epoch_index() -> None:
    """Fails if a truncated table replaces a full one, or exactly half is refused."""
    previous = _epoch_file()
    previous["scores"] = {f"m{i}": float(i) for i in range(6)}
    data = _epoch_file()
    data["scores"] = {"a": 1.0, "b": 2.0, "c": 3.0}
    validate_epoch_index_file(data, previous=previous)
    del data["scores"]["c"]
    with pytest.raises(ScoresDataError, match="2 .*half.* 6"):
        validate_epoch_index_file(data, previous=previous)


def test_a_collapsed_download_is_rejected_for_the_benchmarks() -> None:
    """Fails if a truncated document replaces a full one, or half is refused."""
    previous = _benchmarks_file()
    data = _benchmarks_file()
    for key in list(data["entries"])[4:]:
        del data["entries"][key]
    validate_benchmarks_file(data, previous=previous)
    data["entries"].popitem()
    with pytest.raises(ScoresDataError, match="3 .*half.* 8"):
        validate_benchmarks_file(data, previous=previous)


def _scored(*counts: int) -> dict[str, Any]:
    """The sample benchmarks file with metrics that hold ``counts`` scores."""
    data = _benchmarks_file()
    data["metrics"] = [
        {
            "name": "DeepSWE",
            "version": str(n),
            "scores": {f"m{i}": 1.0 for i in range(c)},
        }
        for n, c in enumerate(counts)
    ]
    return data


def test_a_download_that_lost_its_scores_is_rejected() -> None:
    """Fails if a renamed upstream field can overwrite a copy that has scores."""
    document = models_json_sample()
    for entry in document.values():
        entry["results"] = entry.pop("benchmarks")
    data = _benchmarks_file(document)
    assert len(data["entries"]) == 8
    with pytest.raises(ScoresDataError, match="0 scores.*half.* 9"):
        validate_benchmarks_file(data, previous=_benchmarks_file())


def test_half_of_the_scores_over_all_metrics_is_enough() -> None:
    """Fails if exactly half is refused, or metrics are not totalled."""
    previous = _scored(4, 2)
    validate_benchmarks_file(_scored(1, 2), previous=previous)
    with pytest.raises(ScoresDataError, match="2 scores.*half.* 6"):
        validate_benchmarks_file(_scored(1, 1), previous=previous)


def test_lost_scores_are_allowed_when_the_benchmark_names_changed() -> None:
    """Fails if asking for other benchmarks is mistaken for lost scores."""
    previous = _benchmarks_file(names={"Terminal-Bench", "SWE-Bench Pro"})
    validate_benchmarks_file(_scored(), previous=previous)


def test_the_order_of_the_benchmark_names_does_not_matter() -> None:
    """Fails if a reordered name list switches the score check off."""
    previous = _benchmarks_file()
    previous["benchmark_names"].reverse()
    with pytest.raises(ScoresDataError, match="scores"):
        validate_benchmarks_file(_scored(), previous=previous)


@pytest.mark.parametrize(
    ("metric", "label"),
    [
        (TB_MAX, "Terminal-Bench / 4.1 / max effort"),
        (MetricId("DeepSWE", "1.1"), "DeepSWE / 1.1 / no variant"),
        (
            MetricId("X", dataset="public"),
            "X / no version / no variant / task set: public",
        ),
    ],
)
def test_metric_labels(metric: MetricId, label: str) -> None:
    """Fails if an absent part is dropped or printed as None."""
    assert metric.label == label


def test_a_file_round_trips() -> None:
    """Fails if a file holds something JSON changes, breaking the cache."""
    epoch = _epoch_file()
    benchmarks = _benchmarks_file()
    validate_epoch_index_file(json.loads(json.dumps(epoch)))
    validate_benchmarks_file(json.loads(json.dumps(benchmarks)))
    assert parse_epoch_index_file(
        json.loads(json.dumps(epoch)), layer="cache"
    ) == parse_epoch_index_file(epoch, layer="cache")
    assert parse_benchmarks_file(
        json.loads(json.dumps(benchmarks)), layer="cache"
    ) == parse_benchmarks_file(benchmarks, layer="cache")


def test_a_damaged_header_parses_as_unknown() -> None:
    """Fails if parsing a cached file with a bad time or name list raises."""
    parsed = parse_benchmarks_file(
        {**_benchmarks_file(), "fetched_at": "yesterday", "benchmark_names": None},
        layer="cache",
    )
    assert parsed.fetched_at is None
    assert parsed.names == frozenset()
