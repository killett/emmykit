"""Tests for the scoring rule and the join of catalogue rows with scores."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from emmykit.llm.catalogue import CatalogueEntry
from emmykit.llm.scores import (
    UNKNOWN,
    RowScores,
    ScoreRule,
    ScoreRuleError,
    Skill,
    load_rule,
    normalize_name,
    percentiles,
    score_rows,
    scores_problems,
)
from emmykit.llm.scores_data import (
    MetricId,
    ScoresData,
    parse_benchmarks_file,
    parse_epoch_index_file,
    reduce_benchmarks,
    reduce_epoch_index,
)

from ._llm_samples import (
    EPOCH_SAMPLE,
    FETCHED,
    epoch_zip_sample,
    full_models_json_sample,
    models_json_sample,
    sample_catalogue,
    sample_rule,
    sample_scores,
)

NONE = (None, "none")
HAIKU = "inherited:anthropic/claude-haiku-5"
SMALL = "inherited:mistral/mistral-small-3-1"
# row: ((general value, source), (code value, source))
EXPECTED: dict[str, tuple[tuple[float | None, str], tuple[float | None, str]]] = {
    "openai/gpt-6-sol": ((0.75, "measured"), (0.875, "measured")),
    "openai/gpt-6-luna": ((0.5, "measured"), (0.25, "measured")),
    "openai/gpt-5-mini": (NONE, NONE),
    "openai/gpt-4o": (NONE, NONE),
    "openai/gpt-free": (NONE, (0.0, "inherited:openai/gpt-5-luna")),
    "openai/text-embedding-3-small": (NONE, NONE),
    "anthropic/claude-sonnet-5-6": ((1.0, "measured"), (0.875, "measured")),
    "anthropic/claude-haiku-5-5": ((0.25, HAIKU), (0.0, HAIKU)),
    "mistral/mistral-large-4": (NONE, (0.5, "measured")),
    "mistral/mistral-small-2603": ((0.0, SMALL), NONE),
    "mistral/deepseek-v4-1-flash-1017": (NONE, NONE),
    "mistral/zai-glm-5-4": (NONE, (0.5, "measured")),
    "mirror/claude-sonnet-5-6": ((1.0, "measured"), (0.875, "measured")),
    "mirror/mistral-small-2512": ((0.0, SMALL), NONE),
    "mirror/gpt-5-mini-turbo": (NONE, NONE),
    "mirror/mystery-1": (NONE, NONE),
}


def _data(
    document: Mapping[str, Any] | None = None,
    epoch: Mapping[str, float] = EPOCH_SAMPLE,
    metrics: Collection[MetricId] | None = None,
) -> ScoresData:
    """Both documents, reduced and parsed from variations of the samples."""
    if document is None:
        document = full_models_json_sample()
    if metrics is None:
        metrics = sample_rule().code_metrics
    return ScoresData(
        epoch=parse_epoch_index_file(
            reduce_epoch_index(epoch_zip_sample(epoch), fetched_at=FETCHED),
            layer="memory",
        ),
        benchmarks=parse_benchmarks_file(
            reduce_benchmarks(
                json.dumps(document).encode(),
                code_metrics=metrics,
                fetched_at=FETCHED,
            ),
            layer="memory",
        ),
    )


def _entry(
    name: str,
    *,
    family: str = "gpt-luna",
    released: str = "2025-12-01",
    tb: float | None = None,
    version: str = "4.1",
    variant: str = "max effort",
) -> dict[str, Any]:
    """One models.json entry with at most one Terminal-Bench score."""
    items = []
    if tb is not None:
        items.append(
            {
                "name": "Terminal-Bench",
                "version": version,
                "variant": variant,
                "score": tb,
                "source": "https://www.tbench.ai/a",
            }
        )
    return {
        "name": name,
        "family": family,
        "release_date": released,
        "benchmarks": items,
    }


def _with_entries(entries: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """The sample document with more entries, by key."""
    return {**models_json_sample(), **entries}


def _score(
    data: ScoresData,
    rows: list[CatalogueEntry] | None = None,
    rule: ScoreRule | None = None,
) -> dict[str, RowScores]:
    """Score the sample catalogue's rows, or the given ones."""
    if rows is None:
        rows = list(sample_catalogue().entries.values())
    return score_rows(rows, data, sample_rule() if rule is None else rule)


def _assert_skill(skill: Skill, value: float | None, source: str) -> None:
    """Assert a skill's source and value."""
    assert skill.source == source
    if value is None:
        assert skill.value is None
    else:
        assert skill.value == pytest.approx(value)


def _zed(
    model_id: str,
    display_name: str,
    *,
    host: str = "h",
    canonical: str | None = None,
    status: str | None = None,
) -> CatalogueEntry:
    """A row with no lab or date, so that it can inherit nothing."""
    return CatalogueEntry(
        host=host,
        model_id=model_id,
        display_name=display_name,
        canonical=canonical,
        status=status,
    )


def _zed_data() -> ScoresData:
    """``lab/zed-1`` scores 4/6 in both skills; ``lab/zed-2`` scores 0.0 in both."""
    return _data(
        _with_entries(
            {
                "lab/zed-1": _entry("Zed 1", tb=50.0),
                "lab/zed-2": _entry("Zed 2", tb=10.0),
            }
        ),
        {**EPOCH_SAMPLE, "Zed 1": 130.0, "Zed 2": 90.0},
    )


def test_normalize_name_keeps_only_letters_and_digits() -> None:
    """Fails if case, spaces or punctuation survive, or digits are dropped."""
    assert normalize_name("GPT-6 Sol (v2.1)_x") == "gpt6solv21x"


def test_percentiles_share_the_mean_rank_among_ties() -> None:
    """Fails if ties take the lowest or highest rank, or one score gets a rank."""
    assert percentiles({"a": 60, "b": 60, "c": 45, "d": 30, "e": 20}) == {
        "a": 0.875,
        "b": 0.875,
        "c": 0.5,
        "d": 0.25,
        "e": 0.0,
    }
    assert percentiles({"a": 60}) == {}
    assert percentiles({}) == {}


def test_the_sample_rows_get_the_expected_skills() -> None:
    """Fails if the join, ranking or inheritance differs from the accepted table."""
    found = _score(sample_scores())

    assert set(found) == set(EXPECTED)
    for row, (general, code) in EXPECTED.items():
        _assert_skill(found[row].general, *general)
        _assert_skill(found[row].code, *code)


def test_a_code_skill_says_which_metric_gave_it() -> None:
    """Fails if a metric is lost, mixed up, or given to a general skill."""
    terminal_bench = "Terminal-Bench / 4.1 / max effort"
    deep_swe = "DeepSWE / 1.1 / no variant"

    found = _score(sample_scores())

    assert {name: skills.code.metric for name, skills in found.items()} == {
        name: None if code[0] is None else terminal_bench
        for name, (_, code) in EXPECTED.items()
    } | {
        "mistral/mistral-large-4": deep_swe,
        # Inherited: the metric is the one that scored the parent.
        "anthropic/claude-haiku-5-5": deep_swe,
    }
    assert {skills.general.metric for skills in found.values()} == {None}


def test_the_first_metric_wins_over_a_better_later_one() -> None:
    """Fails if metrics are averaged (0.9375) or the best one is taken (1.0)."""
    found = _score(sample_scores())

    _assert_skill(found["anthropic/claude-sonnet-5-6"].code, 0.875, "measured")


def test_another_variant_is_another_metric() -> None:
    """Fails if Terminal-Bench at ``xhigh effort`` is read as ``max effort``."""
    document = models_json_sample()
    entry = document["mistral/mistral-large-4"]
    entry["benchmarks"] = [b for b in entry["benchmarks"] if b["name"] != "DeepSWE"]

    found = _score(_data(document))

    assert found["mistral/mistral-large-4"].code == UNKNOWN


def test_another_version_is_another_metric() -> None:
    """Fails if a Terminal-Bench 4.0 score joins the 4.1 ranking."""
    entry = _entry("x", family="gpt-mini", tb=99.0, version="4.0")
    document = _with_entries({"openai/gpt-5-mini": entry})

    found = _score(_data(document))

    assert found["openai/gpt-5-mini"].code == UNKNOWN
    before = _score(sample_scores())
    assert {k: v.code for k, v in found.items()} == {
        k: v.code for k, v in before.items()
    }


def test_a_parent_must_be_strictly_earlier() -> None:
    """Fails if a model released the same day as the row can be its parent."""
    found = _score(sample_scores())

    assert found["openai/gpt-free"].code.source == "inherited:openai/gpt-5-luna"


@pytest.mark.parametrize(
    ("key", "released", "parent"),
    [
        # Older, though it scores higher: the newest parent wins, not the best.
        ("openai/gpt-4-luna", "2025-01-01", "openai/gpt-5-luna"),
        # Same day as gpt-5-luna, which scores lower, whichever key sorts last.
        ("openai/gpt-5.1-luna", "2025-12-01", "openai/gpt-5-luna"),
        ("openai/a-luna", "2025-12-01", "openai/gpt-5-luna"),
        # Newer, though it scores higher.
        ("openai/gpt-5.1-luna", "2025-12-02", "openai/gpt-5.1-luna"),
    ],
)
def test_the_most_recent_scored_parent_is_chosen(
    key: str, released: str, parent: str
) -> None:
    """Fails if the parent is picked by score, by position or by key alone."""
    document = models_json_sample()
    document[key] = _entry("Other Luna", released=released, tb=90.0)

    found = _score(_data(document))

    assert found["openai/gpt-free"].code.source == f"inherited:{parent}"


def test_between_equal_parents_of_one_day_the_last_key_is_named() -> None:
    """Fails if the source of an inherited skill depends on the entries' order."""
    entries = {
        key: _entry("Other Luna", tb=20.0)
        for key in ("openai/gpt-5.1-luna", "openai/a-luna")
    }

    found = _score(_data(_with_entries(entries)))["openai/gpt-free"].code

    assert found.source == "inherited:openai/gpt-5.1-luna"


@pytest.mark.parametrize("released", ["2026-05", "2026", "2026-05-1", "20260501"])
def test_a_parent_without_a_full_date_is_no_parent(released: str) -> None:
    """Fails if a month is read as earlier than the days in it."""
    entry = _entry("Other Luna", released=released, tb=90.0)
    data = _data(_with_entries({"openai/gpt-5.1-luna": entry}))

    assert _score(data)["openai/gpt-free"].code.source == "inherited:openai/gpt-5-luna"


@pytest.mark.parametrize("released", ["2026-06", "2027"])
def test_a_row_without_a_full_date_inherits_nothing(released: str) -> None:
    """Fails if a row dated by month or year is compared with full dates."""
    row = sample_catalogue().entries["anthropic/claude-haiku-5-5"]

    found = _score(sample_scores(), [replace(row, release_date=released)])

    assert found[row.name] == RowScores(UNKNOWN, UNKNOWN)


def test_each_skill_inherits_on_its_own() -> None:
    """Fails if a row with one measured skill cannot inherit the other."""
    data = _data(
        _with_entries(
            {
                "mistral/mistral-large-3": _entry(
                    "Mistral Large 3", family="mistral-large", released="2025-01-01"
                )
            }
        ),
        {**EPOCH_SAMPLE, "Mistral Large 3": 90.0},
    )

    found = _score(data)["mistral/mistral-large-4"]

    _assert_skill(found.general, 0.0, "inherited:mistral/mistral-large-3")
    _assert_skill(found.code, 0.5, "measured")


@pytest.mark.parametrize("missing", ["lab", "family", "release_date"])
def test_a_row_without_lab_family_or_date_inherits_nothing(missing: str) -> None:
    """Fails if an unknown lab, family or date is treated as matching or early."""
    row = sample_catalogue().entries["anthropic/claude-haiku-5-5"]
    cleared: dict[str, Any] = {missing: None}
    row = replace(row, **cleared)

    found = _score(sample_scores(), [row])

    assert found[row.name] == RowScores(UNKNOWN, UNKNOWN)


@pytest.mark.parametrize(
    "change", [{"lab": "openai"}, {"family": "claude-sonnet"}], ids=["lab", "family"]
)
def test_a_parent_shares_both_lab_and_family(change: dict[str, Any]) -> None:
    """Fails if only one of lab and family has to match the parent."""
    row = sample_catalogue().entries["anthropic/claude-haiku-5-5"]
    row = replace(row, **change)

    found = _score(sample_scores(), [row])

    assert HAIKU not in (found[row.name].general.source, found[row.name].code.source)


def test_a_skill_of_zero_is_known() -> None:
    """Fails if a lowest percentile is treated as unknown."""
    found = _score(sample_scores())["mistral/mistral-small-2603"].general

    assert found == Skill(0.0, SMALL)


def test_the_alias_is_needed() -> None:
    """Fails if a name matches without the alias the rule provides."""
    rule = replace(sample_rule(), general_aliases={})

    found = _score(sample_scores(), rule=rule)

    assert found["mistral/mistral-small-2603"].general == UNKNOWN


def test_a_latest_row_uses_its_plain_twin() -> None:
    """Fails if ``(latest)`` rows lose their twin's key and name."""
    latest = _zed("zed-latest", "Zed 1 (latest)")
    plain = _zed("zed-1", "Zed 1", canonical="lab/zed-1")

    found = _score(_zed_data(), [latest, plain])

    _assert_skill(found["h/zed-latest"].general, 4 / 6, "measured")
    _assert_skill(found["h/zed-latest"].code, 4 / 6, "measured")


def test_a_twin_needs_the_plain_name_on_the_same_host() -> None:
    """Fails if rows are grouped across hosts or without a plain-named row."""
    latest = _zed("zed-latest", "Zed 1 (latest)")
    other_latest = _zed("zed-b", "Zed 1 (latest)", canonical="lab/zed-1")
    elsewhere = _zed("zed-1", "Zed 1", host="g", canonical="lab/zed-1")

    found = _score(_zed_data(), [latest, other_latest, elsewhere])

    assert found["h/zed-latest"] == RowScores(UNKNOWN, UNKNOWN)


def test_a_rows_own_key_and_name_come_before_its_twins() -> None:
    """Fails if a twin's key or name overrides the row's own."""
    latest = _zed("zed-latest", "Zed 1 (latest)", canonical="lab/zed-2")
    plain = _zed("zed-1", "Zed 1", canonical="lab/zed-1")

    found = _score(_zed_data(), [plain, latest])["h/zed-latest"]

    _assert_skill(found.general, 0.0, "measured")
    _assert_skill(found.code, 0.0, "measured")


def test_a_deprecated_row_is_not_a_twin() -> None:
    """Fails if a deprecated row lends its scores to a live row."""
    latest = _zed("zed-latest", "Zed 1 (latest)")
    plain = _zed("zed-1", "Zed 1", canonical="lab/zed-1", status="deprecated")

    found = _score(_zed_data(), [latest, plain])

    assert found["h/zed-latest"] == RowScores(UNKNOWN, UNKNOWN)
    _assert_skill(found["h/zed-1"].code, 4 / 6, "measured")


def test_a_deprecated_row_has_no_twins() -> None:
    """Fails if a deprecated row is scored from a live row's key or name."""
    old = _zed("zed-latest", "Zed 1 (latest)", status="deprecated")
    plain = _zed("zed-1", "Zed 1", canonical="lab/zed-1")

    found = _score(_zed_data(), [old, plain])

    assert found["h/zed-latest"] == RowScores(UNKNOWN, UNKNOWN)


def test_two_epoch_names_that_normalize_alike_match_nothing() -> None:
    """Fails if one of two indistinguishable Epoch names is picked."""
    data = _data(epoch={**EPOCH_SAMPLE, "GPT 6 Sol": 90.0})

    assert _score(data)["openai/gpt-6-sol"].general == UNKNOWN
    assert scores_problems(data, sample_rule()) == [
        "ambiguous Epoch names: GPT 6 Sol, GPT-6 Sol"
    ]


@pytest.mark.parametrize(
    ("target", "general"), [("GPT 6 Sol", 0.0), ("GPT-6 Sol", 0.8)]
)
def test_an_alias_chooses_between_epoch_names_that_normalize_alike(
    target: str, general: float
) -> None:
    """Fails if the target's exact spelling is ignored, or the collision still counts."""
    data = _data(epoch={**EPOCH_SAMPLE, "GPT 6 Sol": 90.0})
    aliases = {**sample_rule().general_aliases, "GPT-6 Sol": target}
    rule = replace(sample_rule(), general_aliases=aliases)

    _assert_skill(
        _score(data, rule=rule)["openai/gpt-6-sol"].general, general, "measured"
    )
    assert scores_problems(data, rule) == []


@pytest.mark.parametrize(
    "alias",
    [{"GPT-6 Sol": "gpt 6 sol"}, {"Something else": "GPT 6 Sol"}],
    ids=["neither spelling", "another model"],
)
def test_an_alias_that_does_not_settle_a_collision_leaves_it_reported(
    alias: dict[str, str],
) -> None:
    """Fails if any alias near the collision silences it, or one name is guessed."""
    data = _data(epoch={**EPOCH_SAMPLE, "GPT 6 Sol": 90.0})
    rule = replace(sample_rule(), general_aliases=alias)

    assert _score(data, rule=rule)["openai/gpt-6-sol"].general == UNKNOWN
    assert scores_problems(data, rule) == [
        "ambiguous Epoch names: GPT 6 Sol, GPT-6 Sol"
    ]


def test_an_alias_target_need_not_be_spelt_exactly() -> None:
    """Fails if only the exact spelling of an unambiguous target is found."""
    rule = replace(sample_rule(), general_aliases={"GPT-5 mini": "gpt 6 sol"})

    found = _score(sample_scores(), rule=rule)["openai/gpt-5-mini"].general

    _assert_skill(found, 0.75, "measured")


def test_local_rows_are_not_scored() -> None:
    """Fails if a local model borrows the scores of its namesake."""
    row = CatalogueEntry(
        host="local:box",
        model_id="sol",
        display_name="GPT-6 Sol",
        canonical="openai/gpt-6-sol",
        is_local=True,
    )

    found = _score(sample_scores(), [row])

    assert found["local:box/sol"] == RowScores(UNKNOWN, UNKNOWN)


def test_a_missing_document_makes_its_skill_unknown() -> None:
    """Fails if a missing document breaks scoring or the other skill."""
    data = sample_scores()

    without_epoch = _score(replace(data, epoch=None))
    without_benchmarks = _score(replace(data, benchmarks=None))

    for row, (_, code) in EXPECTED.items():
        assert without_epoch[row].general == UNKNOWN
        _assert_skill(without_epoch[row].code, *code)
    # Entry names are lost: only catalogue display names reach the Epoch index.
    named = {
        "openai/gpt-6-sol": 0.75,
        "openai/gpt-6-luna": 0.5,
        "anthropic/claude-sonnet-5-6": 1.0,
        "mirror/claude-sonnet-5-6": 1.0,
    }
    for row, found in without_benchmarks.items():
        assert found.code == UNKNOWN
        if row in named:
            _assert_skill(found.general, named[row], "measured")
        else:
            assert found.general == UNKNOWN


def test_the_packaged_rule_is_the_accepted_one() -> None:
    """Fails if the shipped file differs from what the owner accepted."""
    rule = load_rule()

    assert rule.code_metrics == sample_rule().code_metrics
    assert rule.general_aliases == sample_rule().general_aliases


def test_a_rule_file_is_read_in_full(tmp_path: Path) -> None:
    """Fails if a dataset is dropped, or aliases are required."""
    path = tmp_path / "rule.toml"
    path.write_text('[[code.metrics]]\nname = "B"\ndataset = "D"\n', encoding="utf-8")

    rule = load_rule(path)

    assert rule == ScoreRule((MetricId("B", dataset="D"),), {}, str(path))


METRIC = '[[code.metrics]]\nname = "B"\n'


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (None, "Cannot read"),
        ("[code\n", "Cannot read"),
        (METRIC + "[extra]\n", "unknown"),
        ("[general]\nother = 1\n" + METRIC, "unknown"),
        ("[code]\nmean = true\n", "unknown"),
        (METRIC + 'weight = "1"\n', "unknown"),
        ("", "no code metric"),
        ("[code]\nmetrics = []\n", "no code metric"),
        ('[[code.metrics]]\nversion = "1"\n', "without a name"),
        ('[[code.metrics]]\nname = ""\n', "empty or padded"),
        ('[[code.metrics]]\nname = "B "\n', "empty or padded"),
        (METRIC + 'version = ""\n', "empty or padded"),
        (METRIC + 'variant = " x"\n', "empty or padded"),
        (METRIC + '[general.aliases]\n"" = "A"\n', "empty or padded"),
        (METRIC + '[general.aliases]\n"A " = "B"\n', "empty or padded"),
        (METRIC + '[general.aliases]\n"A" = ""\n', "empty or padded"),
        (METRIC + '[general.aliases]\n"A 1" = "B"\n"a-1" = "C"\n', "'A 1' and 'a-1'"),
        (METRIC + "version = 4.1\n", "string"),
        (METRIC + '[general.aliases]\n"A" = 1\n', "string"),
        ('general = "x"\n' + METRIC, "table"),
        ('code = "x"\n', "table"),
        ('[general]\naliases = "x"\n' + METRIC, "table"),
        ('[code]\nmetrics = "x"\n', "array of tables"),
        ('[code]\nmetrics = ["x"]\n', "array of tables"),
    ],
)
def test_a_bad_rule_file_is_an_error(
    tmp_path: Path, text: str | None, reason: str
) -> None:
    """Fails if a bad rule is accepted or the error does not name the file."""
    path = tmp_path / "rule.toml"
    if text is not None:
        path.write_text(text, encoding="utf-8")

    with pytest.raises(ScoreRuleError, match=re.escape(str(path))) as error:
        load_rule(path)

    assert reason in str(error.value)


def _newer(
    metrics: Collection[MetricId] | None = None, **versions: float | None
) -> ScoresData:
    """The full sample plus two Terminal-Bench scores at each given version."""
    document = full_models_json_sample()
    for number, version in enumerate(versions):
        for model in ("a", "b"):
            document[f"lab/{model}{number}"] = _entry(
                "x", tb=1.0, version=version.strip("v").replace("_", ".")
            )
    return _data(document, metrics=metrics)


def test_the_sample_has_no_problems() -> None:
    """Fails if a healthy copy of the data is reported."""
    assert scores_problems(sample_scores(), sample_rule()) == []


def test_missing_documents_are_reported() -> None:
    """Fails if an absent document goes unnoticed or causes other lines."""
    assert scores_problems(ScoresData(), sample_rule()) == [
        "no scores data: Epoch index",
        "no scores data: benchmarks",
    ]


def test_an_alias_to_nowhere_is_reported() -> None:
    """Fails if a renamed Epoch model silently disables an alias."""
    rule = replace(sample_rule(), general_aliases={"A": "Gone 1", "B": "gpt 6 sol"})

    assert scores_problems(sample_scores(), rule) == [
        "alias target not in the Epoch index: Gone 1"
    ]


def test_an_alias_for_no_model_is_reported_when_the_rows_are_given() -> None:
    """Fails if a renamed entry silently disables an alias, or a live one is blamed."""
    aliases = {
        "Mistral Small 3.1 24B": "Mistral Small 3.1",  # an entry
        "embedding-3 SMALL": "GPT-6 Sol",  # a row only
        "Renamed 1": "GPT-6 Sol",
        "模型": "GPT-6 Sol",
    }
    rule = replace(sample_rule(), general_aliases=aliases)
    rows = list(sample_catalogue().entries.values())

    assert scores_problems(sample_scores(), rule) == []
    assert scores_problems(sample_scores(), rule, rows=rows) == [
        "alias matches no model: Renamed 1",
        "alias matches no model: 模型",
    ]


def test_an_alias_is_not_blamed_when_the_entries_are_missing() -> None:
    """Fails if an absent document makes every alias of an entry look dead."""
    data = replace(sample_scores(), benchmarks=None)

    assert scores_problems(data, sample_rule(), rows=[]) == [
        "no scores data: benchmarks"
    ]


def test_a_metric_never_fetched_is_reported() -> None:
    """Fails if a new rule metric is not told apart from one with no scores."""
    rule = replace(sample_rule(), code_metrics=(MetricId("New", "1"),))

    assert scores_problems(sample_scores(), rule) == [
        "rule metric not in the data: New / 1 / no variant; run refresh"
    ]


@pytest.mark.parametrize("version", ["9.9", "2.0"], ids=["no scores", "one score"])
def test_a_metric_with_hardly_any_scores_is_reported(version: str) -> None:
    """Fails if a metric that lost its scores is taken to be usable."""
    document = _with_entries({"lab/one": _entry("x", tb=1.0, version="2.0")})
    metric = MetricId("Terminal-Bench", version, "max effort")
    rule = replace(sample_rule(), code_metrics=(metric,))

    assert scores_problems(_data(document, metrics=[metric]), rule) == [
        f"metric has fewer than 8 scores: Terminal-Bench / {version} / max effort"
    ]


@pytest.mark.parametrize(("models", "reported"), [(7, True), (8, False)])
def test_a_metric_needs_eight_scores(models: int, reported: bool) -> None:
    """Fails if a dying metric is reported late, or the limit is off by one."""
    document = {f"lab/{n}": _entry("x", tb=float(n)) for n in range(models)}
    metric = sample_rule().code_metrics[0]
    rule = replace(sample_rule(), code_metrics=(metric,))

    assert (
        scores_problems(_data(document, metrics=[metric]), rule)
        == ["metric has fewer than 8 scores: Terminal-Bench / 4.1 / max effort"]
        * reported
    )


def test_the_highest_newer_version_is_reported() -> None:
    """Fails if versions compare as text, or a non-numeric version counts."""
    data = _newer(v4_2=None, v4_10=None, **{"5.0-beta": None})

    assert scores_problems(data, sample_rule(), min_models=2) == [
        "newer version available: Terminal-Bench / 4.10 / max effort (2 models)"
    ]


@pytest.mark.parametrize("version", ["4.0", "4.1.0", "3.9"])
def test_a_version_that_is_not_higher_is_not_reported(version: str) -> None:
    """Fails if an older or equal version is called newer."""
    data = _newer(**{version: None})

    assert scores_problems(data, sample_rule(), min_models=2) == []


def test_a_newer_version_needs_enough_models() -> None:
    """Fails if the default threshold of 8 is ignored."""
    assert scores_problems(_newer(v4_2=None), sample_rule()) == []


def test_a_newer_version_of_another_variant_is_not_reported() -> None:
    """Fails if a newer run at another setting counts as a newer metric."""
    document = models_json_sample()
    for key in ("lab/a", "lab/b"):
        document[key] = _entry("x", tb=1.0, version="4.2", variant="high effort")

    assert scores_problems(_data(document), sample_rule(), min_models=2) == []


def test_a_rule_metric_without_a_version_has_no_newer_one() -> None:
    """Fails if an unversioned rule metric crashes or counts any version as newer."""
    rule = replace(
        sample_rule(),
        code_metrics=(MetricId("Terminal-Bench", None, "max effort"),),
    )

    data = _newer(rule.code_metrics, v4_2=None)
    problems = scores_problems(data, rule, min_models=2)

    assert problems == [
        "metric has fewer than 2 scores: Terminal-Bench / no version / max effort"
    ]


@pytest.mark.parametrize(
    "aliases", [{}, {"！": "GPT-6 Sol"}], ids=["no alias", "empty alias key"]
)
def test_a_name_that_normalizes_to_nothing_matches_nothing(
    aliases: dict[str, str],
) -> None:
    """Fails if unrelated non-Latin names all match through the empty string."""
    data = _data(
        _with_entries({"lab/x": _entry("混元")}),
        {**EPOCH_SAMPLE, "模型": 90.0},
    )
    rows = [
        _zed("display", "混元"),
        _zed("entry", "Zed 9", canonical="lab/x"),
        _zed("sol", "GPT-6 Sol"),
    ]
    rule = replace(sample_rule(), general_aliases=aliases)

    found = _score(data, rows, rule)

    assert found["h/display"].general == UNKNOWN
    assert found["h/entry"].general == UNKNOWN
    # The unmatchable Epoch model still counts: 4 of the other 5 are below Sol.
    _assert_skill(found["h/sol"].general, 0.8, "measured")


def test_names_that_normalize_to_nothing_are_not_called_ambiguous() -> None:
    """Fails if two unrelated non-Latin Epoch names are reported as a collision."""
    data = _data(epoch={**EPOCH_SAMPLE, "模型": 90.0, "工具": 80.0})

    assert scores_problems(data, sample_rule()) == []


def test_twin_names_survive_a_missing_benchmarks_document() -> None:
    """Fails if twins, which come from the catalogue, are lost with the benchmarks."""
    latest = _zed("zed-latest", "Zed 1 (latest)")
    plain = _zed("zed-1", "Zed 1", canonical="lab/zed-1")

    found = _score(replace(_zed_data(), benchmarks=None), [latest, plain])

    # 130 has four of the six other Epoch values below it.
    _assert_skill(found["h/zed-latest"].general, 4 / 6, "measured")
    assert found["h/zed-latest"].code == UNKNOWN
    assert found["h/zed-1"].code == UNKNOWN
