"""Giving each catalogue row a general and a coding skill, with provenance.

A skill is a percentile from 0 (lowest) to 1 (highest). The general skill ranks
Epoch's capability index; the coding skill ranks the benchmark metrics that a
hand-maintained rule file names. A row without a score of its own inherits that
of the newest earlier scored model of its lab and family; of several released on
one day, that of the lowest. A model that nothing scores has no skill: ``None``,
which is not the same as ``0.0``.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from .catalogue import CatalogueEntry
from .scores_data import MIN_METRIC_MODELS, LabEntry, MetricId, ScoresData

RULE_PATH: Final = Path(__file__).parent / "data" / "scores_rule.toml"

_LATEST: Final = " (latest)"
_METRIC_KEYS: Final = ("name", "version", "variant", "dataset")
_DOTTED: Final = re.compile(r"[0-9]+(\.[0-9]+)*")
_FULL_DATE: Final = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class ScoreRuleError(ValueError):
    """The scoring rule file cannot be used."""


@dataclass(frozen=True)
class ScoreRule:
    """How skills are read from the scores data.

    Attributes:
        code_metrics: Coding metrics in order; the first that scores a model
            wins.
        general_aliases: A models.dev or host display name to the Epoch display
            name of the same model. Names are compared as ``normalize_name``
            gives them, but a target spelt exactly as Epoch does is that name,
            so an alias can choose between two that normalize alike.
        source: The file the rule came from.
    """

    code_metrics: tuple[MetricId, ...]
    general_aliases: Mapping[str, str]
    source: str


@dataclass(frozen=True)
class Skill:
    """One skill of a model and where it came from.

    Attributes:
        value: The percentile, or ``None`` when unknown.
        source: ``"measured"``, ``"inherited:<lab/model>"`` or ``"none"``.
        metric: For a known coding skill, the label of the benchmark metric that
            scored the model, or the model it is inherited from.
    """

    value: float | None
    source: str
    metric: str | None = None


@dataclass(frozen=True)
class RowScores:
    """The skills of one catalogue row.

    Attributes:
        general: General skill.
        code: Coding skill.
    """

    general: Skill
    code: Skill


UNKNOWN: Final = Skill(None, "none")

# A measured value and, for a coding skill, the label of the metric it is from.
type _Measured = tuple[float, str | None]


def _table(
    value: object, keys: tuple[str, ...] | None, where: str, source: str
) -> dict[str, Any]:
    """Check that ``value`` is a table with no key outside ``keys``."""
    if not isinstance(value, dict):
        raise ScoreRuleError(f"{where} in the rule file {source} must be a table")
    unknown = [] if keys is None else sorted(set(value) - set(keys))
    if unknown:
        raise ScoreRuleError(f"{where} in the rule file {source} has unknown {unknown}")
    return value


def _string(value: object, where: str, source: str) -> str:
    """Check that ``value`` is a string that is neither empty nor padded."""
    if not isinstance(value, str):
        raise ScoreRuleError(f"{where} in the rule file {source} must be a string")
    if not value or value != value.strip():
        raise ScoreRuleError(
            f"{where} in the rule file {source} is empty or padded: {value!r}"
        )
    return value


def _metric(value: object, source: str) -> MetricId:
    """Read one ``[[code.metrics]]`` table."""
    table = _table(value, _METRIC_KEYS, "A code metric", source)
    if "name" not in table:
        raise ScoreRuleError(f"A code metric without a name in the rule file {source}")
    fields = {
        key: _string(item, f"A code metric's {key}", source)
        for key, item in table.items()
    }
    return MetricId(**fields)


def load_rule(path: Path | None = None) -> ScoreRule:
    """Read a scoring rule file.

    Args:
        path: The file to read. Defaults to the packaged one.

    Returns:
        The rule.

    Raises:
        ScoreRuleError: The file is unreadable or malformed, has an unknown
            table or key, a value of the wrong type, no code metric, a metric
            without a name, an empty or padded string, or two aliases whose
            names normalize alike.
    """
    path = RULE_PATH if path is None else path
    source = str(path)
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, ValueError) as error:
        raise ScoreRuleError(f"Cannot read the rule file {source}: {error}") from error

    _table(data, ("general", "code"), "The top level", source)
    general = _table(data.get("general", {}), ("aliases",), "[general]", source)
    code = _table(data.get("code", {}), ("metrics",), "[code]", source)
    aliases = _table(general.get("aliases", {}), None, "[general.aliases]", source)
    metrics = code.get("metrics", [])
    if not isinstance(metrics, list) or not all(isinstance(m, dict) for m in metrics):
        raise ScoreRuleError(
            f"code.metrics in the rule file {source} must be an array of tables"
        )
    if not metrics:
        raise ScoreRuleError(f"There is no code metric in the rule file {source}")
    general_aliases: dict[str, str] = {}
    spelling: dict[str, str] = {}
    for name, target in aliases.items():
        general_aliases[_string(name, "An alias", source)] = _string(
            target, "An alias target", source
        )
        other = spelling.setdefault(normalize_name(name), name)
        if other != name:
            raise ScoreRuleError(
                f"Two aliases in the rule file {source} stand for the same name: "
                f"{other!r} and {name!r}"
            )
    return ScoreRule(
        code_metrics=tuple(_metric(item, source) for item in metrics),
        general_aliases=general_aliases,
        source=source,
    )


def normalize_name(name: str) -> str:
    """Return a name in lower case with only its letters and digits.

    Args:
        name: A model's display name.

    Returns:
        The name as compared between sources.
    """
    return re.sub(r"[^a-z0-9]", "", name.lower())


def percentiles(scores: Mapping[str, float]) -> dict[str, float]:
    """Rank scores from 0 (lowest) to 1 (highest); ties share the mean rank.

    Args:
        scores: Score by name or key.

    Returns:
        Rank by name or key; empty when there are fewer than two scores.
    """
    values = list(scores.values())
    if len(values) < 2:
        return {}
    ranks = {}
    for key, value in scores.items():
        below = sum(other < value for other in values)
        tied = sum(other == value for other in values) - 1
        ranks[key] = (below + tied / 2) / (len(values) - 1)
    return ranks


@dataclass(frozen=True)
class _Model:
    """What a row or a pool entry can be scored by.

    Attributes:
        keys: models.dev entry keys, the preferred first.
        names: Display names, the preferred first.
    """

    keys: tuple[str, ...] = ()
    names: tuple[str, ...] = ()


def _by_normalized_name(names: Iterable[str]) -> dict[str, list[str]]:
    """Group display names that normalize alike.

    A name that normalizes to nothing is in no group: it cannot be compared.
    """
    groups: dict[str, list[str]] = {}
    for name in names:
        if normalized := normalize_name(name):
            groups.setdefault(normalized, []).append(name)
    return groups


def _general_measure(
    data: ScoresData, rule: ScoreRule
) -> Callable[[_Model], _Measured | None]:
    """Build the function that gives a model its measured general skill."""
    scores = {} if data.epoch is None else data.epoch.scores
    ranks = percentiles(scores)
    index = {
        normalized: ranks[names[0]]
        for normalized, names in _by_normalized_name(ranks).items()
        if len(names) == 1
    }
    aliases = {
        normalize_name(name): target for name, target in rule.general_aliases.items()
    }

    def measure(model: _Model) -> _Measured | None:
        # An empty name is dropped before the aliases, so that no alias applies.
        for name in filter(None, map(normalize_name, model.names)):
            if name in aliases:
                target = aliases[name]
                if target in ranks:
                    return ranks[target], None
                name = normalize_name(target)
            if name in index:
                return index[name], None
        return None

    return measure


def _code_measure(
    data: ScoresData, rule: ScoreRule
) -> Callable[[_Model], _Measured | None]:
    """Build the function that gives a model its measured coding skill."""
    metrics = {} if data.benchmarks is None else data.benchmarks.metrics
    ranked = [
        (percentiles(metrics.get(metric, {})), metric.label)
        for metric in rule.code_metrics
    ]

    def measure(model: _Model) -> _Measured | None:
        for ranks, label in ranked:
            for key in model.keys:
                if key in ranks:
                    return ranks[key], label
        return None

    return measure


def _row_models(
    rows: Iterable[CatalogueEntry], entries: Mapping[str, LabEntry]
) -> dict[str, _Model]:
    """Find the keys and names of each remote row, its twins' included.

    A host's rows named ``X`` and ``X (latest)`` are one model, so each can be
    scored by the other. A deprecated row takes no part in this.
    """
    remote = [row for row in rows if not row.is_local]
    groups: dict[tuple[str, str], list[CatalogueEntry]] = {}
    for row in remote:
        if not row.is_deprecated:
            plain = row.display_name.removesuffix(_LATEST)
            groups.setdefault((row.host, plain), []).append(row)

    models = {}
    for row in remote:
        plain = row.display_name.removesuffix(_LATEST)
        twins = [] if row.is_deprecated else groups[row.host, plain]
        # Without a row of exactly the plain name, "(latest)" rows stay apart.
        if not any(twin.display_name == plain for twin in twins):
            twins = []
        keys = tuple(
            dict.fromkeys(
                key
                for key in (twin.canonical or twin.name for twin in [row, *twins])
                if key in entries
            )
        )
        names = (
            row.display_name,
            *(entries[key].name for key in keys),
            *(twin.display_name for twin in twins),
        )
        models[row.name] = _Model(keys, names)
    return models


def _day(released: str | None) -> str | None:
    """Return a release date if it names a day; a month can't be compared with one."""
    return released if released and _FULL_DATE.fullmatch(released) else None


def _skill(
    row: CatalogueEntry,
    model: _Model,
    measure: Callable[[_Model], _Measured | None],
    parents: Iterable[tuple[LabEntry, _Measured]],
) -> Skill:
    """Give a row its measured, inherited or unknown skill.

    Args:
        row: The row.
        model: What the row can be scored by.
        measure: Gives a model its measured value of this skill.
        parents: The pool entries with a measured value, and that value.

    Returns:
        The skill.
    """
    measured = measure(model)
    if measured is not None:
        value, metric = measured
        return Skill(value, "measured", metric)
    released = _day(row.release_date)
    if not (row.lab and row.family and released):
        return UNKNOWN
    earlier = [
        (day, entry.key, inherited)
        for entry, inherited in parents
        if (entry.lab, entry.family) == (row.lab, row.family)
        and (day := _day(entry.release_date))
        and day < released
    ]
    if not earlier:
        return UNKNOWN
    # Nothing says which of several models of one day is meant, so the lowest
    # score is taken. The key only decides which of two equal ones is named.
    _, key, (value, metric) = max(
        earlier, key=lambda parent: (parent[0], -parent[2][0], parent[1])
    )
    return Skill(value, f"inherited:{key}", metric)


def score_rows(
    rows: Iterable[CatalogueEntry], data: ScoresData, rule: ScoreRule | None
) -> dict[str, RowScores]:
    """Give each catalogue row its general and coding skill.

    Args:
        rows: The catalogue rows. Local rows are never scored.
        data: The scores documents; a missing one leaves unknown every skill it
            would have given.
        rule: How to read them; ``None`` if the rule file is unusable, which
            leaves every skill unknown.

    Returns:
        The skills by row name, one per row.
    """
    rows = list(rows)
    if rule is None:
        return {row.name: RowScores(UNKNOWN, UNKNOWN) for row in rows}
    entries = {} if data.benchmarks is None else data.benchmarks.entries
    models = _row_models(rows, entries)
    measures = (_general_measure(data, rule), _code_measure(data, rule))
    pool = [(entry, _Model((key,), (entry.name,))) for key, entry in entries.items()]
    parents = [
        [
            (entry, value)
            for entry, model in pool
            if (value := measure(model)) is not None
        ]
        for measure in measures
    ]

    scores = {}
    for row in rows:
        if row.is_local:
            scores[row.name] = RowScores(UNKNOWN, UNKNOWN)
            continue
        general, code = (
            _skill(row, models[row.name], measure, scored)
            for measure, scored in zip(measures, parents, strict=True)
        )
        scores[row.name] = RowScores(general, code)
    return scores


def _version(text: str | None) -> tuple[int, ...] | None:
    """Read a dotted-integer version, or ``None`` if it is not one."""
    if text is None or not _DOTTED.fullmatch(text):
        return None
    parts = [int(part) for part in text.split(".")]
    while parts and not parts[-1]:  # 4.1.0 is 4.1
        parts.pop()
    return tuple(parts)


def _newer_version(
    metric: MetricId,
    counts: Mapping[MetricId, int],
    min_models: int,
) -> str | None:
    """Describe the highest well-covered version above a rule metric's."""
    current = _version(metric.version)
    if current is None:
        return None
    newer = [
        (version, other.label, count)
        for other, count in counts.items()
        if (other.name, other.variant, other.dataset)
        == (metric.name, metric.variant, metric.dataset)
        and (version := _version(other.version)) is not None
        and version > current
        and count >= min_models
    ]
    if not newer:
        return None
    _, label, count = max(newer)
    return f"newer version available: {label} ({count} models)"


def _ambiguous_names(
    names: Mapping[str, list[str]], aliases: Mapping[str, str]
) -> list[str]:
    """Report the Epoch names that normalize alike and that no alias tells apart.

    Args:
        names: Epoch's names, grouped by their normalized form.
        aliases: The aliases of the rule.

    Returns:
        One line per group, sorted.
    """
    chosen = {normalize_name(name): target for name, target in aliases.items()}
    return sorted(
        f"ambiguous Epoch names: {', '.join(sorted(group))}"
        for normalized, group in names.items()
        if len(group) > 1 and chosen.get(normalized) not in group
    )


def scores_problems(
    data: ScoresData,
    rule: ScoreRule,
    *,
    rows: Iterable[CatalogueEntry] | None = None,
    min_models: int = MIN_METRIC_MODELS,
) -> list[str]:
    """Say what keeps the rule from reading the data as it was meant to.

    Args:
        data: The scores documents.
        rule: The scoring rule.
        rows: Every chat row of the catalogue. When given, an alias for a name
            that no benchmark entry and none of these rows has is reported too.
        min_models: How many models a rule metric must score not to be
            reported, and a newer version of one must score to be reported.

    Returns:
        One line per problem; empty when there is none.
    """
    problems = []
    if data.epoch is None:
        problems.append("no scores data: Epoch index")
    if data.benchmarks is None:
        problems.append("no scores data: benchmarks")
    if data.epoch is not None:
        names = _by_normalized_name(data.epoch.scores)
        problems += _ambiguous_names(names, rule.general_aliases)
        problems += [
            f"alias target not in the Epoch index: {target}"
            for target in dict.fromkeys(rule.general_aliases.values())
            if target not in data.epoch.scores and normalize_name(target) not in names
        ]
    if data.benchmarks is not None:
        if rows is not None:
            models = _by_normalized_name(
                [entry.name for entry in data.benchmarks.entries.values()]
                + [row.display_name for row in rows]
            )
            problems += [
                f"alias matches no model: {name}"
                for name in rule.general_aliases
                if normalize_name(name) not in models
            ]
        metrics = data.benchmarks.metrics
        problems += [
            f"rule metric not in the data: {metric.label}; run refresh"
            for metric in rule.code_metrics
            if metric not in metrics
        ]
        problems += [
            f"metric has fewer than {min_models} scores: {metric.label}"
            for metric in rule.code_metrics
            if metric in metrics and len(metrics[metric]) < min_models
        ]
        counts = {metric: len(scores) for metric, scores in metrics.items()}
        counts.update(data.benchmarks.counts)
        problems += [
            line
            for metric in rule.code_metrics
            if (line := _newer_version(metric, counts, min_models)) is not None
        ]
    return problems
