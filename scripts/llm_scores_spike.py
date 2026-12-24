"""Trial run: which open benchmark data can score the current chat models?

Reads three files that are already downloaded (it never uses the network):

    api.json            https://models.dev/api.json
    models.json         https://models.dev/models.json
    benchmark_data.zip  https://epoch.ai/data/benchmark_data.zip

``--data-dir DIR`` prints the generated sections of the report as Markdown.
``--data-dir DIR --check REPORT`` instead checks that REPORT contains each of
them verbatim. The rule under test is the block of constants below.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# A metric is one benchmark name + version + variant + dataset (the task set).
# An entry that names no dataset is not pooled with one that does.
Metric = tuple[str, str | None, str | None, str | None]
Scores = dict[str, float]
Skill = tuple[float | None, str]

# --- The rule under test ----------------------------------------------------
# general_skill: percentile in Epoch's capability index.
# code_skill: mean percentile over those of these metrics that score the model.
CODE_RULE: tuple[Metric, ...] = (
    ("Terminal-Bench", "4.1", "max effort", None),
    ("SWE-Bench Pro", None, None, None),
    ("DeepSWE", "1.1", None, None),
)
# Shown beside it: percentile in the first of these that scores the model.
NARROW_CODE_RULE: tuple[Metric, ...] = (
    ("Terminal-Bench", "4.1", "max effort", None),
    ("DeepSWE", "1.1", None, None),
)
# ----------------------------------------------------------------------------

HOSTS = ("openai", "anthropic", "mistral")
ECI_CSV = "epoch_capabilities_index/eci_scores.csv"
ECI_ORGANIZATIONS = {
    "OpenAI": "openai",
    "Anthropic": "anthropic",
    "Mistral AI": "mistral",
}
# Terms of these sites do not allow their data to be redistributed.
EXCLUDED_SOURCES = ("artificialanalysis.ai", "openrouter.ai")
# A metric is a coding candidate when it covers this many host chat rows.
MIN_HOST_ROWS = 8
# models.dev benchmark names that measure programming or terminal work.
CODING_BENCHMARKS = frozenset(
    {
        "Aider Polyglot",
        "CursorBench",
        "DeepSWE",
        "FrontierCode",
        "FrontierSWE",
        "LiveCodeBench",
        "NL2Repo",
        "ProgramBench",
        "SWE-Atlas Codebase QnA",
        "SWE-Atlas Refactoring",
        "SWE-Atlas Test Writing",
        "SWE-Bench Multilingual",
        "SWE-Bench Pro",
        "SWE-Bench Verified",
        "SciCode",
        "Terminal-Bench",
    }
)
# Hand-picked for the sanity check only: (lab, flagship, smallest current).
TIER_PAIRS = (
    ("OpenAI", "openai/gpt-6.3-astra", "openai/gpt-6-luna"),
    ("Anthropic", "anthropic/claude-fable-5-2", "anthropic/claude-haiku-5-5"),
    ("Mistral", "mistral/mistral-large-4", "mistral/ministral-3b-latest"),
)
SECTIONS = ("## Coverage", "## Ranking", "## Unmatched models")


@dataclass(frozen=True)
class Model:
    """One model, as a host row or as a models.dev per-lab entry."""

    ref: str  # "host/id" for a host row, "lab/model" for a per-lab entry
    host: str
    names: tuple[str, ...]  # display names to try, best first
    entries: tuple[str, ...]  # its keys in models.json, own key first
    canonical: str | None  # canonical_model_id, when the host row has one
    lab: str | None
    family: str | None
    released: str


@dataclass
class Data:
    """Everything the tables are computed from."""

    rows: list[Model]  # the hosts' current chat models
    pool: list[Model]  # models a score may be inherited from
    eci: dict[str, tuple[float, str, str, str]]  # name -> score, name, org, date
    metrics: dict[Metric, Scores]  # metric -> models.json key -> raw score
    excluded: int
    benchmark_entries: int


def normalize(name: str) -> str:
    """Return a name in lower case with only its letters and digits."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def metric_label(metric: Metric) -> str:
    """Return a metric as readable text."""
    name, version, variant, dataset = metric
    label = f"{name} / {version or 'no version'} / {variant or 'no variant'}"
    return f"{label} / task set: {dataset}" if dataset else label


def is_chat(row: dict[str, Any]) -> bool:
    """Return whether a host row is a current model that writes text."""
    return (
        row.get("type", "chat") == "chat"
        and "text" in row["modalities"]["output"]
        and row.get("status") != "deprecated"
    )


def is_excluded(source: str) -> bool:
    """Return whether a source URL is on a site whose data we may not use."""
    host = urlparse(source).hostname or ""
    return any(host == d or host.endswith("." + d) for d in EXCLUDED_SOURCES)


def family_labs(api: dict[str, Any]) -> dict[str, str]:
    """Map each family to its lab, where every canonical id agrees on one."""
    labs: dict[str, set[str]] = defaultdict(set)
    for host in api.values():
        for row in host["models"].values():
            if row.get("canonical_model_id") and row.get("family"):
                labs[row["family"]].add(row["canonical_model_id"].split("/")[0])
    return {family: min(found) for family, found in labs.items() if len(found) == 1}


def entry_key(host: str, row: dict[str, Any]) -> str:
    """Return the models.json key a host row should have."""
    return row.get("canonical_model_id") or f"{host}/{row['id']}"


def load(data_dir: Path) -> Data:
    """Read the three downloads and join host rows to per-lab entries."""
    api = json.loads((data_dir / "api.json").read_text(encoding="utf-8"))
    entries = json.loads((data_dir / "models.json").read_text(encoding="utf-8"))
    labs = family_labs(api)

    metrics: dict[Metric, Scores] = defaultdict(dict)
    excluded = total = 0
    for key, entry in entries.items():
        for item in entry.get("benchmarks") or []:
            total += 1
            if is_excluded(item["source"]):
                excluded += 1
                continue
            metric = (
                item["name"],
                item.get("version"),
                item.get("variant"),
                item.get("dataset"),
            )
            # Several runs of one metric (other harnesses): keep the best.
            best = metrics[metric].get(key, float("-inf"))
            metrics[metric][key] = max(best, float(item["score"]))

    rows = []
    for host in HOSTS:
        chat = [row for row in api[host]["models"].values() if is_chat(row)]
        by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in chat:
            by_name[row["name"].removesuffix(" (latest)")].append(row)
        for row in chat:
            # "X (latest)" is X only when this host also lists a plain "X".
            plain = row["name"].removesuffix(" (latest)")
            twins = by_name[plain]
            if not any(twin["name"] == plain for twin in twins):
                twins = [row]
            keys = [entry_key(host, r) for r in [row, *twins]]
            found = tuple(dict.fromkeys(key for key in keys if key in entries))
            names = [row["name"], *(entries[key]["name"] for key in found)]
            names += [twin["name"] for twin in twins]
            lab = found[0].split("/")[0] if found else None
            rows.append(
                Model(
                    ref=f"{host}/{row['id']}",
                    host=host,
                    names=tuple(names),
                    entries=found,
                    canonical=row.get("canonical_model_id"),
                    lab=lab or labs.get(row.get("family") or ""),
                    family=row.get("family"),
                    released=row["release_date"],
                )
            )
    pool = [
        Model(
            ref=key,
            host="",
            names=(entry["name"],),
            entries=(key,),
            canonical=key,
            lab=key.split("/")[0],
            family=entry.get("family"),
            released=entry["release_date"],
        )
        for key, entry in entries.items()
        if entry.get("release_date")
    ]

    eci: dict[str, tuple[float, str, str, str]] = {}
    with zipfile.ZipFile(data_dir / "benchmark_data.zip") as archive:
        with archive.open(ECI_CSV) as raw:
            for line in csv.DictReader(io.TextIOWrapper(raw, "utf-8")):
                name = normalize(line["Display name"])
                if name in eci:
                    raise ValueError(f"two Epoch models normalize to {name!r}")
                eci[name] = (
                    float(line["eci"]),
                    line["Display name"],
                    # A joint model lists several; the first is the lab.
                    line["Organization"].split(",")[0],
                    line["date"],
                )
    return Data(rows, pool, eci, dict(metrics), excluded, total)


def percentiles(scores: Scores) -> Scores:
    """Rank scores from 0 (lowest) to 1 (highest); ties share the mean rank."""
    values = list(scores.values())
    if len(values) < 2:
        return {}
    ranks = {}
    for key, value in scores.items():
        below = sum(other < value for other in values)
        tied = sum(other == value for other in values) - 1
        ranks[key] = (below + tied / 2) / (len(values) - 1)
    return ranks


def eci_name(data: Data, model: Model) -> str | None:
    """Return the normalized Epoch name that a model matches, if any."""
    return next((n for n in map(normalize, model.names) if n in data.eci), None)


def general_measured(data: Data) -> Scores:
    """Return the measured general skill of host rows and pool models."""
    ranks = percentiles({name: record[0] for name, record in data.eci.items()})
    found = {}
    for model in data.pool + data.rows:
        name = eci_name(data, model)
        if name:
            found[model.ref] = ranks[name]
    return found


def score_of(scores: Scores, model: Model) -> float | None:
    """Return a model's value in a metric, by its first key that has one."""
    return next((scores[key] for key in model.entries if key in scores), None)


def code_measured(data: Data, rule: tuple[Metric, ...], *, mean: bool) -> Scores:
    """Return measured coding skill: first metric with a score, or the mean."""
    ranks = [percentiles(data.metrics[metric]) for metric in rule]
    found = {}
    for model in data.pool + data.rows:
        scored = [score_of(rank, model) for rank in ranks]
        values = [value for value in scored if value is not None]
        if values:
            found[model.ref] = sum(values) / len(values) if mean else values[0]
    return found


def with_inheritance(data: Data, measured: Scores) -> dict[str, Skill]:
    """Give each host row its measured, inherited or unknown skill."""
    result: dict[str, Skill] = {}
    for row in data.rows:
        if row.ref in measured:
            result[row.ref] = (measured[row.ref], "measured")
            continue
        parents = [
            model
            for model in data.pool
            if model.ref in measured
            and row.lab
            and row.family
            and (model.lab, model.family) == (row.lab, row.family)
            and model.released < row.released
        ]
        if parents:
            parent = max(parents, key=lambda model: (model.released, model.ref))
            result[row.ref] = (measured[parent.ref], f"inherited:{parent.ref}")
        else:
            result[row.ref] = (None, "none")
    return result


def table(header: list[str], rows: list[list[str]]) -> str:
    """Return a Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def show(value: float | None) -> str:
    """Return a skill as text."""
    return "unknown" if value is None else f"{value:.3f}"


def host_rows_covered(data: Data, metric: Metric) -> int:
    """Count the host chat rows a metric scores."""
    return sum(score_of(data.metrics[metric], row) is not None for row in data.rows)


def coding_candidates(data: Data) -> list[Metric]:
    """Return coding metrics that cover enough host rows, widest first."""
    wide = [
        metric
        for metric in data.metrics
        if metric[0] in CODING_BENCHMARKS
        and host_rows_covered(data, metric) >= MIN_HOST_ROWS
    ]
    return sorted(wide, key=lambda m: (-host_rows_covered(data, m), metric_label(m)))


def newest_versions(metrics: list[Metric]) -> tuple[Metric, ...]:
    """Keep only the newest version of each benchmark, so none is pooled."""
    newest: dict[str, str] = {}
    for name, version, *_ in metrics:
        newest[name] = max(newest.get(name, ""), version or "")
    return tuple(m for m in metrics if (m[1] or "") == newest[m[0]])


def coverage_section(data: Data) -> str:
    """Return the coverage tables."""
    general = general_measured(data)
    any_coding: set[str] = set()
    for metric, scores in data.metrics.items():
        if metric[0] in CODING_BENCHMARKS:
            any_coding |= scores.keys()
    rule = code_measured(data, CODE_RULE, mean=True)

    by_host = []
    for host in HOSTS:
        rows = [row for row in data.rows if row.host == host]
        epoch = sum(row.ref in general for row in rows)
        exact = sum(row.canonical in any_coding for row in rows)
        either = sum(not any_coding.isdisjoint(row.entries) for row in rows)
        ruled = sum(row.ref in rule for row in rows)
        for source, with_general, with_code in (
            ("Epoch capability index", str(epoch), "0"),
            ("models.dev, `canonical_model_id` only", "not used", str(exact)),
            ("models.dev, plus exact `host/id`", "not used", str(either)),
            ("the proposed rule, measured only", str(epoch), str(ruled)),
        ):
            by_host.append([host, source, str(len(rows)), with_general, with_code])

    candidates = coding_candidates(data)
    mixed = newest_versions(candidates)
    options: list[tuple[str, Scores]] = [("general: Epoch capability index", general)]
    options += [
        (f"code: {metric_label(m)}", code_measured(data, (m,), mean=False))
        for m in candidates
    ]
    options.append(
        (
            "code: mean of " + "; ".join(map(metric_label, mixed)),
            code_measured(data, mixed, mean=True),
        )
    )
    options.append(
        (
            "code: first of " + "; ".join(map(metric_label, CODE_RULE)),
            code_measured(data, CODE_RULE, mean=False),
        )
    )
    options.append(
        (
            "code: first of " + "; ".join(map(metric_label, NARROW_CODE_RULE)),
            code_measured(data, NARROW_CODE_RULE, mean=False),
        )
    )
    compared = []
    for label, measured in options:
        skills = with_inheritance(data, measured)
        provenance = [skill[1] for skill in skills.values()]
        cells = [label, str(provenance.count("measured"))]
        cells.append(str(sum(p.startswith("inherited") for p in provenance)))
        cells.append(str(provenance.count("none")))
        for _, flagship, smallest in TIER_PAIRS:
            top, low = skills[flagship][0], skills[smallest][0]
            if top is None or low is None:
                verdict = "undetermined"
            else:
                verdict = "yes" if top > low else "NO"
            cells.append(f"{verdict} ({show(top)} / {show(low)})")
        compared.append(cells)

    wide = sorted(
        (m for m in data.metrics if host_rows_covered(data, m) >= 5),
        key=lambda m: (-host_rows_covered(data, m), metric_label(m)),
    )
    per_metric = [
        [
            metric_label(m),
            "coding" if m[0] in CODING_BENCHMARKS else "other",
            str(host_rows_covered(data, m)),
            str(len(data.metrics[m])),
        ]
        for m in wide
    ]
    pairs = "; ".join(f"{lab}: `{a}` / `{b}`" for lab, a, b in TIER_PAIRS)
    return "\n\n".join(
        [
            "## Coverage",
            f"{len(data.rows)} current chat models on the three hosts (host rows, "
            "so an alias counts separately). For models.dev, a coding score means "
            "any metric of a coding benchmark. Scores here are measured, not "
            "inherited.",
            table(
                ["host", "source", "chat models", "general score", "coding score"],
                by_host,
            ),
            f"models.dev holds {data.benchmark_entries} benchmark entries; "
            f"{data.excluded} were excluded because their source is on "
            + " or ".join(EXCLUDED_SOURCES)
            + ".",
            "Metrics (benchmark / version / variant, and task set if named) that score five or more of the "
            "host rows:",
            table(["metric", "kind", "host rows", "all models"], per_metric),
            "Rules compared. The last three columns ask whether the flagship ranks "
            f"above the smallest current model ({pairs}).",
            table(
                ["rule", "measured", "inherited", "unknown"]
                + [f"{lab}: flagship above smallest" for lab, _, _ in TIER_PAIRS],
                compared,
            ),
        ]
    )


def ranking_section(data: Data) -> str:
    """Return every current chat model with both skills and provenance."""
    general = with_inheritance(data, general_measured(data))
    code = with_inheritance(data, code_measured(data, CODE_RULE, mean=True))
    narrow = with_inheritance(data, code_measured(data, NARROW_CODE_RULE, mean=False))
    models = {model.ref: model for model in data.pool + data.rows}

    def order(row: Model) -> tuple[float, float, str]:
        values = (general[row.ref][0], code[row.ref][0])
        first, second = (1.0 if v is None else -v for v in values)
        return first, second, row.ref

    lines = []
    for row in sorted(data.rows, key=order):
        source = code[row.ref][1]
        scored = models[source.removeprefix("inherited:")] if ":" in source else row
        used = [
            m[0] for m in CODE_RULE if score_of(data.metrics[m], scored) is not None
        ]
        value, narrow_source = narrow[row.ref]
        mark = " (inherited)" if narrow_source.startswith("inherited") else ""
        lines.append(
            [
                f"`{row.ref}`",
                row.released,
                show(general[row.ref][0]),
                general[row.ref][1],
                show(code[row.ref][0]),
                source,
                ", ".join(used),
                show(value) + mark,
            ]
        )
    return "\n\n".join(
        [
            "## Ranking",
            "Sorted by `general_skill`, then `code_skill`; unknown last. The last "
            "column is not part of the proposal: it is the coding skill under the "
            "narrower rule (first of "
            + "; ".join(map(metric_label, NARROW_CODE_RULE))
            + ").",
            table(
                [
                    "model",
                    "released",
                    "general_skill",
                    "general provenance",
                    "code_skill",
                    "code provenance",
                    "code benchmarks",
                    "narrower code rule",
                ],
                lines,
            ),
        ]
    )


def unmatched_section(data: Data) -> str:
    """Return the host rows with no measured score, and unused Epoch names."""
    general = general_measured(data)
    code = code_measured(data, CODE_RULE, mean=True)
    used = {eci_name(data, row) for row in data.rows}
    oldest = min(row.released for row in data.rows)
    epoch_only = [
        [record[1], ECI_ORGANIZATIONS[record[2]], record[3], f"{record[0]:.2f}"]
        for name, record in sorted(data.eci.items(), key=lambda i: -i[1][0])
        if name not in used and record[2] in ECI_ORGANIZATIONS and record[3] >= oldest
    ]

    def names_near(row: Model) -> str:
        wanted = normalize(row.names[0].removesuffix(" (latest)"))
        near = [
            record[1]
            for name, record in data.eci.items()
            if ECI_ORGANIZATIONS.get(record[2]) == row.lab and name.startswith(wanted)
        ]
        return ", ".join(sorted(near)) or "none"

    no_general = [
        [f"`{row.ref}`", row.names[0], names_near(row)]
        for row in data.rows
        if row.ref not in general
    ]
    no_code = [
        [f"`{row.ref}`", "yes" if row.entries else "no"]
        for row in data.rows
        if row.ref not in code
    ]
    return "\n\n".join(
        [
            "## Unmatched models",
            f"{len(no_general)} host rows match no name in Epoch's index. The last "
            "column lists same-lab Epoch names that begin with the row's name; they "
            "are leads and were not used.",
            table(["model", "display name", "similar Epoch names"], no_general),
            f"{len(no_code)} host rows have no measured coding score. The last column "
            "says whether models.dev has a per-lab entry for the row at all.",
            table(["model", "per-lab entry"], no_code),
            f"Epoch models of the three labs, dated {oldest} or later, that no host "
            "row matched:",
            table(["Epoch name", "lab", "date", "index"], epoch_only),
        ]
    )


def main() -> int:
    """Print the generated sections, or check a report against them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--check", type=Path, metavar="REPORT")
    args = parser.parse_args()

    data = load(args.data_dir)
    sections = [coverage_section(data), ranking_section(data), unmatched_section(data)]
    if args.check is None:
        print("\n\n".join(sections))
        return 0
    report = args.check.read_text(encoding="utf-8")
    differing = [
        heading
        for heading, text in zip(SECTIONS, sections, strict=True)
        if text + "\n" not in report
    ]
    if differing:
        print("report differs: " + ", ".join(differing))
        return 1
    print("report matches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
