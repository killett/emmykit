"""The command line: ``python -m emmykit.llm``.

``refresh`` updates the cached catalogue and scores, ``show`` lists what the
library would choose from and ``check`` finds problems in the policy file and the
data. None of them calls a model provider, and local endpoints are not known
here.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from emmykit.hosts import IS_NASA_COMPUTER
from emmykit.llm import LLMConfig, rate_log
from emmykit.llm.catalogue import Catalogue, CatalogueEntry
from emmykit.llm.litellm_transport import obstacles, redirects
from emmykit.llm.loading import LoadedRows, load_rows, refresh_mode
from emmykit.llm.policy import (
    ClearedPolicy,
    PolicyError,
    Verdict,
    _unknown_hosts_error,
    load_policy,
    unclassified_labs,
    unknown_override_hosts,
    unmatched_overrides,
)
from emmykit.llm.refresh import (
    BENCHMARKS_SNAPSHOT_PATH,
    EPOCH_SNAPSHOT_PATH,
    SCORES_MAX_AGE,
    SNAPSHOT_PATH,
    STALE_WARNING_AGE,
    Fetcher,
    default_cache_dir,
    http_fetch,
    load_catalogue,
    load_scores,
    refresh_cache,
    refresh_scores,
    write_scores_snapshots,
    write_snapshot,
)
from emmykit.llm.scores import (
    RowScores,
    ScoreRule,
    ScoreRuleError,
    Skill,
    load_rule,
    scores_problems,
)
from emmykit.llm.scores_data import MetricId, ScoresData

_NOTHING_IN_VIEW = "no main host has credentials; use --all-hosts"
_OVERRIDES_NOT_SHOWN = (
    "the skill overrides in the file that $LLM_MODEL_SCORES_JSON names are not shown"
)
_SHOW_HEADER = [
    "model",
    "lab",
    "cleared",
    "input USD/Mtok",
    "output USD/Mtok",
    "context",
    "max output",
    "released",
    "general skill",
    "general source",
    "code skill",
    "code source",
    "code metric",
    "tokens/s",
]
# The names refresh_scores answers with, and the ones printed for them.
_SCORES_DOCUMENTS = (("Epoch index", "epoch index"), ("benchmarks", "benchmarks"))


def _parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--cache-dir",
        type=Path,
        help="folder that holds the cached catalogue and scores",
    )

    reading = argparse.ArgumentParser(add_help=False, parents=[common])
    reading.add_argument(
        "--refresh",
        choices=("auto", "never"),
        help="whether to refresh an old cache (default: $EMMYKIT_LLM_REFRESH, "
        "else auto)",
    )
    reading.add_argument(
        "--policy",
        type=Path,
        help="cleared-policy file (default: $EMMYKIT_LLM_POLICY, else the "
        "packaged one)",
    )
    reading.add_argument(
        "--all-hosts",
        action="store_true",
        help="include every host, not only the main ones whose API key is set",
    )

    parser = argparse.ArgumentParser(
        prog="python -m emmykit.llm",
        description="Manage the LLM model catalogue and scores.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    refresh = commands.add_parser(
        "refresh", parents=[common], help="update the cached catalogue and scores"
    )
    refresh.add_argument(
        "--snapshot",
        type=Path,
        nargs="?",
        const=SNAPSHOT_PATH,
        metavar="PATH",
        help="write a snapshot of the main hosts instead, and the scores "
        "snapshots beside it (default PATH: the bundled one)",
    )

    about_show = "list the chat models of remote hosts only (no local endpoints)"
    show = commands.add_parser(
        "show", parents=[reading], help=about_show, description=about_show
    )
    show.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=IS_NASA_COMPUTER,
        help="leave out models that are not cleared (default: on NASA computers)",
    )

    commands.add_parser(
        "check",
        parents=[reading],
        help="report problems in the policy file, the catalogue and the scores",
    )
    return parser


def _read_rule() -> tuple[ScoreRule | None, str]:
    """Read the scoring rule: the rule and "", or ``None`` and what is wrong."""
    try:
        return load_rule(), ""
    except ScoreRuleError as error:
        return None, f"rule file: {error}"


def _refresh(args: argparse.Namespace, fetch: Fetcher, now: datetime) -> int:
    """Run ``refresh`` and return the exit status."""
    rule, rule_problem = _read_rule()
    if args.snapshot is not None:
        if rule is None:  # a new catalogue beside old scores is no release
            print(f"snapshot failed: {rule_problem}", file=sys.stderr)
            return 1
        return _write_snapshots(args.snapshot, rule.code_metrics, fetch, now)
    cache_dir = args.cache_dir or default_cache_dir()
    failure = "(the download failed or was refused, or another refresh is running)"
    status = 0
    if refresh_cache(cache_dir, now=now, fetch=fetch):
        print(f"refreshed the catalogue in {cache_dir}")
    else:
        print(
            f"refresh failed: the catalogue in {cache_dir} was not updated {failure}",
            file=sys.stderr,
        )
        status = 1
    updated: dict[str, bool] = {}
    if rule is None:
        failure = f"({rule_problem})"
    else:
        updated = refresh_scores(
            cache_dir, now=now, code_metrics=rule.code_metrics, fetch=fetch
        )
    for key, label in _SCORES_DOCUMENTS:
        if updated.get(key):
            print(f"{label}: refreshed in {cache_dir}")
        else:
            print(
                f"{label}: refresh failed: {cache_dir} was not updated {failure}",
                file=sys.stderr,
            )
            status = 1
    return status


def _write_snapshots(
    dest: Path, code_metrics: Collection[MetricId], fetch: Fetcher, now: datetime
) -> int:
    """Write the three snapshots and return the exit status.

    Args:
        dest: The catalogue snapshot; the scores go into its folder.
        code_metrics: The metrics that the scoring rule reads.
        fetch: Downloads the documents.
        now: Time to record as the fetch time.

    Returns:
        1 if a snapshot could not be written, else 0.
    """
    try:
        write_snapshot(dest, now=now, fetch=fetch)
        print(f"wrote the snapshot {dest}")
        write_scores_snapshots(
            dest.parent, now=now, code_metrics=code_metrics, fetch=fetch
        )
    except Exception as error:  # noqa: BLE001 - report any failure
        print(f"snapshot failed: {error}", file=sys.stderr)
        return 1
    print(f"epoch index: wrote {dest.parent / EPOCH_SNAPSHOT_PATH.name}")
    print(f"benchmarks: wrote {dest.parent / BENCHMARKS_SNAPSHOT_PATH.name}")
    return 0


def _every_chat_row(
    catalogue: Catalogue, policy: ClearedPolicy
) -> tuple[Catalogue, ClearedPolicy]:
    """Narrow a catalogue to its chat rows, whichever hosts are in view.

    Args:
        catalogue: Everything that is known.
        policy: The policy in force.

    Returns:
        The chat rows, and the policy without the overrides of the rows that are
        not chat models: those keys are not misspelt, so they must not be
        reported as naming no model.
    """
    chat = {name: row for name, row in catalogue.entries.items() if row.is_chat}
    overrides = {
        key: value
        for key, value in policy.overrides.items()
        if key not in catalogue.entries or key in chat
    }
    return replace(catalogue, entries=chat), replace(policy, overrides=overrides)


def _skill_cells(skill: Skill) -> list[str]:
    """Format one skill and its source."""
    return ["?" if skill.value is None else f"{skill.value:.3f}", skill.source]


def _cells(
    entry: CatalogueEntry, verdict: Verdict, skills: RowScores, speed: float | None
) -> list[str]:
    """Format one row of ``show``."""
    prices = [
        f"{price * 1e6:.2f}" if entry.price_known and price is not None else "?"
        for price in (entry.price_input, entry.price_output)
    ]
    limits = [
        "?" if limit is None else str(limit)
        for limit in (entry.context, entry.max_output)
    ]
    return [
        entry.name + (" (deprecated)" if entry.is_deprecated else ""),
        entry.lab or "?",
        "yes" if verdict.cleared else "no",
        *prices,
        *limits,
        entry.release_date or "?",
        *_skill_cells(skills.general),
        *_skill_cells(skills.code),
        skills.code.metric or "-",
        "?" if speed is None else f"{speed:.1f}",
    ]


def _date(fetched_at: datetime | None) -> str:
    """Format the day something was fetched."""
    return fetched_at.date().isoformat() if fetched_at else "unknown"


def _not_usable(host_id: str, names: Sequence[str]) -> str:
    """Name a host that strict mode cannot use, and what is in the way."""
    return f"not usable in strict mode: {host_id} ({', '.join(names)} is set)"


def _show(loaded: LoadedRows, scores: ScoresData, policy: ClearedPolicy) -> int:
    """Print the rows in view and where they, their skills and the policy are from.

    Speeds are those that the default rate log holds; it is not made if missing.

    With no rows in view for lack of credentials, a hint goes to stderr. So does
    each host that strict mode has left out, with the reason.

    Args:
        loaded: The rows to list.
        scores: The scores documents their skills were read from.
        policy: The policy in force.

    Returns:
        The exit status.
    """
    kept = loaded.catalogue
    # A host left out by strict mode, or rows left out by the policy, are not this.
    if not kept.hosts and not loaded.left_out:
        print(_NOTHING_IN_VIEW, file=sys.stderr)
    for host_id, names in sorted(loaded.left_out.items()):
        print(_not_usable(host_id, names), file=sys.stderr)
    path = rate_log.default_rate_db_path()
    speeds = rate_log.RateLog(path).speeds()
    table = [
        _cells(entry, loaded.verdicts[name], loaded.scores[name], speeds.get(name))
        for name, entry in sorted(kept.entries.items())
    ]
    if table:
        table.insert(0, _SHOW_HEADER)
    widths = [max(map(len, column)) for column in zip(*table, strict=True)]
    for row in table:
        print("  ".join(map(str.ljust, row, widths)).rstrip())
    print(f"catalogue: {kept.layer}, fetched {_date(kept.fetched_at)}")
    for label, document in (
        ("epoch index", scores.epoch),
        ("benchmarks", scores.benchmarks),
    ):
        source = (
            "none"
            if document is None
            else f"{document.layer}, fetched {_date(document.fetched_at)}"
        )
        print(f"{label}: {source}")
    print(f"policy: {policy.source}")
    if speeds.keys() & kept.entries.keys():
        print(f"speeds: observed on this computer ({path})")
    else:
        print("speeds: none observed")
    return 0


def _stale(document: str, fetched_at: datetime | None, now: datetime) -> list[str]:
    """Say whether a document is too old to be trusted.

    Args:
        document: What to call it.
        fetched_at: When it was downloaded, if known.
        now: The current time, with a time zone.

    Returns:
        The problem, if there is one.
    """
    if fetched_at is None or fetched_at.utcoffset() is None:
        return [f"stale data: the {document} does not say when it was fetched"]
    if now - fetched_at > STALE_WARNING_AGE:
        return [f"stale data: the {document} is {(now - fetched_at).days} days old"]
    return []


def _address_lines(
    view: Catalogue, cleared: Collection[str], environ: Mapping[str, str]
) -> tuple[list[str], list[str]]:
    """Report what changes where or how the requests of the hosts in view go.

    There is at most one line for a host. For one that strict mode cannot use, it
    is the line of ``show --strict``, which names only what is in the way. There is
    none for a host that is not cleared: strict mode never uses it, whatever is set.

    Args:
        view: The hosts in view.
        cleared: The hosts that are cleared, or have a model that is.
        environ: Environment variables, which may redirect a host.

    Returns:
        The redirects that strict mode ignores, and the problems: the hosts that
        strict mode cannot use.
    """
    ignored, problems = [], []
    for host_id, host in sorted(view.hosts.items()):
        if host_id not in cleared:
            continue
        if in_the_way := obstacles(host, environ):
            problems.append(_not_usable(host_id, in_the_way))
        elif variables := redirects(host, environ):
            ignored.append(
                f"redirected host: {host_id} ({', '.join(variables)} is set; "
                "strict mode ignores it)"
            )
    return ignored, problems


def _check(
    loaded: LoadedRows,
    everything: Catalogue,
    policy: ClearedPolicy,
    scores: ScoresData,
    rule: ScoreRule | None,
    rule_problem: str,
    environ: Mapping[str, str],
    now: datetime,
) -> int:
    """Print what was checked, then one line per problem or ``ok``.

    A redirect that strict mode ignores is named before them; it is no problem.

    Args:
        loaded: The chat rows in view, whose verdicts, labs and skills are
            checked.
        everything: The chat rows of every host, against which the overrides
            and the aliases of the rule are checked, so that the result does not depend on which API keys
            are set.
        policy: The policy in force, fit for ``everything``.
        scores: The scores documents.
        rule: How they are read; ``None`` if the rule file is unusable.
        rule_problem: What is then wrong with it.
        environ: Environment variables, which may redirect a host.
        now: The current time, with a time zone.

    Returns:
        The exit status.
    """
    view = loaded.catalogue
    hosts = sorted({entry.host for entry in view.entries.values()})
    count = len(view.entries)
    print(f"checked: {count} models on {', '.join(hosts) or 'no host'}")
    general = sum(row.general.value is not None for row in loaded.scores.values())
    code = sum(row.code.value is not None for row in loaded.scores.values())
    print(f"skills: general known for {general} of {count}, code for {code} of {count}")
    cleared = policy.cleared_hosts | {
        view.entries[name].host
        for name, verdict in loaded.verdicts.items()
        if verdict.cleared
    }
    ignored, address_problems = _address_lines(view, cleared, environ)
    for line in ignored:
        print(line)
    problems = [] if view.entries else [f"nothing checked: {_NOTHING_IN_VIEW}"]
    problems += [
        f"conflict: {verdict.conflict}"
        for _, verdict in sorted(loaded.verdicts.items())
        if verdict.conflict is not None
    ]
    problems += [
        f"unmatched override: {key}" for key in unmatched_overrides(everything, policy)
    ]
    problems += [
        f"unknown override host: {key}"
        for key in unknown_override_hosts(policy, everything.hosts)
    ]
    problems += [f"unclassified lab: {lab}" for lab in unclassified_labs(view, policy)]
    # Strict mode no longer offers these, though nobody refused them.
    problems += [
        f"lab unknown: {name}"
        for name, entry in sorted(view.entries.items())
        if entry.lab is None
        and not entry.is_deprecated
        and entry.host in policy.cleared_hosts
        and name not in policy.overrides
    ]
    problems += address_problems
    found = (
        [rule_problem]
        if rule is None
        else scores_problems(scores, rule, rows=everything.entries.values())
    )
    problems += [f"scores: {line}" for line in found]
    for host_id in hosts:
        rows = [
            loaded.scores[name]
            for name, entry in view.entries.items()
            if entry.host == host_id and not entry.is_deprecated
        ]
        # An absent document is already reported, once for all hosts.
        if scores.epoch is not None and not any(
            row.general.source == "measured" for row in rows
        ):
            problems.append(f"scores: no measured general skill on host {host_id}")
        if scores.benchmarks is not None and not any(
            row.code.source == "measured" for row in rows
        ):
            problems.append(f"scores: no measured code skill on host {host_id}")
    problems += _stale("catalogue", view.fetched_at, now)
    if scores.epoch is not None:
        problems += _stale("Epoch index", scores.epoch.fetched_at, now)
    if scores.benchmarks is not None:
        problems += _stale("benchmark data", scores.benchmarks.fetched_at, now)
    print("\n".join(problems) or "ok")
    return 1 if problems else 0


def main(
    argv: Sequence[str] | None = None,
    *,
    catalogue: Catalogue | None = None,
    scores: ScoresData | None = None,
    environ: Mapping[str, str] | None = None,
    fetch: Fetcher = http_fetch,
    now: datetime | None = None,
) -> int:
    """Run one command.

    Args:
        argv: The arguments; defaults to those of the process.
        catalogue: Used instead of loading one.
        scores: Used instead of loading them.
        environ: Variables that hold the credentials; defaults to
            ``os.environ``.
        fetch: Downloads the catalogue and the scores.
        now: The current time, with a time zone; defaults to now.

    Returns:
        The exit status: 0 for success, 1 for a failure or a problem found.

    Raises:
        SystemExit: The arguments are not valid (status 2), or help was asked
            for (status 0).
    """
    args = _parser().parse_args(argv)
    now = now or datetime.now(UTC)
    if args.command == "refresh":
        return _refresh(args, fetch, now)
    try:
        policy = load_policy(args.policy)
        rule, rule_problem = _read_rule()
        environ = os.environ if environ is None else environ
        cache_dir = args.cache_dir or default_cache_dir()
        mode = refresh_mode(args.refresh, os.environ, local_only=False)
        if catalogue is None:
            catalogue = load_catalogue(
                cache_dir,
                max_age=LLMConfig.catalogue_max_age,
                refresh=mode,
                now=now,
                fetch=fetch,
            )
        if rule is None:  # nothing can be read from the scores
            scores = ScoresData()
        elif scores is None:
            scores = load_scores(
                cache_dir,
                max_age=max(SCORES_MAX_AGE, LLMConfig.catalogue_max_age),
                # As in LLMs: after a refresh that failed, do not wait for two more downloads.
                refresh=mode if catalogue.layer == "cache" else "never",
                now=now,
                code_metrics=rule.code_metrics,
                fetch=fetch,
            )
        checking = args.command == "check"
        # As LLMs does: a mistyped host would silently disable a refusal.
        unknown = unknown_override_hosts(policy, catalogue.hosts)
        if not checking and args.strict and unknown:
            raise _unknown_hosts_error(policy, unknown, catalogue.layer)
        loaded = load_rows(
            catalogue,
            policy,
            scores,
            rule,
            environ,
            strict=not checking and args.strict,
            redirects=redirects,
            obstacles=obstacles,
            keep_deprecated=True,
            all_hosts=args.all_hosts,
        )
        if checking:
            everything, full_policy = _every_chat_row(catalogue, policy)
            return _check(
                loaded,
                everything,
                full_policy,
                scores,
                rule,
                rule_problem,
                environ,
                now,
            )
        if rule is None:
            print(f"scores: {rule_problem}", file=sys.stderr)
        # As LLMs reads it: from the process, and empty is not set.
        if os.environ.get("LLM_MODEL_SCORES_JSON"):
            print(_OVERRIDES_NOT_SHOWN, file=sys.stderr)
        return _show(loaded, scores, policy)
    # ValueError covers unusable data and a bad EMMYKIT_LLM_REFRESH.
    except (PolicyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
