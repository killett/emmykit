"""The command line: ``python -m emmykit.llm``.

``refresh`` updates the cached catalogue, ``show`` lists what the library would
choose from and ``check`` finds problems in the policy file and the data. None
of them calls a model provider, and local endpoints are not known here.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from emmykit.hosts import IS_NASA_COMPUTER
from emmykit.llm import LLMConfig, _redirects
from emmykit.llm.catalogue import Catalogue, CatalogueEntry, active_hosts
from emmykit.llm.policy import (
    ClearedPolicy,
    PolicyConflictError,
    PolicyError,
    Verdict,
    apply_policy,
    judge,
    load_policy,
    unclassified_labs,
    unknown_override_hosts,
    unmatched_overrides,
)
from emmykit.llm.refresh import (
    SNAPSHOT_PATH,
    STALE_WARNING_AGE,
    Fetcher,
    default_cache_dir,
    http_fetch,
    load_catalogue,
    refresh_cache,
    write_snapshot,
)

_NOTHING_IN_VIEW = "no main host has credentials; use --all-hosts"


def _parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--cache-dir", type=Path, help="folder that holds the cached catalogue"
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
        description="Manage the LLM model catalogue.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    refresh = commands.add_parser(
        "refresh", parents=[common], help="update the cached catalogue"
    )
    refresh.add_argument(
        "--snapshot",
        type=Path,
        nargs="?",
        const=SNAPSHOT_PATH,
        metavar="PATH",
        help="write a snapshot of the main hosts instead (default PATH: the "
        "bundled one)",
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
        help="report problems in the policy file and the catalogue data",
    )
    return parser


def _refresh(args: argparse.Namespace, fetch: Fetcher, now: datetime) -> int:
    """Run ``refresh`` and return the exit status."""
    if args.snapshot is not None:
        try:
            write_snapshot(args.snapshot, now=now, fetch=fetch)
        except Exception as error:  # noqa: BLE001 - report any failure
            print(f"snapshot failed: {error}", file=sys.stderr)
            return 1
        print(f"wrote the snapshot {args.snapshot}")
        return 0
    cache_dir = args.cache_dir or default_cache_dir()
    if not refresh_cache(cache_dir, now=now, fetch=fetch):
        print(
            f"refresh failed: the catalogue in {cache_dir} was not updated "
            "(the download failed or another refresh is running)",
            file=sys.stderr,
        )
        return 1
    print(f"refreshed the catalogue in {cache_dir}")
    return 0


def _chat_view(
    catalogue: Catalogue,
    policy: ClearedPolicy,
    environ: Mapping[str, str],
    *,
    all_hosts: bool,
) -> tuple[Catalogue, ClearedPolicy]:
    """Narrow a catalogue to the chat rows in view.

    Args:
        catalogue: Everything that is known.
        policy: The policy in force.
        environ: Environment variables that hold the credentials.
        all_hosts: Keep every host, not only those LLMs uses by default.

    Returns:
        The chat rows of the hosts in view, and the policy without the overrides
        of the rows of those hosts that are not chat models: those keys are not
        misspelt, so they must not be reported as naming no model.
    """
    if not all_hosts:
        catalogue = catalogue.restrict(active_hosts(catalogue, environ))
    chat = {name: row for name, row in catalogue.entries.items() if row.is_chat}
    overrides = {
        key: value
        for key, value in policy.overrides.items()
        if key not in catalogue.entries or key in chat
    }
    return replace(catalogue, entries=chat), replace(policy, overrides=overrides)


def _cells(entry: CatalogueEntry, verdict: Verdict) -> list[str]:
    """Format one row of ``show``."""
    unpriced = not (entry.price_input or entry.price_output)
    prices = [
        "?" if unpriced or price is None else f"{price * 1e6:.2f}"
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
    ]


def _show(catalogue: Catalogue, policy: ClearedPolicy, *, strict: bool) -> int:
    """Print the rows in view and where they and the policy come from.

    With no rows in view, a hint goes to stderr.

    Raises:
        PolicyConflictError: ``strict`` is set and the policy has a conflict.
    """
    kept, verdicts = apply_policy(catalogue, policy, strict=strict)
    if not catalogue.entries:  # before the policy: rows it left out are not this
        print(_NOTHING_IN_VIEW, file=sys.stderr)
    table = [
        _cells(entry, verdicts[name]) for name, entry in sorted(kept.entries.items())
    ]
    widths = [max(map(len, column)) for column in zip(*table, strict=True)]
    for row in table:
        print("  ".join(map(str.ljust, row, widths)).rstrip())
    fetched = kept.fetched_at.date().isoformat() if kept.fetched_at else "unknown"
    print(f"catalogue: {kept.layer}, fetched {fetched}")
    print(f"policy: {policy.source}")
    return 0


def _check(
    view: Catalogue,
    everything: Catalogue,
    policy: ClearedPolicy,
    environ: Mapping[str, str],
    now: datetime,
) -> int:
    """Print what was checked, then one line per problem or ``ok``.

    Args:
        view: The chat rows whose verdicts and labs are checked.
        everything: The chat rows of every host, against which the overrides
            are checked, so that the result does not depend on which API keys
            are set.
        policy: The policy in force, fit for ``everything``.
        environ: Environment variables, which may redirect a host.
        now: The current time, with a time zone.

    Returns:
        The exit status.
    """
    hosts = sorted({entry.host for entry in view.entries.values()})
    print(f"checked: {len(view.entries)} models on {', '.join(hosts) or 'no host'}")
    problems = [] if view.entries else [f"nothing checked: {_NOTHING_IN_VIEW}"]
    problems += [
        f"conflict: {verdict.conflict}"
        for _, entry in sorted(view.entries.items())
        if (verdict := judge(entry, policy)).conflict is not None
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
    problems += [
        f"redirected host: {host_id} ({', '.join(variables)} is set)"
        for host_id, host in sorted(view.hosts.items())
        if (variables := _redirects(host, environ))
    ]
    fetched_at = view.fetched_at
    if fetched_at is None or fetched_at.utcoffset() is None:
        problems.append("stale data: the catalogue does not say when it was fetched")
    elif now - fetched_at > STALE_WARNING_AGE:
        problems.append(
            f"stale data: the catalogue is {(now - fetched_at).days} days old"
        )
    print("\n".join(problems) or "ok")
    return 1 if problems else 0


def main(
    argv: Sequence[str] | None = None,
    *,
    catalogue: Catalogue | None = None,
    environ: Mapping[str, str] | None = None,
    fetch: Fetcher = http_fetch,
    now: datetime | None = None,
) -> int:
    """Run one command.

    Args:
        argv: The arguments; defaults to those of the process.
        catalogue: Used instead of loading one.
        environ: Variables that hold the credentials; defaults to
            ``os.environ``.
        fetch: Downloads the catalogue.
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
        if catalogue is None:
            catalogue = load_catalogue(
                args.cache_dir or default_cache_dir(),
                max_age=LLMConfig.catalogue_max_age,
                refresh=args.refresh or os.environ.get("EMMYKIT_LLM_REFRESH") or "auto",
                now=now,
                fetch=fetch,
            )
        environ = os.environ if environ is None else environ
        view, view_policy = _chat_view(
            catalogue, policy, environ, all_hosts=args.all_hosts
        )
        everything, full_policy = _chat_view(catalogue, policy, environ, all_hosts=True)
        if args.command == "check":
            return _check(view, everything, full_policy, environ, now)
        # As LLMs does: a mistyped host would silently disable a refusal.
        unknown = unknown_override_hosts(policy, catalogue.hosts)
        if args.strict and unknown:
            raise PolicyConflictError(
                f"The cleared policy in {policy.source} overrides models on "
                "unknown hosts: " + ", ".join(unknown)
            )
        return _show(view, view_policy, strict=args.strict)
    # ValueError covers unusable data and a bad EMMYKIT_LLM_REFRESH.
    except (PolicyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
