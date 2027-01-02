"""From a catalogue to the model rows that ``LLMs`` loads.

``LLMs`` and the command line both take their rows from ``load_rows``, so that
the command line shows what the library would choose from.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from .catalogue import Catalogue, CatalogueEntry, HostInfo, active_hosts
from .policy import ClearedPolicy, Verdict, apply_policy
from .scores import RowScores, ScoreRule, score_rows
from .scores_data import ScoresData


@dataclass(frozen=True)
class LoadedRows:
    """The rows that may be chosen from, and what is known about them.

    In strict mode a refused row is in no field, so it is never loaded, shown or
    called. A kept row's skill source may still read ``inherited:<lab/model>``
    for a benchmark entry of the same lab: it names where a number came from,
    not a model that is loaded.

    Attributes:
        catalogue: The hosts in use and the rows kept.
        verdicts: The policy's verdict on each row kept, by row name.
        scores: The skills of each row kept, by row name.
        redirected: Outside strict mode, the hosts in use whose requests go to
            another address, each with the names of the variables that cause
            it. Empty in strict mode, which overrules those variables or leaves
            the host out.
        left_out: The hosts that strict mode has left out because their requests
            cannot be kept to the host's own address and key, each with the
            names of what is in the way. Empty outside strict mode.
        uncleared: The hosts in use that strict mode has left without a row because
            the policy clears none of theirs, sorted. Empty outside strict mode.
    """

    catalogue: Catalogue
    verdicts: Mapping[str, Verdict]
    scores: Mapping[str, RowScores]
    redirected: Mapping[str, Sequence[str]]
    left_out: Mapping[str, Sequence[str]]
    uncleared: Sequence[str]


def refresh_mode(
    chosen: str | None, environ: Mapping[str, str], *, local_only: bool
) -> str:
    """Decide whether the catalogue and the scores may be downloaded.

    Args:
        chosen: The caller's setting, if any.
        environ: Environment variables, such as ``os.environ``.
        local_only: Whether only local models can be used, by choice or because
            there is no internet: a download would then be of no use.

    Returns:
        The refresh mode for ``load_catalogue`` and ``load_scores``. It is not
        checked here; they do that.
    """
    if local_only:
        return "never"
    return chosen or environ.get("EMMYKIT_LLM_REFRESH") or "auto"


def load_rows(
    catalogue: Catalogue,
    policy: ClearedPolicy,
    scores: ScoresData,
    rule: ScoreRule | None,
    environ: Mapping[str, str],
    *,
    strict: bool,
    redirects: Callable[[HostInfo, Mapping[str, str]], Sequence[str]],
    obstacles: Callable[[HostInfo, Mapping[str, str]], Sequence[str]],
    hosts: Collection[str] | None = None,
    named: Collection[str] = (),
    local: Iterable[tuple[HostInfo, Iterable[CatalogueEntry]]] = (),
    keep_deprecated: bool = False,
    all_hosts: bool = False,
) -> LoadedRows:
    """Choose the rows to load, judge them and give them their skills.

    Overrides on hosts that the catalogue does not know at all are not looked
    for; see ``unknown_override_hosts``.

    Args:
        catalogue: Every known host and row.
        policy: The cleared policy in force.
        scores: The scores documents.
        rule: How to read them; ``None`` if the rule file is unusable, which
            leaves every skill unknown.
        environ: Environment variables, such as ``os.environ``.
        strict: Keep only cleared rows, on hosts without obstacles.
        redirects: Lists the variables that redirect a host's requests.
        obstacles: Lists what keeps strict mode from sending a host's requests
            to its own address with its own key alone.
        hosts: The remote hosts to choose from, by default ``DEFAULT_HOSTS``.
            Only those with credentials are used.
        named: Canonical names or bare model ids that were asked for. They keep
            a deprecated row. One string means that one name.
        local: Each local host in use, with its rows.
        keep_deprecated: Keep every deprecated row, not only the named ones.
        all_hosts: Use every remote host, with or without credentials,
            whatever ``hosts`` says.

    Returns:
        The rows, with their verdicts and skills.

    Raises:
        PolicyConflictError: ``strict`` is set and the policy contradicts
            itself.
    """
    if isinstance(named, str):
        named = (named,)
    usable = (
        catalogue
        if all_hosts
        else catalogue.restrict(active_hosts(catalogue, environ, hosts))
    )
    for host, rows in local:
        usable = usable.extended([host], rows)

    chat = {name: row for name, row in usable.entries.items() if row.is_chat}
    # As in Catalogue.resolve, a canonical name is not also a bare id.
    named_ids = set(named) - usable.entries.keys()
    candidates = {
        name: row
        for name, row in chat.items()
        if keep_deprecated
        or not row.is_deprecated
        or name in named
        or row.model_id in named_ids
    }
    # An override for a row just left out is not misspelt, so it must not be
    # reported as matching no model.
    overrides = {
        key: value
        for key, value in policy.overrides.items()
        if key not in usable.entries or key in candidates
    }
    kept, verdicts = apply_policy(
        replace(usable, entries=candidates),
        replace(policy, overrides=overrides),
        strict=strict,
    )
    # In strict mode a row is kept only if it is cleared.
    uncleared = sorted(
        {row.host for row in candidates.values()}
        - {row.host for row in kept.entries.values()}
    )
    found = {
        host_id: names
        for host_id in sorted({row.host for row in kept.entries.values()})
        if (names := (obstacles if strict else redirects)(kept.hosts[host_id], environ))
    }
    if strict:
        kept = kept.restrict(kept.hosts.keys() - found.keys())
    # Every chat row takes part: one that is not kept can still score its twin.
    skills = score_rows(chat.values(), scores, rule)
    return LoadedRows(
        catalogue=kept,
        verdicts={name: verdicts[name] for name in kept.entries},
        scores={name: skills[name] for name in kept.entries},
        redirected={} if strict else found,
        left_out=found if strict else {},
        uncleared=uncleared,
    )
