"""The cleared policy: which catalogue rows may be used.

A row is *cleared* when its host is allowlisted, its originating lab is known
and allowlisted, and nothing in the denied lists matches it. Everything else is
not cleared. The policy is a TOML file maintained by hand; nothing here writes
it.
"""

from __future__ import annotations

import logging
import os
import re
import tomllib
import unicodedata
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from emmykit.llm.catalogue import Catalogue, CatalogueEntry

POLICY_ENV: Final = "EMMYKIT_LLM_POLICY"
DEFAULT_POLICY_PATH: Final = Path(__file__).parent / "data" / "cleared_policy.toml"

_LIST_KEYS: Final = (
    "cleared_hosts",
    "cleared_labs",
    "denied_labs",
    "denied_name_patterns",
)

_logger = logging.getLogger(__name__)


class PolicyError(RuntimeError):
    """The cleared policy cannot be read or applied."""


class PolicyConflictError(PolicyError):
    """A row is both allowed and denied, so a person has to decide."""


class NotClearedError(PolicyError):
    """A model that is not cleared was asked for."""


@dataclass(frozen=True)
class ClearedPolicy:
    """The contents of a cleared-policy file.

    Attributes:
        cleared_hosts: Hosts that may be called; ``"local"`` covers every
            local endpoint.
        cleared_labs: Originating labs whose models may be used.
        denied_labs: Originating labs whose models may never be used.
        denied_name_patterns: Text that denies a model when it starts a token
            of the model's id, name, family or canonical id.
        overrides: Canonical name to whether that row is cleared.
        source: The file in force.
    """

    cleared_hosts: frozenset[str]
    cleared_labs: frozenset[str]
    denied_labs: frozenset[str]
    denied_name_patterns: tuple[str, ...]
    overrides: Mapping[str, bool]
    source: str


@dataclass(frozen=True)
class Verdict:
    """What the policy says about one row.

    Attributes:
        cleared: Whether the row may be used.
        reason: The rule that decided.
        conflict: What clashed and what to do about it, when the policy
            contradicts itself on this row.
    """

    cleared: bool
    reason: str
    conflict: str | None = None


def policy_file(
    path: Path | None = None, *, environ: Mapping[str, str] = os.environ
) -> Path:
    """Find the policy file in force, without reading it.

    Args:
        path: Policy file to use. Defaults to the file named by
            ``EMMYKIT_LLM_POLICY``, else the packaged one.
        environ: Environment variables.

    Returns:
        The file that ``load_policy`` would read.

    Raises:
        PolicyError: ``EMMYKIT_LLM_POLICY`` is needed and is set but blank.
    """
    if path is not None:
        return path
    chosen = environ.get(POLICY_ENV)
    if chosen is None:
        return DEFAULT_POLICY_PATH
    if not chosen.strip():
        raise PolicyError(
            f"{POLICY_ENV} is set but empty; unset it to use the packaged "
            "policy, or name a policy file"
        )
    return Path(chosen)


def load_policy(
    path: Path | None = None, *, environ: Mapping[str, str] = os.environ
) -> ClearedPolicy:
    """Read the cleared policy in force.

    Args:
        path: Policy file to read. Defaults to the file named by
            ``EMMYKIT_LLM_POLICY``, else the packaged one.
        environ: Environment variables.

    Returns:
        The policy. A list missing from the file is empty.

    Raises:
        PolicyError: ``EMMYKIT_LLM_POLICY`` is set but blank; or the file is
            unreadable or malformed, has an unknown key, a value of the wrong
            type, an empty or padded list item or a badly formed override key,
            or names a lab in both lab lists.
    """
    path = policy_file(path, environ=environ)
    source = str(path)
    _logger.info("Using the cleared policy in %s", source)
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, ValueError) as error:
        raise PolicyError(f"Cannot read the policy file {source}: {error}") from error

    unknown = sorted(set(data) - {*_LIST_KEYS, "overrides"})
    if unknown:
        raise PolicyError(f"Unknown keys in the policy file {source}: {unknown}")
    lists = {key: _strings(data, key, source) for key in _LIST_KEYS}
    overrides = data.get("overrides", {})
    if not isinstance(overrides, dict) or not all(
        isinstance(value, bool) for value in overrides.values()
    ):
        raise PolicyError(
            f"[overrides] in the policy file {source} must map each "
            '"host/model_id" to true or false'
        )
    for key in overrides:
        _check_override_key(key, source)
    denied_labs = [_normalize(lab) for lab in lists["denied_labs"]]
    both = sorted({_normalize(lab) for lab in lists["cleared_labs"]} & set(denied_labs))
    if both:
        raise PolicyError(
            f"Labs both cleared and denied in the policy file {source}: {both}"
        )
    return ClearedPolicy(
        cleared_hosts=frozenset(lists["cleared_hosts"]),
        cleared_labs=frozenset(lists["cleared_labs"]),
        denied_labs=frozenset(denied_labs),
        denied_name_patterns=tuple(
            _normalize(pattern) for pattern in lists["denied_name_patterns"]
        ),
        overrides=overrides,
        source=source,
    )


def _strings(data: Mapping[str, Any], key: str, source: str) -> list[str]:
    """Read one list of strings from the parsed file."""
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise PolicyError(
            f"{key} in the policy file {source} must be a list of strings"
        )
    for item in value:
        if not item or item != item.strip():
            raise PolicyError(
                f"{key} in the policy file {source} has an empty or padded "
                f"item: {item!r}"
            )
    return value


def _check_override_key(key: str, source: str) -> None:
    """Reject an override key that could never name a row."""
    host, _, model_id = key.partition("/")
    if not host or not model_id:
        raise PolicyError(
            f'Override key {key!r} in the policy file {source} must be "host/model_id"'
        )
    if host == "local":
        raise PolicyError(
            f"Override key {key!r} in the policy file {source} must name the "
            'endpoint: "local:<endpoint name>/<served id>"'
        )


def _normalize(text: str) -> str:
    """Fold look-alike characters, case and separators, for denied matching.

    Applies NFKC and casefolding, then turns every Unicode dash (category
    ``Pd``), the minus sign (U+2212), the underscore and every whitespace
    character into ``-``.

    Args:
        text: A name, lab or pattern.

    Returns:
        The folded text.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        "-" if unicodedata.category(c) == "Pd" or c in "_\u2212" or c.isspace() else c
        for c in folded
    )


def judge(entry: CatalogueEntry, policy: ClearedPolicy) -> Verdict:
    """Decide whether a row is cleared.

    The denied lists ignore case and Unicode compatibility forms, and read
    every dash, the minus sign, the underscore and whitespace as the same
    separator, so none of those can disable them. The allowlists are exact.

    Args:
        entry: The row to judge.
        policy: The policy in force.

    Returns:
        The verdict. The first rule that applies decides.
    """
    lab_denied = _lab_denied(entry.lab, policy)
    pattern = _matching_pattern(entry, policy)
    override = policy.overrides.get(entry.name)
    if override and (lab_denied or pattern is not None):
        clash = (
            f"its lab {entry.lab!r} is denied"
            if lab_denied
            else f"it matches the denied pattern {pattern!r}"
        )
        return Verdict(
            False,
            "override conflicts with the denied list",
            f"{entry.name} is overridden to cleared but {clash}; remove the "
            "override or the denied entry",
        )
    if override is not None:
        return Verdict(override, "override")
    host = "local" if entry.is_local else entry.host
    # The "local" token is only for local rows, whatever a remote host is called.
    remote_called_local = host == "local" and not entry.is_local
    if remote_called_local or host not in policy.cleared_hosts:
        return Verdict(False, "host not cleared")
    if entry.lab is None:
        return Verdict(False, "lab unknown")
    if lab_denied:
        return Verdict(False, "lab denied")
    if entry.lab not in policy.cleared_labs:
        return Verdict(False, "lab not cleared")
    if pattern is not None:
        return Verdict(
            False,
            "denied name pattern",
            f"{entry.name} has the cleared lab {entry.lab!r} but matches the "
            f"denied pattern {pattern!r}; check where the model comes from, "
            "then override it to false or correct the policy",
        )
    return Verdict(True, "cleared")


def _lab_denied(lab: str | None, policy: ClearedPolicy) -> bool:
    """Whether a lab is in the denied list, after normalization."""
    return lab is not None and _normalize(lab) in {
        _normalize(denied) for denied in policy.denied_labs
    }


def _matching_pattern(entry: CatalogueEntry, policy: ClearedPolicy) -> str | None:
    """Return the first denied pattern that starts a token of the row's names."""
    fields = [
        _normalize(field)
        for field in (
            entry.model_id,
            entry.display_name,
            entry.family,
            entry.canonical,
        )
        if field
    ]
    for pattern in policy.denied_name_patterns:
        expression = rf"(?<![a-z0-9]){re.escape(_normalize(pattern))}"
        if any(re.search(expression, field) for field in fields):
            return pattern
    return None


def apply_policy(
    catalogue: Catalogue, policy: ClearedPolicy, *, strict: bool
) -> tuple[Catalogue, dict[str, Verdict]]:
    """Judge every row and, in strict mode, keep only the cleared ones.

    Args:
        catalogue: The catalogue to judge; it is not changed.
        policy: The policy in force.
        strict: Drop uncleared rows and treat a conflict as an error.

    Returns:
        A new catalogue, and the verdict on every row of the original keyed by
        canonical name.

    Raises:
        PolicyConflictError: ``strict`` is set and at least one row conflicts
            or one override is unmatched.
    """
    verdicts = {name: judge(entry, policy) for name, entry in catalogue.entries.items()}
    conflicts = [
        f"{name}: {verdict.conflict}"
        for name, verdict in sorted(verdicts.items())
        if verdict.conflict is not None
    ]
    for key in unmatched_overrides(catalogue, policy):
        host = key.partition("/")[0]
        conflicts.append(
            f"{key}: names no model on host {host!r}; correct the spelling or remove it"
        )
    if not strict:
        for conflict in conflicts:
            _logger.warning("Cleared policy conflict: %s", conflict)
        return replace(catalogue, entries=dict(catalogue.entries)), verdicts

    kept = {
        name: entry
        for name, entry in catalogue.entries.items()
        if verdicts[name].cleared
    }
    _logger.info(
        "%d uncleared model(s) left out by the cleared policy in %s",
        len(catalogue.entries) - len(kept),
        policy.source,
    )
    if conflicts:
        raise PolicyConflictError(
            f"The cleared policy in {policy.source} has conflicts:\n"
            + "\n".join(conflicts)
        )
    return replace(catalogue, entries=kept), verdicts


def unmatched_overrides(catalogue: Catalogue, policy: ClearedPolicy) -> list[str]:
    """List the overrides that name no model on a host that has rows.

    A host with no rows in the catalogue, such as one without credentials or a
    local server that is down, proves nothing, so its overrides are skipped.

    Args:
        catalogue: The catalogue to look through.
        policy: The policy in force.

    Returns:
        The unmatched override keys, sorted.
    """
    names = {entry.name for entry in catalogue.entries.values()}
    hosts = {entry.host for entry in catalogue.entries.values()}
    return sorted(
        key
        for key in policy.overrides
        if key not in names and key.partition("/")[0] in hosts
    )


def unknown_override_hosts(
    policy: ClearedPolicy, known_hosts: Collection[str]
) -> list[str]:
    """List the overrides whose remote host is not known at all.

    Such a key is most likely mistyped, which would silently disable a refusal.
    Local endpoints are configured per program, so a shared policy may rightly
    name one that this program lacks: keys starting ``local:`` are skipped.

    Args:
        policy: The policy in force.
        known_hosts: Identifiers of every remote host that could be meant,
            active or not. One string means that one host.

    Returns:
        The override keys, sorted.
    """
    if isinstance(known_hosts, str):
        known_hosts = (known_hosts,)
    return sorted(
        key
        for key in policy.overrides
        if not key.startswith("local:") and key.partition("/")[0] not in known_hosts
    )


def _unknown_hosts_error(
    policy: ClearedPolicy, keys: Collection[str], layer: str
) -> PolicyConflictError:
    """Build the error for overrides on hosts that the catalogue does not know.

    Args:
        policy: The policy in force.
        keys: The override keys, from ``unknown_override_hosts``.
        layer: The layer of the catalogue in use. The snapshot has only a few
            hosts, so with it a key may be right although its host is unknown.

    Returns:
        The error, to be raised in strict mode.
    """
    message = (
        f"The cleared policy in {policy.source} overrides models on unknown hosts: "
        f"{', '.join(keys)} (catalogue layer: {layer})"
    )
    if layer == "snapshot":
        message += (
            ". The bundled snapshot holds only the main hosts; "
            "`python -m emmykit.llm refresh` loads the full host list"
        )
    return PolicyConflictError(message)


def unclassified_labs(catalogue: Catalogue, policy: ClearedPolicy) -> list[str]:
    """List the labs in a catalogue that the policy does not mention.

    Args:
        catalogue: The catalogue to look through.
        policy: The policy in force.

    Returns:
        The labs that are in neither lab list, sorted.
    """
    return sorted(
        {
            entry.lab
            for entry in catalogue.entries.values()
            if entry.lab is not None
            and entry.lab not in policy.cleared_labs
            and not _lab_denied(entry.lab, policy)
        }
    )
