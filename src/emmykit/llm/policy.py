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
from collections.abc import Mapping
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
        PolicyError: The file is unreadable or malformed, has an unknown key
            or a value of the wrong type, or names a lab in both lab lists.
    """
    if path is None:
        chosen = environ.get(POLICY_ENV, "")
        path = Path(chosen) if chosen else DEFAULT_POLICY_PATH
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
    both = sorted(
        {lab.lower() for lab in lists["cleared_labs"]}
        & {lab.lower() for lab in lists["denied_labs"]}
    )
    if both:
        raise PolicyError(
            f"Labs both cleared and denied in the policy file {source}: {both}"
        )
    return ClearedPolicy(
        cleared_hosts=frozenset(lists["cleared_hosts"]),
        cleared_labs=frozenset(lists["cleared_labs"]),
        denied_labs=frozenset(lists["denied_labs"]),
        denied_name_patterns=tuple(lists["denied_name_patterns"]),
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
    return value


def judge(entry: CatalogueEntry, policy: ClearedPolicy) -> Verdict:
    """Decide whether a row is cleared.

    The denied lists ignore case, so a capital typed by hand cannot disable
    them. The allowlists are exact.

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
    if host not in policy.cleared_hosts:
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
    """Whether a lab is in the denied list, ignoring case."""
    return lab is not None and lab.lower() in {
        denied.lower() for denied in policy.denied_labs
    }


def _matching_pattern(entry: CatalogueEntry, policy: ClearedPolicy) -> str | None:
    """Return the first denied pattern that starts a token of the row's names."""
    fields = [
        field.lower()
        for field in (
            entry.model_id,
            entry.display_name,
            entry.family,
            entry.canonical,
        )
        if field
    ]
    for pattern in policy.denied_name_patterns:
        expression = rf"(?<![a-z0-9]){re.escape(pattern.lower())}"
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
        PolicyConflictError: ``strict`` is set and at least one row conflicts.
    """
    verdicts = {name: judge(entry, policy) for name, entry in catalogue.entries.items()}
    conflicts = [
        f"{name}: {verdict.conflict}"
        for name, verdict in sorted(verdicts.items())
        if verdict.conflict is not None
    ]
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
