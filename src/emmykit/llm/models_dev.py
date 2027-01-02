"""Reading models.dev data into the catalogue.

models.dev publishes one JSON document of providers and their models. It is
reduced here to the catalogue file format (version ``FORMAT_VERSION``), which
the cache and the bundled snapshot use, then validated and parsed into a
``Catalogue``. A value that is missing or has the wrong type becomes ``None``,
so one bad row never spoils the rest.

For three fields absence itself says something: no canonical id lets the family
decide the lab, no type means chat and no status means not deprecated. There a
value that is present but not a string is stored as a marker rather than
``None``: ``""`` for ``canonical`` and ``type`` (no lab, not chat) and
``"deprecated"`` for ``status``.
"""

from __future__ import annotations

import sys
from collections.abc import Collection, Mapping
from datetime import datetime
from typing import Any, Final

from emmykit.llm.catalogue import Catalogue, CatalogueEntry, HostInfo, PriceTier

FORMAT_VERSION: Final = 3
REQUIRED_HOSTS: Final = ("openai", "anthropic", "mistral")

_OPENAI_COMPATIBLE_NPM: Final = "@ai-sdk/openai-compatible"
_TOKENS_PER_PRICE: Final = 1_000_000
# Stored for a value that is present but unreadable (see the module docstring).
_UNREADABLE: Final = ""
_UNREADABLE_STATUS: Final = "deprecated"


class CatalogueDataError(ValueError):
    """A catalogue file is not fit to be used."""


def _mapping(value: object) -> Mapping[str, Any]:
    """Return ``value`` if it is a mapping, else an empty one."""
    return value if isinstance(value, Mapping) else {}


def _text(value: object) -> str | None:
    """Return ``value`` if it is a string, else ``None``."""
    return value if isinstance(value, str) else None


def _text_or_marker(value: object, marker: str) -> str | None:
    """Return a string or ``None`` as is, and ``marker`` for anything else."""
    return marker if value is not None and not isinstance(value, str) else value


def _flag(value: object) -> bool | None:
    """Return ``value`` if it is a bool, else ``None``."""
    return value if isinstance(value, bool) else None


def _texts(value: object) -> list[str] | None:
    """Return the strings in ``value`` if it is a list, else ``None``."""
    if not isinstance(value, list):
        return None
    return [item for item in value if isinstance(item, str)]


def _limit(value: object) -> int | None:
    """Return ``value`` if it is a positive integer, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _price(value: object) -> float | None:
    """Return ``value`` as a float if it is a finite number of at least zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    # The upper bound also rejects infinity and integers too big for a float.
    return float(value) if 0 <= value <= sys.float_info.max else None


def _per_token(value: object) -> float | None:
    """Convert a price in USD per million tokens to USD per token."""
    price = _price(value)
    return None if price is None else price / _TOKENS_PER_PRICE


def _reduce_tiers(value: object) -> list[dict[str, Any]]:
    """Reduce the prices that models.dev gives for prompts beyond a length."""
    tiers = []
    for item in value if isinstance(value, list) else []:
        fields = _mapping(item)
        limit = _mapping(fields.get("tier"))
        if limit.get("type") == "context":
            tiers.append(
                {
                    "above": _limit(limit.get("size")),
                    "input": _per_token(fields.get("input")),
                    "output": _per_token(fields.get("output")),
                }
            )
    return tiers


def _parse_tiers(value: object) -> tuple[PriceTier, ...]:
    """Read the price tiers of a catalogue file, leaving out incomplete ones."""
    tiers = []
    for item in value if isinstance(value, list) else []:
        fields = _mapping(item)
        above = _limit(fields.get("above"))
        price_in, price_out = _price(fields.get("input")), _price(fields.get("output"))
        # As for the base prices, a zero means that the source does not know.
        if above and price_in and price_out:
            tiers.append(PriceTier(above, price_in, price_out))
    return tuple(tiers)


def _lab_prefix(canonical: str | None) -> str | None:
    """Return the lab in a ``"lab/model"`` id, or ``None`` if it is not one."""
    lab, _, model = (canonical or "").partition("/")
    return lab if lab and model else None


def _family_labs(api: Mapping[str, Any]) -> dict[str, str]:
    """Map each family to its lab, leaving out families seen with several labs."""
    labs: dict[str, set[str]] = {}
    for provider in api.values():
        for row in _mapping(_mapping(provider).get("models")).values():
            fields = _mapping(row)
            family = _text(fields.get("family"))
            lab = _lab_prefix(_text(fields.get("canonical_model_id")))
            if family and lab:
                labs.setdefault(family, set()).add(lab)
    return {family: min(seen) for family, seen in labs.items() if len(seen) == 1}


def _reduce_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Reduce one models.dev model to the fields of the file format."""
    limit = _mapping(row.get("limit"))
    cost = _mapping(row.get("cost"))
    return {
        "name": _text(row.get("name")),
        "family": _text(row.get("family")),
        "canonical": _text_or_marker(row.get("canonical_model_id"), _UNREADABLE),
        "release_date": _text(row.get("release_date")),
        "context": _limit(limit.get("context")),
        "max_input": _limit(limit.get("input")),
        "max_output": _limit(limit.get("output")),
        "price_input": _per_token(cost.get("input")),
        "price_output": _per_token(cost.get("output")),
        "price_tiers": _reduce_tiers(cost.get("tiers")),
        "type": _text_or_marker(row.get("type"), _UNREADABLE),
        "status": _text_or_marker(row.get("status"), _UNREADABLE_STATUS),
        "temperature": _flag(row.get("temperature")),
        "open_weights": _flag(row.get("open_weights")),
        "output": _texts(_mapping(row.get("modalities")).get("output")),
    }


def _reduce_host(provider: Mapping[str, Any]) -> dict[str, Any]:
    """Reduce one models.dev provider and its models."""
    return {
        "name": _text(provider.get("name")),
        "env": _texts(provider.get("env")) or [],
        "api": _text(provider.get("api")),
        "openai_compatible": provider.get("npm") == _OPENAI_COMPATIBLE_NPM,
        "models": {
            model_id: _reduce_row(row)
            for model_id, row in _mapping(provider.get("models")).items()
            if isinstance(row, Mapping)
        },
    }


def reduce_models_dev(
    api: Mapping[str, Any],
    *,
    fetched_at: datetime,
    etag: str | None = None,
    hosts: Collection[str] | None = None,
) -> dict[str, Any]:
    """Turn a models.dev ``api.json`` into the catalogue file format.

    Args:
        api: The decoded document, keyed by provider identifier.
        fetched_at: When the document was fetched.
        etag: The entity tag it was served with.
        hosts: Providers to keep; all of them when ``None``. The family-to-lab
            map is built from every provider either way.

    Returns:
        A JSON-serialisable mapping in format version ``FORMAT_VERSION``.
    """
    return {
        "format": FORMAT_VERSION,
        "source": "models.dev",
        "fetched_at": fetched_at.isoformat(),
        "etag": etag,
        "family_labs": _family_labs(api),
        "hosts": {
            host_id: _reduce_host(provider)
            for host_id, provider in api.items()
            if isinstance(provider, Mapping) and (hosts is None or host_id in hosts)
        },
    }


def _row_count(data: Mapping[str, Any]) -> int:
    """Count the model rows in a catalogue file."""
    return sum(
        len(_mapping(_mapping(host).get("models")))
        for host in _mapping(data.get("hosts")).values()
    )


def _has_context(row: Mapping[str, Any]) -> bool:
    """Say whether a file row has a usable context window."""
    return _limit(row.get("context")) is not None


def _has_prices(row: Mapping[str, Any]) -> bool:
    """Say whether a file row has both prices."""
    return all(
        _price(row.get(key)) is not None for key in ("price_input", "price_output")
    )


def _has_text_output(row: Mapping[str, Any]) -> bool:
    """Say whether a file row states that it produces text."""
    return "text" in (_texts(row.get("output")) or ())


_REQUIRED_FIELDS: Final = (
    ("a usable context", _has_context),
    ("both prices", _has_prices),
    ("text output", _has_text_output),
)


def _host_rows(data: Mapping[str, Any], host_id: str) -> Mapping[str, Any]:
    """Return a host's rows in a catalogue file.

    Args:
        data: The file.
        host_id: The host.

    Returns:
        The rows, by model id.

    Raises:
        CatalogueDataError: The host is missing or has no rows.
    """
    models = _mapping(_mapping(data["hosts"].get(host_id)).get("models"))
    if not models:
        raise CatalogueDataError(f"Catalogue has no models for host {host_id!r}")
    return models


def _check_completeness(host_id: str, models: Mapping[str, Any]) -> None:
    """Reject a host that has lost a field from its rows.

    Args:
        host_id: The host, for the error message.
        models: The host's rows in the file format.

    Raises:
        CatalogueDataError: Fewer than half of the rows have a usable context,
            both prices, or text output.
    """
    for label, is_usable in _REQUIRED_FIELDS:
        usable = sum(is_usable(_mapping(row)) for row in models.values())
        if usable * 2 < len(models):
            raise CatalogueDataError(
                f"Catalogue host {host_id!r} has {label} on only "
                f"{usable} of {len(models)} rows"
            )


def validate_catalogue_file(
    data: Mapping[str, Any],
    *,
    previous: Mapping[str, Any] | None = None,
    required_hosts: Collection[str] = REQUIRED_HOSTS,
    present_hosts: Collection[str] = (),
) -> None:
    """Check that a catalogue file is fit to replace the one in use.

    Args:
        data: The file to check.
        previous: The file it would replace, if any.
        required_hosts: Hosts that must be present, with at least half of
            their rows complete.
        present_hosts: Hosts that must be present with at least one row,
            complete or not.

    Raises:
        CatalogueDataError: The format is not ``FORMAT_VERSION``, ``hosts`` or
            ``family_labs`` is not a mapping, ``family_labs`` is empty, a
            required or present host is missing or empty, fewer than half of a
            required host's rows have a usable context, both prices or text
            output, or there are fewer than half the rows of ``previous``.
    """
    version = data.get("format")
    if version != FORMAT_VERSION:
        raise CatalogueDataError(f"Unsupported catalogue format: {version!r}")
    for key in ("hosts", "family_labs"):
        if not isinstance(data.get(key), Mapping):
            raise CatalogueDataError(f"Catalogue {key!r} is not a mapping")
    if not data["family_labs"]:
        raise CatalogueDataError("Catalogue 'family_labs' is empty")
    for host_id in required_hosts:
        _check_completeness(host_id, _host_rows(data, host_id))
    for host_id in present_hosts:
        _host_rows(data, host_id)
    if previous is not None:
        rows, previous_rows = _row_count(data), _row_count(previous)
        if rows * 2 < previous_rows:
            raise CatalogueDataError(
                f"Catalogue has {rows} rows, under half of the previous {previous_rows}"
            )


def _parse_time(value: object) -> datetime | None:
    """Read an ISO 8601 time, or ``None`` if it cannot be read."""
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _parse_host(host_id: str, fields: Mapping[str, Any]) -> HostInfo:
    """Build a host from its entry in a catalogue file."""
    return HostInfo(
        id=host_id,
        name=_text(fields.get("name")) or host_id,
        env=tuple(_texts(fields.get("env")) or ()),
        api=_text(fields.get("api")),
        openai_compatible=_flag(fields.get("openai_compatible")) or False,
    )


def _parse_row(
    host_id: str,
    model_id: str,
    fields: Mapping[str, Any],
    family_labs: Mapping[str, str],
) -> CatalogueEntry:
    """Build a catalogue entry, resolving its lab from its id or family."""
    family = _text(fields.get("family"))
    canonical = _text_or_marker(fields.get("canonical"), _UNREADABLE)
    lab = _lab_prefix(canonical)
    lab_source = "canonical" if lab else None
    # The family decides only when the source gave no canonical id at all.
    if canonical is None and family is not None and family in family_labs:
        lab, lab_source = family_labs[family], "family"
    return CatalogueEntry(
        host=host_id,
        model_id=model_id,
        display_name=_text(fields.get("name")) or model_id,
        family=family,
        canonical=canonical,
        lab=lab,
        lab_source=lab_source,
        release_date=_text(fields.get("release_date")),
        context=_limit(fields.get("context")),
        max_input=_limit(fields.get("max_input")),
        max_output=_limit(fields.get("max_output")),
        price_input=_price(fields.get("price_input")),
        price_output=_price(fields.get("price_output")),
        price_tiers=_parse_tiers(fields.get("price_tiers")),
        type=_text_or_marker(fields.get("type"), _UNREADABLE),
        status=_text_or_marker(fields.get("status"), _UNREADABLE_STATUS),
        accepts_temperature=_flag(fields.get("temperature")),
        open_weights=_flag(fields.get("open_weights")),
        output_modalities=tuple(_texts(fields.get("output")) or ()),
    )


def parse_catalogue_file(data: Mapping[str, Any], *, layer: str) -> Catalogue:
    """Parse a catalogue file.

    Args:
        data: A file in the catalogue format, already validated.
        layer: Where the data came from, recorded on the catalogue.

    Returns:
        The catalogue. A field with an unusable value is ``None``; a row with
        no stated output modalities has none.
    """
    family_labs = {
        family: lab
        for family, lab in _mapping(data.get("family_labs")).items()
        if isinstance(lab, str)
    }
    hosts: dict[str, HostInfo] = {}
    entries: dict[str, CatalogueEntry] = {}
    for host_id, host in _mapping(data.get("hosts")).items():
        fields = _mapping(host)
        hosts[host_id] = _parse_host(host_id, fields)
        for model_id, row in _mapping(fields.get("models")).items():
            if isinstance(row, Mapping):
                entry = _parse_row(host_id, model_id, row, family_labs)
                entries[entry.name] = entry
    return Catalogue(
        hosts=hosts,
        entries=entries,
        family_labs=family_labs,
        fetched_at=_parse_time(data.get("fetched_at")),
        layer=layer,
    )
