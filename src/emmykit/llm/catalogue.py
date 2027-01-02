"""Data types for the catalogue of LLM hosts and models.

A *host* is somewhere requests are sent (a provider's API or a local server).
A *row* is one model as offered by one host, named ``host/model_id``. A value
that no source states is ``None``; nothing here invents a default for it.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Final

# The hosts used by default, and those in the bundled snapshot.
DEFAULT_HOSTS: Final = ("openai", "anthropic", "mistral", "google", "xai", "groq")

# Makes LiteLLM send the requests of every host to its proxy server.
PROXY_SWITCH: Final = "USE_LITELLM_PROXY"
_OFF_VALUES: Final = frozenset({"", "0", "false", "no", "off"})


class AmbiguousModelError(ValueError):
    """A bare model id is offered by more than one host."""


@dataclass(frozen=True)
class HostInfo:
    """A place that serves models.

    Attributes:
        id: Host identifier, such as ``"openai"`` or ``"local:<name>"``.
        name: Display name, such as ``"OpenAI"``.
        env: Names of the environment variables that can hold the credential.
        api: Base URL, when the source declares one.
        openai_compatible: Whether the host speaks the OpenAI API.
        is_local: Whether the host is a server the user runs.
    """

    id: str
    name: str
    env: tuple[str, ...] = ()
    api: str | None = None
    openai_compatible: bool = False
    is_local: bool = False


@dataclass(frozen=True)
class PriceTier:
    """What a whole request costs if its prompt is longer than a limit.

    Attributes:
        above: The limit: the prices hold for a prompt of more tokens than this.
        input: Input price in USD per token.
        output: Output price in USD per token.
    """

    above: int
    input: float
    output: float


def prices_at(
    tokens_in: int,
    price_input: float,
    price_output: float,
    tiers: Iterable[PriceTier],
) -> tuple[float, float]:
    """Return the prices of a request whose prompt has a given length.

    Args:
        tokens_in: Tokens of the prompt.
        price_input: Base input price in USD per token.
        price_output: Base output price in USD per token.
        tiers: Prices for long prompts. The highest limit that the prompt passes
            decides, and its prices hold for every token of the request.

    Returns:
        The input and the output price in USD per token.
    """
    passed = [tier for tier in tiers if tokens_in > tier.above]
    if not passed:
        return price_input, price_output
    tier = max(passed, key=lambda tier: tier.above)
    return tier.input, tier.output


@dataclass(frozen=True)
class CatalogueEntry:
    """One model as offered by one host.

    Attributes:
        host: Identifier of the host offering the model.
        model_id: The host's own identifier for the model; may contain ``/``.
        display_name: Human-readable model name.
        family: Model family.
        canonical: ``"lab/model"`` as given by the source.
        lab: Resolved lab; ``None`` means unknown.
        lab_source: How the lab was resolved: ``"canonical"``, ``"family"``
            or ``"declared"``.
        release_date: ISO date of release.
        context: Context window in tokens.
        max_input: Input limit in tokens.
        max_output: Output limit in tokens.
        price_input: Input price in USD per token.
        price_output: Output price in USD per token.
        price_tiers: Prices that replace those two for a long prompt.
        type: Kind of model; ``None`` or ``"chat"`` means chat.
        status: ``"deprecated"``, ``"beta"``, ``"alpha"`` or ``None``.
        accepts_temperature: Whether the model accepts a temperature.
        open_weights: Whether the weights are published.
        output_modalities: Kinds of output the model produces.
        is_local: Whether the model is served locally.
        parameters: Parameter count of the model.
    """

    host: str
    model_id: str
    display_name: str
    family: str | None = None
    canonical: str | None = None
    lab: str | None = None
    lab_source: str | None = None
    release_date: str | None = None
    context: int | None = None
    max_input: int | None = None
    max_output: int | None = None
    price_input: float | None = None
    price_output: float | None = None
    price_tiers: tuple[PriceTier, ...] = ()
    type: str | None = None
    status: str | None = None
    accepts_temperature: bool | None = None
    open_weights: bool | None = None
    output_modalities: tuple[str, ...] = ("text",)
    is_local: bool = False
    parameters: float | None = None

    @property
    def name(self) -> str:
        """The canonical name, ``host/model_id``."""
        return f"{self.host}/{self.model_id}"

    @property
    def is_chat(self) -> bool:
        """Whether this is a chat model that produces text."""
        # Google's research agents have no type in the source, and answer only
        # through its Interactions API.
        if self.host == "google" and self.model_id.startswith("deep-research-"):
            return False
        return self.type in (None, "chat") and "text" in self.output_modalities

    @property
    def is_deprecated(self) -> bool:
        """Whether the source marks the model as deprecated."""
        return self.status == "deprecated"

    @property
    def price_known(self) -> bool:
        """Whether the cost of a request is known.

        A local model always qualifies. A remote one needs both prices, each
        above zero: a zero means the source does not know.
        """
        if self.is_local:
            return True
        if self.price_input is None or self.price_output is None:
            return False
        return self.price_input > 0 and self.price_output > 0

    def cost_of(self, tokens_in: int, tokens_out: int) -> float:
        """Return what a request costs in USD; a price that is not known counts as 0."""
        price_in, price_out = prices_at(
            tokens_in, self.price_input or 0.0, self.price_output or 0.0, self.price_tiers
        )
        return tokens_in * price_in + tokens_out * price_out


@dataclass(frozen=True)
class Catalogue:
    """The known hosts and model rows.

    Attributes:
        hosts: Hosts keyed by identifier.
        entries: Rows keyed by canonical name.
        family_labs: Lab for each model family.
        fetched_at: When the data was fetched.
        layer: Where the data came from: ``"cache"``, ``"stale-cache"``,
            ``"snapshot"`` or ``"memory"``.
    """

    hosts: Mapping[str, HostInfo]
    entries: Mapping[str, CatalogueEntry]
    family_labs: Mapping[str, str]
    fetched_at: datetime | None = None
    layer: str = "memory"

    def resolve(self, name: str) -> CatalogueEntry:
        """Find the row for a canonical name or an unambiguous bare model id.

        Args:
            name: ``host/model_id``, or a ``model_id`` offered by one host.

        Returns:
            The matching row. An exact canonical name wins over a bare id.

        Raises:
            AmbiguousModelError: Several hosts offer the bare id.
            KeyError: No row matches.
        """
        if name in self.entries:
            return self.entries[name]
        matches = [entry for entry in self.entries.values() if entry.model_id == name]
        if not matches:
            raise KeyError(name)
        if len(matches) > 1:
            names = ", ".join(sorted(entry.name for entry in matches))
            raise AmbiguousModelError(
                f"Model id {name!r} is offered by several hosts; use one of: {names}"
            )
        return matches[0]

    def restrict(self, host_ids: Collection[str]) -> Catalogue:
        """Return a new catalogue limited to some hosts.

        Args:
            host_ids: Identifiers of the hosts to keep. One string means that
                one host.

        Returns:
            A catalogue with only those hosts and their rows.
        """
        if isinstance(host_ids, str):
            host_ids = (host_ids,)
        return replace(
            self,
            hosts={key: host for key, host in self.hosts.items() if key in host_ids},
            entries={
                key: row for key, row in self.entries.items() if row.host in host_ids
            },
        )

    def extended(
        self, hosts: Iterable[HostInfo], entries: Iterable[CatalogueEntry]
    ) -> Catalogue:
        """Return a new catalogue with more hosts and rows.

        Args:
            hosts: Hosts to add; one with an existing identifier replaces it.
            entries: Rows to add; one with an existing name replaces it.

        Returns:
            The enlarged catalogue.
        """
        return replace(
            self,
            hosts={**self.hosts, **{host.id: host for host in hosts}},
            entries={**self.entries, **{row.name: row for row in entries}},
        )


def redirect_variables(
    host: HostInfo, environ: Mapping[str, str], *, prefixes: Collection[str] = ()
) -> list[str]:
    """List the variables that send a remote host's requests somewhere else.

    LiteLLM takes a host's address from variables such as ``OPENAI_BASE_URL``
    when a request names none. ``USE_LITELLM_PROXY`` is a switch rather than an
    address: unless it is blank, ``0``, ``false``, ``no`` or ``off``, it counts
    for every remote host.

    Args:
        host: The host to check.
        environ: Environment variables, such as ``os.environ``.
        prefixes: Other names whose variables are read for the host, such as
            its LiteLLM provider name. One string means that one name.

    Returns:
        The names of the variables in effect, sorted; none for a local host.
        Their values can hold a password: do not show them.
    """
    if host.is_local:
        return []
    if isinstance(prefixes, str):
        prefixes = (prefixes,)
    names = {
        re.sub(r"[^A-Za-z0-9]", "_", name).upper() for name in (host.id, *prefixes)
    }
    pattern = re.compile(rf"(?:{'|'.join(sorted(names))})_.*(?:BASE_URL|API_BASE)")
    return sorted(
        variable
        for variable, value in environ.items()
        if (value.strip() and pattern.fullmatch(variable))
        or (variable == PROXY_SWITCH and value.strip().lower() not in _OFF_VALUES)
    )


def credentials_present(host: HostInfo, environ: Mapping[str, str]) -> bool:
    """Say whether a host can be used with the given environment.

    Args:
        host: The host to check.
        environ: Environment variables, such as ``os.environ``.

    Returns:
        ``True`` for a local host, or when at least one of the host's
        credential variables is set to a non-blank value.
    """
    return host.is_local or any(
        environ.get(variable, "").strip() for variable in host.env
    )


def active_hosts(
    catalogue: Catalogue,
    environ: Mapping[str, str],
    named: Collection[str] | None = None,
) -> set[str]:
    """Find the hosts whose models may be used.

    One set variable can stand for a whole set of credentials: ``AWS_REGION``
    alone would make a cloud usable. Hosts other than the main ones therefore
    have to be named.

    Args:
        catalogue: The catalogue whose hosts are considered.
        environ: Environment variables, such as ``os.environ``.
        named: The hosts to choose from, by default ``DEFAULT_HOSTS``. One
            string means that one host.

    Returns:
        The identifiers of those hosts that have credentials.
    """
    if isinstance(named, str):
        named = (named,)
    wanted = DEFAULT_HOSTS if named is None else named
    return {
        host.id
        for host in catalogue.hosts.values()
        if host.id in wanted and credentials_present(host, environ)
    }
