"""The most that may be sent in a minute, and where that figure comes from."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, fields, replace
from typing import Literal

# The largest whole number that SQLite holds.
_MOST = 2**63 - 1

# The units of OpenAI's reset durations, in seconds.
_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
_PART = r"([0-9]+(?:\.[0-9]+)?)(ms|h|m|s)"


@dataclass(frozen=True)
class RateLimits:
    """The most per minute; 0 means not limited.

    Attributes:
        rpm: Requests.
        tpm_in: Tokens in.
        tpm_out: Tokens out.
        tpm_sum: Tokens in and out together.

    Raises:
        ValueError: A field is not an int of 0 or more.
    """

    rpm: int = 0
    tpm_in: int = 0
    tpm_out: int = 0
    tpm_sum: int = 0

    def __post_init__(self) -> None:
        """Refuse what is not a count."""
        for item in fields(self):
            value = getattr(self, item.name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"RateLimits.{item.name} must be a whole number of 0 or more, not {value!r}"
                )


@dataclass(frozen=True)
class AppliedLimits:
    """The limits that hold for a model.

    Attributes:
        limits: The figures.
        source: Where they come from; "none" means nothing is limited or logged.
        scope: Whose requests count: those of all the provider's models, those of the
            model and of others of its family, or the model's own.
        sharing: With the scope "family", the canonical names of those others.
    """

    limits: RateLimits
    source: Literal["config", "learned", "assumed", "none"]
    scope: Literal["provider", "family", "model"]
    sharing: frozenset[str] = frozenset()


def _whole(text: str | None) -> int | None:
    """Read a whole number of 0 or more that SQLite can hold.

    Args:
        text: A header's value, or None if the header is missing.

    Returns:
        The number, or None if the text is not one.
    """
    if text is None:
        return None
    digits = text.strip()
    if not re.fullmatch(r"[0-9]+", digits):
        return None
    # int() refuses very long strings, so look at the length first.
    digits = digits.lstrip("0") or "0"
    if len(digits) > len(str(_MOST)) or int(digits) > _MOST:
        return None
    return int(digits)


def _stated(headers: Mapping[str, str], name: str) -> int:
    """Read one limit; 0 if the header does not state one."""
    return _whole(headers.get(name)) or 0


def _duration(text: str) -> float | None:
    """Read a duration such as "100ms" or "7m12s", in seconds; None if it is none."""
    text = text.strip()
    if not re.fullmatch(f"(?:{_PART})+", text):
        return None
    return sum(
        float(number) * _SECONDS[unit] for number, unit in re.findall(_PART, text)
    )


def _openai_rpm(headers: Mapping[str, str]) -> int:
    """Read OpenAI's request limit, unless it is for longer than a minute.

    The header does not say what the limit is for. The allowance refills
    steadily, so the time until it is full again gives the window.
    """
    limit = _stated(headers, "x-ratelimit-limit-requests")
    remaining = _whole(headers.get("x-ratelimit-remaining-requests"))
    reset = _duration(headers.get("x-ratelimit-reset-requests", ""))
    if remaining is None or reset is None or remaining >= limit:
        return limit
    window = reset * limit / (limit - remaining)
    # A small account's limit can be per day.
    return 0 if window > 120 else limit


def _openai(headers: Mapping[str, str]) -> RateLimits:
    """Read the limits of an OpenAI response."""
    tokens = (
        _stated(headers, "x-ratelimit-limit-tokens"),
        _stated(headers, "x-ratelimit-limit-project-tokens"),
    )
    return RateLimits(
        rpm=_openai_rpm(headers),
        tpm_sum=min((count for count in tokens if count), default=0),
    )


def _anthropic(headers: Mapping[str, str]) -> RateLimits:
    """Read the limits of an Anthropic response."""
    return RateLimits(
        rpm=_stated(headers, "anthropic-ratelimit-requests-limit"),
        tpm_in=_stated(headers, "anthropic-ratelimit-input-tokens-limit"),
        tpm_out=_stated(headers, "anthropic-ratelimit-output-tokens-limit"),
    )


def _mistral(headers: Mapping[str, str]) -> RateLimits:
    """Read the limits of a Mistral response."""
    return RateLimits(
        rpm=_stated(headers, "x-ratelimit-limit-req-minute"),
        tpm_sum=_stated(headers, "x-ratelimit-limit-tokens-minute"),
    )


_PARSERS: dict[str, Callable[[Mapping[str, str]], RateLimits]] = {
    "openai": _openai,
    "anthropic": _anthropic,
    "mistral": _mistral,
}


def read_limits(host_id: str, headers: Mapping[str, str]) -> RateLimits | None:
    """Read the limits that a response states.

    Args:
        host_id: The id of the host that answered.
        headers: The response's headers, with names in lower case.

    Returns:
        The limits, or None if nothing is stated or the host has no parser.
    """
    parser = _PARSERS.get(host_id)
    if parser is None:
        return None
    limits = parser(headers)
    return None if limits == RateLimits() else limits


# Anthropic: "Models in the same row share those limits", as Claude Opus 5.6 and 5.5 do.
# https://platform.claude.com/docs/en/api/rate-limits, read on 2026-12-28. OpenAI and
# Mistral state the limits of each model.
_SHARED_WITHIN_A_FAMILY = frozenset({"anthropic"})


def sharing(
    host_id: str,
    name: str,
    family: Collection[str],
    learned: Mapping[str, RateLimits],
) -> frozenset[str]:
    """Return the models that may use up the same limits as a model that has learned its own.

    Responses do not say which models share limits. But those that do have equal
    ones, so a model that has learned others does not. What is left can be too much,
    never too little: Claude Opus 5 and 4.8 have equal limits, and do not share them.

    Args:
        host_id: The model's host.
        name: The model's canonical name.
        family: The canonical names of the models of its family at that host.
        learned: What is learned, by canonical name.

    Returns:
        The canonical names, without the model's own; none for a host whose models
        have limits of their own.
    """
    if host_id not in _SHARED_WITHIN_A_FAMILY:
        return frozenset()
    own = learned[name]
    return frozenset(other for other in family if learned.get(other, own) == own) - {name}


def fill(learned: RateLimits, assumed: RateLimits) -> RateLimits:
    """Complete learned limits with assumed ones.

    Args:
        learned: The limits read from responses.
        assumed: The limits taken when nothing is known.

    Returns:
        The learned limits, with the assumed request limit if none was
        learned, and the assumed token limits only if no token limit was.
    """
    filled = replace(learned, rpm=learned.rpm or assumed.rpm)
    if learned.tpm_in or learned.tpm_out or learned.tpm_sum:
        return filled
    return replace(filled, tpm_in=assumed.tpm_in, tpm_out=assumed.tpm_out)
