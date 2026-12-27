"""The most that may be sent in a minute, and where that figure comes from."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal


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
        scope: Whose requests count: those of all the provider's models, or the model's own.
    """

    limits: RateLimits
    source: Literal["config", "learned", "assumed", "none"]
    scope: Literal["provider", "model"]
