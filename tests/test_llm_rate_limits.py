"""Rate limits read from the headers of a provider's response."""

from __future__ import annotations

import pytest

from emmykit.llm.rate_limits import RateLimits, fill, read_limits

# Made-up figures.
OPENAI = {
    "x-ratelimit-limit-requests": "600",
    "x-ratelimit-remaining-requests": "599",
    "x-ratelimit-reset-requests": "100ms",
    "x-ratelimit-limit-tokens": "70000",
}
ANTHROPIC = {
    "anthropic-ratelimit-requests-limit": "70",
    "anthropic-ratelimit-tokens-limit": "44000",
    "anthropic-ratelimit-input-tokens-limit": "35000",
    "anthropic-ratelimit-output-tokens-limit": "9000",
}
MISTRAL = {
    "x-ratelimit-limit-req-minute": "90",
    "x-ratelimit-limit-tokens-minute": "65000",
}


def _requests(limit: str, remaining: str, reset: str) -> dict[str, str]:
    """OpenAI's three request headers."""
    return {
        "x-ratelimit-limit-requests": limit,
        "x-ratelimit-remaining-requests": remaining,
        "x-ratelimit-reset-requests": reset,
    }


@pytest.mark.parametrize(
    ("host_id", "headers", "expected"),
    [
        ("openai", OPENAI, RateLimits(rpm=600, tpm_sum=70_000)),
        ("anthropic", ANTHROPIC, RateLimits(rpm=70, tpm_in=35_000, tpm_out=9_000)),
        ("mistral", MISTRAL, RateLimits(rpm=90, tpm_sum=65_000)),
        ("groq", OPENAI, None),
        ("openai", {}, None),
        ("anthropic", OPENAI, None),
    ],
)
def test_each_provider_states_its_limits(
    host_id: str, headers: dict[str, str], expected: RateLimits | None
) -> None:
    """Fails if a header is misnamed, lands in the wrong field, or another host's parser is used."""
    assert read_limits(host_id, headers) == expected


@pytest.mark.parametrize(
    ("project", "expected"),
    [("20000", 20_000), ("90000", 70_000), ("unlimited", 70_000)],
)
def test_a_smaller_project_limit_holds(project: str, expected: int) -> None:
    """Fails if the project limit is ignored, always preferred, or counted as 0 when unreadable."""
    headers = {**OPENAI, "x-ratelimit-limit-project-tokens": project}

    assert read_limits("openai", headers) == RateLimits(rpm=600, tpm_sum=expected)


def test_a_project_limit_alone_holds() -> None:
    """Fails if the smaller of the two is 0 whenever one of them is missing."""
    headers = {"x-ratelimit-limit-project-tokens": "20000"}

    assert read_limits("openai", headers) == RateLimits(tpm_sum=20_000)


def test_a_request_limit_per_day_is_not_taken_for_one_per_minute() -> None:
    """Fails if the window is not worked out: 432 s for 1 of 200 requests is 86,400 s."""
    headers = {**OPENAI, **_requests("200", "199", "7m12s")}

    assert read_limits("openai", headers) == RateLimits(tpm_sum=70_000)


def test_only_a_request_limit_per_day_is_nothing_stated() -> None:
    """Fails if a response with nothing per minute gives all-zero limits, not None."""
    assert read_limits("openai", _requests("200", "199", "7m12s")) is None


@pytest.mark.parametrize(
    ("limit", "remaining", "reset", "rpm"),
    [
        # 1.2 s x 100 = 120 s: still a minute.
        ("100", "99", "1.2s", 100),
        # 1.201 s x 100 = 120.1 s: no longer one.
        ("100", "99", "1.201s", 0),
        # 30 s x 200 / 100 = 60 s; without the division it would be 6,000 s.
        ("200", "100", "30s", 200),
        # 90 s x 1000 / 500 = 180 s; the reset alone would pass as a minute.
        ("1000", "500", "90s", 0),
        # Nothing remaining is a count, not a missing header: 82,800 s.
        ("200", "0", "23h0m0s", 0),
        # (1 s + 500 ms) x 100 = 150 s; either part alone would pass as a minute.
        ("100", "99", "1s500ms", 0),
        # 500 ms x 200 = 100 s; read as minutes it would be far over.
        ("200", "199", "500ms", 200),
        # 1 m x 3 / 1 = 180 s; read as 1 s or 1 ms it would pass.
        ("3", "2", "1m", 0),
        # 1 h x 1 / 1 = 3,600 s.
        ("1", "0", "1h", 0),
        # A window beyond any float is still over 120 s.
        ("200", "199", "9" * 5000 + "s", 0),
    ],
)
def test_the_window_decides_whether_a_request_limit_is_per_minute(
    limit: str, remaining: str, reset: str, rpm: int
) -> None:
    """Fails on a wrong unit, formula or boundary at 120 s."""
    headers = {
        **_requests(limit, remaining, reset),
        "x-ratelimit-limit-tokens": "70000",
    }

    assert read_limits("openai", headers) == RateLimits(rpm=rpm, tpm_sum=70_000)


@pytest.mark.parametrize(
    "changed",
    [
        {"x-ratelimit-reset-requests": None},
        {"x-ratelimit-reset-requests": "soon"},
        {"x-ratelimit-reset-requests": "7m12s later"},
        {"x-ratelimit-reset-requests": ""},
        {"x-ratelimit-reset-requests": "\u0667m"},
        {"x-ratelimit-remaining-requests": None},
        {"x-ratelimit-remaining-requests": "many"},
        {"x-ratelimit-remaining-requests": "600"},
        {"x-ratelimit-remaining-requests": "601"},
    ],
)
def test_a_window_that_cannot_be_worked_out_is_a_minute(
    changed: dict[str, str | None],
) -> None:
    """Fails if a missing or odd header raises, divides by 0, or drops the limit."""
    # With all three headers readable this is a limit per day.
    merged = {**_requests("600", "599", "7m12s"), **changed}
    headers = {name: value for name, value in merged.items() if value is not None}

    assert read_limits("openai", headers) == RateLimits(rpm=600)


@pytest.mark.parametrize(
    "value",
    [
        "0",
        "-1",
        "",
        "unlimited",
        "1.5",
        "+5",
        "70_000",
        "\u0667\u0660",  # Arabic-Indic digits
        "\u00b2",  # superscript two: isdigit() is true, int() raises
        "9223372036854775808",  # 2**63, one more than SQLite holds
        "9" * 5000,  # more digits than int() takes
    ],
)
def test_a_value_that_is_no_limit_is_not_stated(value: str) -> None:
    """Fails if such a value raises or becomes a limit."""
    headers = {**OPENAI, "x-ratelimit-limit-tokens": value}

    assert read_limits("openai", headers) == RateLimits(rpm=600)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (" 70000\t", 70_000),
        ("9223372036854775807", 9_223_372_036_854_775_807),
        ("0" * 5000 + "7", 7),
    ],
)
def test_an_unusual_whole_number_is_read(value: str, expected: int) -> None:
    """Fails if spaces, the largest SQLite integer or leading zeros lose a limit or raise."""
    headers = {"x-ratelimit-limit-tokens": value}

    assert read_limits("openai", headers) == RateLimits(tpm_sum=expected)


@pytest.mark.parametrize(
    ("learned", "expected"),
    [
        (RateLimits(rpm=600), RateLimits(600, 30_000, 8_000)),
        (RateLimits(tpm_sum=70_000), RateLimits(rpm=50, tpm_sum=70_000)),
        (RateLimits(tpm_in=35_000), RateLimits(rpm=50, tpm_in=35_000)),
        (RateLimits(tpm_out=9_000), RateLimits(rpm=50, tpm_out=9_000)),
        (RateLimits(), RateLimits(50, 30_000, 8_000)),
    ],
)
def test_what_was_not_learned_is_assumed(
    learned: RateLimits, expected: RateLimits
) -> None:
    """Fails if token fields are filled one by one, or an assumed figure replaces a learned one."""
    assert fill(learned, RateLimits(50, 30_000, 8_000)) == expected
