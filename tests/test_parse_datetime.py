"""`parse_datetime`: what each kind of input becomes, in UTC and in another zone.

Every test runs twice, under host timezones on either side of UTC, so a result
that depends on the machine's local time fails one of the two runs. Expected
values are ISO strings worked out by hand; New York is UTC-4 on 2002-10-18
(daylight time) and UTC-5 in January.
"""

from __future__ import annotations

import datetime as dt
import os
import time
from collections.abc import Iterator

import pytest

pytest.importorskip("dateutil")

from emmykit.datetime_utils import parse_datetime  # noqa: E402
from tests._helpers import run_python  # noqa: E402

NY = "America/New_York"
UTC = dt.timezone.utc


@pytest.fixture(autouse=True, params=["America/Los_Angeles", "Asia/Tokyo"])
def host_timezone(request: pytest.FixtureRequest) -> Iterator[str]:
    """Run the test with the process's local timezone set to each param in turn."""
    old = os.environ.get("TZ")
    os.environ["TZ"] = request.param
    time.tzset()
    yield request.param
    if old is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = old
    time.tzset()


@pytest.mark.parametrize(
    ("given", "timezone", "expected"),
    [
        ("2002-10-18T07:00:00Z", None, "2002-10-18T07:00:00+00:00"),
        ("2002-10-18T07:00:00Z", NY, "2002-10-18T03:00:00-04:00"),
        ("2002-10-18T07:00:00+02:00", None, "2002-10-18T05:00:00+00:00"),
        ("2002-10-18", None, "2002-10-18T00:00:00+00:00"),
        ("2002-10-18", NY, "2002-10-18T00:00:00-04:00"),
        ("2002-10", None, "2002-10-01T00:00:00+00:00"),
        ("18 Oct 2002", None, "2002-10-18T00:00:00+00:00"),
        ("JD 2451545.0", None, "2000-01-01T12:00:00+00:00"),
        ("MJD 51544.5", None, "2000-01-01T12:00:00+00:00"),
        ("J2000", None, "2000-01-01T11:58:55.816000+00:00"),
        ("UNIX", NY, "1969-12-31T19:00:00-05:00"),
        (2002.0, None, "2002-01-01T00:00:00+00:00"),
        (2002.5, None, "2002-07-02T12:00:00+00:00"),
        (dt.datetime(2002, 10, 18, 7), NY, "2002-10-18T07:00:00-04:00"),
        (dt.datetime(2002, 10, 18, 7, tzinfo=UTC), NY, "2002-10-18T03:00:00-04:00"),
        (dt.date(2002, 10, 18), None, "2002-10-18T00:00:00+00:00"),
    ],
)
def test_input_kinds(given: object, timezone: str | None, expected: str) -> None:
    """A zone in the input is converted; a bare wall time takes the target zone."""
    assert parse_datetime(given, timezone=timezone).isoformat() == expected


@pytest.mark.parametrize(
    ("given", "format_str", "expected"),
    [
        (86400, "seconds", "1970-01-02T00:00:00+00:00"),
        (1, "days since 2000-01-01", "2000-01-02T00:00:00+00:00"),
        (1.5, "hours after 2000-01-01T00:00:00Z", "2000-01-01T01:30:00+00:00"),
    ],
)
def test_count_of_units_since_an_epoch(given: float, format_str: str, expected: str) -> None:
    """A number with a "units since epoch" format is that much time after the epoch."""
    assert parse_datetime(given, format_str=format_str).isoformat() == expected


@pytest.mark.parametrize(
    ("given", "format_str"),
    [
        (2451545, "JD"),
        (2451545.0, "jd"),
        (" 2451545.0 ", "JD"),
        (51544.5, "MJD"),
        ("51544.5", "mjd"),
    ],
)
def test_julian_date_named_by_the_format(given: str | float, format_str: str) -> None:
    """JD 2451545.0 is noon on 1 January 2000, and an MJD is 2400000.5 less."""
    result = parse_datetime(given, format_str=format_str)
    assert result.isoformat() == "2000-01-01T12:00:00+00:00"


def test_text_that_is_no_number_is_not_a_julian_date() -> None:
    """Fails if a calendar date is read as one although the format says JD."""
    with pytest.raises(ValueError, match=r"^Expected a JD/MJD numeric value, got '2024-01-01'$"):
        parse_datetime("2024-01-01", format_str="JD")


@pytest.mark.parametrize("format_str", ["JD", "mjd"])
@pytest.mark.parametrize("kind", ["datetime", "date", "datetime64", "Timestamp"])
def test_a_date_object_is_not_a_julian_date(kind: str, format_str: str) -> None:
    """Fails if a date object reaches the code for text, or is passed on as if no format was given."""
    given: object
    if kind == "datetime64":
        given = pytest.importorskip("numpy").datetime64("2024-01-01")
    elif kind == "Timestamp":
        given = pytest.importorskip("pandas").Timestamp("2024-01-01")
    else:
        given = getattr(dt, kind)(2024, 1, 1)
    with pytest.raises(ValueError) as raised:
        parse_datetime(given, format_str=format_str)
    assert str(raised.value) == f"Expected a JD/MJD numeric value, got {given!r}"


@pytest.mark.parametrize("given", [None, [2451545]])
def test_an_unsupported_type_is_a_type_error_for_a_julian_date_too(given: object) -> None:
    """Fails if the format JD changes which error a value of the wrong type raises."""
    with pytest.raises(TypeError, match=f"is type '{type(given).__name__}' in an unknown format"):
        parse_datetime(given, format_str="JD")


@pytest.mark.parametrize(
    ("given", "timezone", "expected"),
    [
        ("Tue, 25 Jun 2025 14:00:00 EST", None, "2025-06-25T19:00:00+00:00"),
        ("2025-06-25 14:00:00 UTC", NY, "2025-06-25T10:00:00-04:00"),
        ("Tue, 25 Jun 2025 14:00:00 GMT", NY, "2025-06-25T10:00:00-04:00"),
    ],
)
def test_named_zone_in_the_text_is_converted(given: str, timezone: str | None, expected: str) -> None:
    """A zone name the parser understands makes the time aware, so it's converted.

    Fails if only a trailing Z or numeric offset counts, and the parsed EST or
    UTC is overwritten with the target zone instead.
    """
    assert parse_datetime(given, timezone=timezone).isoformat() == expected


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("2002", "2002-01-01T00:00:00-05:00"),
        (2002, "2002-01-01T00:00:00-05:00"),
        (2002.0, "2002-01-01T00:00:00-05:00"),
        (2002.5, "2002-07-02T12:00:00-04:00"),
    ],
)
def test_year_is_read_in_the_target_zone(given: str | float, expected: str) -> None:
    """A year means midnight on 1 January in the target zone, like "2002-10" does.

    Fails if the year is taken as a UTC instant and converted, which puts
    "2002" in New York at 19:00 on 31 December 2001.
    """
    assert parse_datetime(given, timezone=NY).isoformat() == expected


def test_epoch_given_as_a_year_is_midnight_in_the_target_zone() -> None:
    """ "days since 2000" counts from midnight on 1 January 2000 in the target zone."""
    result = parse_datetime(1, timezone=NY, format_str="days since 2000")
    assert result.isoformat() == "2000-01-02T00:00:00-05:00"


def test_trailing_year_is_not_mistaken_for_an_offset() -> None:
    """ "-2002" at the end is a year, so the result is midnight UTC on any host.

    Fails under one of the two host timezones if the date is treated as having
    an offset and its naive value is then read in local time.
    """
    assert parse_datetime("18-Oct-2002").isoformat() == "2002-10-18T00:00:00+00:00"


def test_forced_conversion_reads_a_naive_value_as_utc() -> None:
    """should_convert=True on a bare wall time converts from UTC, not from local time."""
    result = parse_datetime(dt.datetime(2002, 10, 18, 7), timezone=NY, should_convert=True)
    assert result.isoformat() == "2002-10-18T03:00:00-04:00"


def test_should_convert_false_attaches_instead_of_converting() -> None:
    """The override keeps the wall time and swaps in the target zone."""
    result = parse_datetime("2002-10-18T07:00:00Z", timezone=NY, should_convert=False)
    assert result.isoformat() == "2002-10-18T07:00:00-04:00"


def test_naive_target_keeps_the_written_wall_time() -> None:
    """ "Naive" drops the zone without converting."""
    result = parse_datetime("2002-10-18T07:00:00+02:00", timezone="Naive")
    assert result.isoformat() == "2002-10-18T07:00:00"


@pytest.mark.parametrize(
    ("timezone", "expected"),
    [(None, "2002-10-18T07:00:00+00:00"), (NY, "2002-10-18T03:00:00-04:00")],
)
def test_numpy_datetime64_is_read_as_utc(timezone: str | None, expected: str) -> None:
    """A datetime64 counts from the Unix epoch in UTC, so it is converted like an instant."""
    np = pytest.importorskip("numpy")
    assert parse_datetime(np.datetime64("2002-10-18T07:00"), timezone=timezone).isoformat() == expected


@pytest.mark.parametrize(
    ("tz", "timezone", "expected"),
    [(None, None, "2002-10-18T07:00:00+00:00"), ("UTC", NY, "2002-10-18T03:00:00-04:00")],
)
def test_pandas_timestamp_keeps_its_time_and_zone(
    tz: str | None, timezone: str | None, expected: str
) -> None:
    """The docstring's own example: a Timestamp keeps its time of day.

    Fails if the Timestamp, a `datetime.date` subclass, is taken for a plain
    date and cut to midnight with its zone dropped.
    """
    pd = pytest.importorskip("pandas")
    stamp = pd.Timestamp("2002-10-18 07:00:00", tz=tz)
    assert parse_datetime(stamp, timezone=timezone).isoformat() == expected


@pytest.mark.parametrize(
    ("kind", "number", "format_str", "expected"),
    [
        ("int16", 2002, None, "2002-01-01T00:00:00-05:00"),
        ("uint32", 2002, None, "2002-01-01T00:00:00-05:00"),
        ("float32", 2002.5, None, "2002-07-02T12:00:00-04:00"),
        ("longdouble", 2002.5, None, "2002-07-02T12:00:00-04:00"),
        ("int64", 1, "days since 2000", "2000-01-02T00:00:00-05:00"),
        ("float32", 1.5, "days since 2000", "2000-01-02T12:00:00-05:00"),
        ("int64", 2451545, "JD", "2000-01-01T07:00:00-05:00"),
        ("float32", 51544.5, "MJD", "2000-01-01T07:00:00-05:00"),
    ],
)
def test_numpy_number_is_read_like_a_plain_one(
    kind: str, number: float, format_str: str | None, expected: str
) -> None:
    """Fails if only float64, the one NumPy number that is a Python float, is accepted.

    Each number is held exactly by its type, so none of the results is rounded.
    """
    given = getattr(pytest.importorskip("numpy"), kind)(number)
    assert parse_datetime(given, timezone=NY, format_str=format_str).isoformat() == expected


@pytest.mark.parametrize("format_str", [None, "days since 2000", "JD"])
def test_numpy_timedelta64_is_not_a_number(format_str: str | None) -> None:
    """Fails if 5 days are read as the year 5: NumPy derives timedelta64 from its integers."""
    given = pytest.importorskip("numpy").timedelta64(5, "D")
    with pytest.raises(TypeError, match="is type 'timedelta64' in an unknown format"):
        parse_datetime(given, format_str=format_str)


@pytest.mark.parametrize("format_str", [None, "days since 2000", "JD"])
def test_numpy_nan_is_a_value_error_like_a_plain_nan(format_str: str | None) -> None:
    """Fails if a missing value of a float32 array becomes a date, or is called an unknown type."""
    given = pytest.importorskip("numpy").float32("nan")
    with pytest.raises(ValueError, match="cannot convert float NaN to integer"):
        parse_datetime(given, format_str=format_str)


def test_a_plain_number_needs_no_numpy() -> None:
    """Fails if looking for NumPy numbers makes NumPy, an optional dependency, required."""
    result = run_python(
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "from emmykit import parse_datetime\n"
        "print(parse_datetime(2002).isoformat())\n"
        "try:\n"
        "    parse_datetime([2002])\n"
        "except TypeError as error:\n"
        "    print('unknown format' in str(error))\n"
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["2002-01-01T00:00:00+00:00", "True"]


def test_numpy_datetime64_with_naive_target_keeps_its_utc_wall_time() -> None:
    """ "Naive" gives the datetime64's own (UTC) wall time on any host.

    Fails under both host timezones if the timestamp is turned into local time.
    """
    np = pytest.importorskip("numpy")
    result = parse_datetime(np.datetime64("2002-10-18T07:00"), timezone="Naive")
    assert result.isoformat() == "2002-10-18T07:00:00"


def test_unparseable_string_raises_value_error() -> None:
    """A string no parser understands is a ValueError naming it."""
    with pytest.raises(ValueError, match="garbage!!"):
        parse_datetime("garbage!!")


def test_unparseable_epoch_raises_value_error_naming_it() -> None:
    """A bad epoch in the format string is a ValueError that quotes it.

    Fails with UnboundLocalError if the message refers to the epoch that failed
    to parse instead of the text it came from.
    """
    with pytest.raises(ValueError, match="Invalid epoch 'notadate'"):
        parse_datetime(5, format_str="days since notadate")


def test_unsupported_type_raises_type_error() -> None:
    """An object that isn't a date of any kind is a TypeError."""
    with pytest.raises(TypeError):
        parse_datetime(object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("given", "timezone", "format_str"),
    [
        (2002, None, "JD"),  # 2002 days after 4713 BC
        (3e6, None, "MJD"),  # 8213 years after 1858
        ("JD 2002", None, None),
        (1e10, None, "days since 1990"),
        (float("-inf"), None, "days"),
        pytest.param(10**400, None, None, id="too large for a float"),
        (dt.datetime(9999, 12, 31, 23, tzinfo=UTC), "Asia/Tokyo", None),
        ("0001-01-01T00:00:00+05:00", None, None),
        ("25 Jun 99999999999999999999", None, None),
    ],
)
def test_a_date_that_datetime_cannot_hold_is_a_value_error(
    given: object, timezone: str | None, format_str: str | None
) -> None:
    """Fails if Python's OverflowError comes through, which `except ValueError` does not catch."""
    with pytest.raises(ValueError) as raised:
        parse_datetime(given, timezone=timezone, format_str=format_str)
    named = repr(given) if format_str is None else f"{given!r} with format {format_str!r}"
    assert str(raised.value).startswith(f"Failed to convert {named} to a datetime")
    assert "years 1 to 9999" in str(raised.value)


def test_an_epoch_that_datetime_cannot_hold_is_named_as_the_epoch() -> None:
    """Fails if the message blames the number, which is fine, or nothing at all."""
    with pytest.raises(ValueError, match="^Invalid epoch 'JD 2002' in format string 'days since JD 2002': "):
        parse_datetime(1, format_str="days since JD 2002")


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (-62135596800, "0001-01-01T00:00:00+00:00"),
        (253402300799, "9999-12-31T23:59:59+00:00"),
    ],
)
def test_the_first_and_last_second_of_datetime_are_read(seconds: int, expected: str) -> None:
    """Fails if a range check refuses a date that `datetime` can hold."""
    assert parse_datetime(seconds, format_str="seconds").isoformat() == expected


@pytest.mark.parametrize("format_str", [None, "JD"])
@pytest.mark.parametrize("kind", ["datetime64", "datetime64[ns]", "pandas"])
def test_a_missing_date_is_a_value_error(kind: str, format_str: str | None) -> None:
    """Fails if NaT is read as a date: its bits stand for 21 September 1677."""
    given: object
    if kind == "pandas":
        given = pytest.importorskip("pandas").NaT
    else:
        given = pytest.importorskip("numpy").array(["NaT"], dtype="datetime64[ns]" if "ns" in kind else "datetime64[D]")[0]
    with pytest.raises(ValueError, match="^The date is missing: NaT can't be converted to a datetime$"):
        parse_datetime(given, format_str=format_str)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0001-01-01", "0001-01-01T00:00:00+00:00"),
        ("1600-02-29T12:00", "1600-02-29T12:00:00+00:00"),
        ("2300-01-01T00:00:00.123456", "2300-01-01T00:00:00.123456+00:00"),
        ("9999-12-31T23:59:59.999999", "9999-12-31T23:59:59.999999+00:00"),
    ],
)
def test_numpy_datetime64_of_any_year_of_datetime(text: str, expected: str) -> None:
    """Fails if only the years 1677 to 2262, which fit in nanoseconds, are read."""
    given = pytest.importorskip("numpy").datetime64(text)
    assert parse_datetime(given).isoformat() == expected


@pytest.mark.parametrize("text", ["10000-01-01", "0000-12-31", "-4712-01-01"])
def test_numpy_datetime64_outside_datetime_is_a_value_error(text: str) -> None:
    """Fails if a year that `datetime` cannot hold comes back as a number or another year."""
    given = pytest.importorskip("numpy").datetime64(text)
    with pytest.raises(ValueError, match="years 1 to 9999"):
        parse_datetime(given)


class _Moment(dt.datetime):
    """A datetime of another package, such as pendulum or freezegun."""


@pytest.mark.parametrize(
    ("tz", "expected"),
    [(None, "2002-10-18T07:00:00-04:00"), (UTC, "2002-10-18T03:00:00-04:00")],
)
def test_a_subclass_of_datetime_is_read_like_a_datetime(tz: dt.tzinfo | None, expected: str) -> None:
    """Fails if only `datetime` itself is accepted, or the subclass is cut to a date at midnight."""
    assert parse_datetime(_Moment(2002, 10, 18, 7, tzinfo=tz), timezone=NY).isoformat() == expected


def test_each_failed_attempt_has_its_own_line() -> None:
    """Fails if the first attempt runs on from the sentence before it, as "(UTC).Failed"."""
    with pytest.raises(ValueError) as raised:
        parse_datetime("banana")
    lines = str(raised.value).splitlines()
    assert lines[0].endswith("in the specified timezone (UTC).")
    assert [line.split(":")[0] for line in lines[1:]] == [
        "Failed to parse 'banana' as an RFC 2822 date",
        "Failed to parse 'banana' as an ISO8601 date",
        "Failed to parse 'banana' as a free-form date string",
        "Please check the input format and try again.",
    ]


@pytest.mark.parametrize("format_str", ["days since 1990", "%Y"])
def test_a_date_object_needs_no_format(format_str: str) -> None:
    """Fails if a column that mixes dates and numbers can't be read with one format."""
    given = dt.datetime(2002, 10, 18, 7)
    assert parse_datetime(given, format_str=format_str).isoformat() == "2002-10-18T07:00:00+00:00"
