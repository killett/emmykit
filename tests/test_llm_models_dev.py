"""Tests for reading models.dev data into the LLM catalogue."""

from __future__ import annotations

import json
from typing import Any

import pytest

from emmykit.llm.catalogue import CatalogueEntry, HostInfo
from emmykit.llm.models_dev import (
    CatalogueDataError,
    parse_catalogue_file,
    reduce_models_dev,
    validate_catalogue_file,
)
from tests._llm_samples import FETCHED, models_dev_sample, sample_catalogue


def _reduced() -> dict[str, Any]:
    """The whole sample in the catalogue file format."""
    return reduce_models_dev(models_dev_sample(), fetched_at=FETCHED)


def _keep_rows(data: dict[str, Any], count: int) -> None:
    """Drop rows from a file until ``count`` remain, at least one per host."""
    total = sum(len(host["models"]) for host in data["hosts"].values())
    for host in data["hosts"].values():
        while total > count and len(host["models"]) > 1:
            host["models"].popitem()
            total -= 1
    assert total == count


def test_the_file_has_the_version_3_layout() -> None:
    """Fails if a key is renamed or dropped, which would break cache and snapshot."""
    data = reduce_models_dev(models_dev_sample(), fetched_at=FETCHED, etag='"abc"')
    assert {key: data[key] for key in ("format", "source", "fetched_at", "etag")} == {
        "format": 3,
        "source": "models.dev",
        "fetched_at": "2026-12-24T12:00:00+00:00",
        "etag": '"abc"',
    }
    openai = data["hosts"]["openai"]
    assert {key: value for key, value in openai.items() if key != "models"} == {
        "name": "OpenAI",
        "env": ["OPENAI_API_KEY"],
        "api": None,
        "openai_compatible": False,
    }
    assert openai["models"]["gpt-6-sol"] == {
        "name": "GPT-6 Sol",
        "family": "gpt-sol",
        "canonical": "openai/gpt-6-sol",
        "release_date": "2026-06-01",
        "context": 1_000_000,
        "max_input": None,
        "max_output": 64_000,
        "price_input": pytest.approx(5e-06),
        "price_output": pytest.approx(2e-05),
        "price_tiers": [],
        "type": None,
        "status": None,
        "temperature": True,
        "open_weights": False,
        "output": ["text"],
    }


def _tier(size: object, **prices: object) -> dict[str, Any]:
    """Word a price tier as models.dev does, in USD per million tokens."""
    return {**prices, "cache_read": 0.1, "tier": {"type": "context", "size": size}}


def _with_tiers(tiers: object) -> dict[str, Any]:
    """Reduce the sample with these tiers for gpt-6-sol."""
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-6-sol"]["cost"]["tiers"] = tiers
    return reduce_models_dev(sample, fetched_at=FETCHED)


def test_the_prices_of_long_prompts_survive_the_file() -> None:
    """Fails if tiers are dropped, stay per million, or come back from a cache changed."""
    data = _with_tiers([_tier(272_000, input=10, output=30)])
    stored = json.loads(json.dumps(data))
    row = parse_catalogue_file(stored, layer="cache").resolve("openai/gpt-6-sol")
    [tier] = row.price_tiers
    assert tier.above == 272_000
    assert (tier.input, tier.output) == pytest.approx((1e-05, 3e-05))


@pytest.mark.parametrize(
    "tiers",
    [
        None,
        "tiers",
        {"input": 10},
        [None],
        [_tier(None, input=10, output=30)],
        [_tier(True, input=10, output=30)],
        [_tier(0, input=10, output=30)],
        [_tier(272_000, input=10)],
        [_tier(272_000, input=-1, output=30)],
        [_tier(272_000, input=0, output=30)],
        [{"input": 10, "output": 30}],
        [{"input": 10, "output": 30, "tier": {"type": "hour", "size": 20}}],
    ],
)
def test_a_tier_that_cannot_be_read_is_left_out(tiers: object) -> None:
    """Fails if a broken tier stops the download, or prices a request at nothing."""
    row = parse_catalogue_file(_with_tiers(tiers), layer="memory").resolve(
        "openai/gpt-6-sol"
    )
    assert row.price_tiers == ()
    assert row.price_known


@pytest.mark.parametrize("tiers", [None, 4, [4], [{"above": 9}], [{"input": 1}]])
def test_a_cache_file_with_a_broken_tier_is_still_read(tiers: object) -> None:
    """Fails if the parser trusts the tiers of a cache file."""
    data = _reduced()
    data["hosts"]["openai"]["models"]["gpt-6-sol"]["price_tiers"] = tiers
    row = parse_catalogue_file(data, layer="cache").resolve("openai/gpt-6-sol")
    assert row.price_tiers == ()


def test_prices_become_dollars_per_token_and_a_missing_cost_is_none() -> None:
    """Fails if prices stay per million, or a missing cost is read as zero."""
    models = _reduced()["hosts"]["openai"]["models"]
    assert models["gpt-6-sol"]["price_input"] == pytest.approx(5e-06)
    assert models["gpt-6-sol"]["price_output"] == pytest.approx(2e-05)
    assert models["gpt-free"]["price_input"] is None
    assert models["gpt-free"]["price_output"] is None


def test_family_labs_use_every_host_even_when_reducing_a_subset() -> None:
    """Fails if the map is built from the selected hosts.

    The only canonical gpt-mini row is on the mirror.
    """
    data = reduce_models_dev(models_dev_sample(), fetched_at=FETCHED, hosts=["openai"])
    assert list(data["hosts"]) == ["openai"]
    assert data["family_labs"]["gpt-mini"] == "openai"
    assert data["family_labs"]["mistral-small"] == "mistral"
    assert "mystery" not in data["family_labs"]
    assert "text-embedding" not in data["family_labs"]


def test_a_family_seen_with_two_labs_is_left_out() -> None:
    """Fails if the first or last lab seen wins for an ambiguous family."""
    sample = models_dev_sample()
    sample["mirror"]["models"]["gpt-mini-clone"] = {
        **sample["mirror"]["models"]["gpt-5-mini-turbo"],
        "id": "gpt-mini-clone",
        "canonical_model_id": "otherlab/gpt-mini-clone",
    }
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    assert "gpt-mini" not in data["family_labs"]


def test_lab_comes_from_the_canonical_id_then_the_family_else_unknown() -> None:
    """Fails if the family outranks the canonical id, or a lab is guessed."""
    catalogue = sample_catalogue()

    def lab(name: str) -> tuple[str | None, str | None]:
        row = catalogue.resolve(name)
        return row.lab, row.lab_source

    assert lab("mistral/deepseek-v4-1-flash-1017") == ("deepseek", "canonical")
    # No canonical id; family gpt-mini.
    assert lab("openai/gpt-5-mini") == ("openai", "family")
    assert lab("mirror/mystery-1") == (None, None)


def test_a_canonical_id_without_a_lab_prefix_names_no_lab() -> None:
    """Fails if a bare canonical id is taken to be the name of a lab."""
    sample = models_dev_sample()
    sample["mirror"]["models"]["mystery-1"]["canonical_model_id"] = "mystery-1"
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    row = parse_catalogue_file(data, layer="memory").resolve("mirror/mystery-1")
    assert (row.lab, row.lab_source) == (None, None)
    assert "mystery" not in data["family_labs"]


def test_parse_carries_host_and_row_fields() -> None:
    """Fails if a field is dropped or mapped to the wrong attribute."""
    catalogue = sample_catalogue()
    assert catalogue.hosts["mirror"] == HostInfo(
        id="mirror",
        name="Mirror",
        env=("MIRROR_API_KEY",),
        api="https://mirror.example/v1",
        openai_compatible=True,
    )
    row = catalogue.resolve("anthropic/claude-sonnet-5-6")
    assert (row.host, row.model_id) == ("anthropic", "claude-sonnet-5-6")
    assert (row.display_name, row.family) == ("Claude Sonnet 5.6", "claude-sonnet")
    assert row.canonical == "anthropic/claude-sonnet-5-6"
    assert (row.context, row.max_output) == (1_000_000, 64_000)
    assert (row.price_input, row.price_output) == (
        pytest.approx(2e-06),
        pytest.approx(1e-05),
    )
    assert (row.accepts_temperature, row.open_weights) == (False, False)
    assert row.release_date == "2026-06-01"
    assert row.output_modalities == ("text",)
    assert catalogue.resolve("openai/gpt-4o").is_deprecated
    assert not catalogue.resolve("openai/text-embedding-3-small").is_chat
    assert catalogue.fetched_at == FETCHED
    assert catalogue.layer == "memory"
    assert catalogue.family_labs["gpt-mini"] == "openai"


def test_a_file_read_back_from_json_parses_the_same() -> None:
    """Fails if the file holds values JSON cannot carry unchanged."""
    data = _reduced()
    reread = json.loads(json.dumps(data))
    assert reread == data
    assert parse_catalogue_file(reread, layer="memory") == sample_catalogue()


def test_a_bad_field_becomes_none_instead_of_failing_the_whole_file() -> None:
    """Fails if one malformed row raises, or spoils its neighbours."""
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-6-luna"]["limit"] = "big"
    sample["openai"]["models"]["gpt-6-luna"]["cost"] = {
        "input": "cheap",
        "output": None,
    }
    sample["openai"]["models"]["junk"] = "not a row"
    models = reduce_models_dev(sample, fetched_at=FETCHED)["hosts"]["openai"]["models"]
    assert "junk" not in models
    luna = models["gpt-6-luna"]
    assert (luna["context"], luna["price_input"]) == (None, None)
    assert models["gpt-6-sol"]["context"] == 1_000_000


@pytest.mark.parametrize("value", [True, 0, -5, 1.5, "200000", None])
def test_a_limit_that_is_not_a_positive_integer_is_unknown(value: Any) -> None:
    """Fails if a bool, zero, negative, float or string passes as a limit."""
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-6-sol"]["limit"] = {
        "context": value,
        "output": value,
    }
    row = reduce_models_dev(sample, fetched_at=FETCHED)["hosts"]["openai"]["models"]
    assert (row["gpt-6-sol"]["context"], row["gpt-6-sol"]["max_output"]) == (None, None)


def _parsed_luna(limit: dict[str, Any]) -> CatalogueEntry:
    """The sample's gpt-6-luna, read with the given models.dev limits."""
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-6-luna"]["limit"] = limit
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    return parse_catalogue_file(data, layer="memory").resolve("openai/gpt-6-luna")


def test_the_input_limit_is_kept() -> None:
    """Fails if ``limit.input`` is dropped, or confused with another limit."""
    row = _parsed_luna({"context": 1_050_000, "input": 922_000, "output": 128_000})
    assert (row.context, row.max_input, row.max_output) == (
        1_050_000,
        922_000,
        128_000,
    )


@pytest.mark.parametrize(
    "stated",
    [{}, {"input": 0}, {"input": -1}, {"input": "many"}],
    ids=["missing", "zero", "negative", "string"],
)
def test_a_row_without_an_input_limit_has_none(stated: dict[str, Any]) -> None:
    """Fails if the context stands in for the input limit, or a bad value passes."""
    row = _parsed_luna({"context": 1_050_000, "output": 128_000, **stated})
    assert row.max_input is None


@pytest.mark.parametrize("earlier", [1, 2])
def test_a_file_of_an_earlier_format_is_refused(earlier: int) -> None:
    """Fails if a cache without input limits, or prices of long prompts, stays in use."""
    data = _reduced()
    data["format"] = earlier
    with pytest.raises(
        CatalogueDataError, match=f"Unsupported catalogue format: {earlier}"
    ):
        validate_catalogue_file(data)


@pytest.mark.parametrize(
    "value", [True, -1.0, "5", None, float("nan"), float("inf"), 10**400]
)
def test_a_price_that_is_not_a_non_negative_number_is_unknown(value: Any) -> None:
    """Fails if a bool, negative or non-finite value passes as a price."""
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-6-sol"]["cost"] = {"input": value, "output": 0}
    row = reduce_models_dev(sample, fetched_at=FETCHED)["hosts"]["openai"]["models"]
    assert row["gpt-6-sol"]["price_input"] is None
    assert row["gpt-6-sol"]["price_output"] == 0.0


def test_wrongly_typed_text_flags_and_modalities_are_unknown() -> None:
    """Fails if a value of the wrong type reaches the file or the parsed row."""
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-6-sol"].update(
        name=7,
        family=["x"],
        canonical_model_id=3,
        release_date=2026,
        type=False,
        status=1,
        temperature="yes",
        open_weights=0,
        modalities={"output": "text"},
    )
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    stored = data["hosts"]["openai"]["models"]["gpt-6-sol"]
    unknown = (
        "name",
        "family",
        "release_date",
        "temperature",
        "open_weights",
        "output",
    )
    assert {key: stored[key] for key in unknown} == dict.fromkeys(unknown)
    row = parse_catalogue_file(data, layer="memory").resolve("openai/gpt-6-sol")
    # The id stands in for a missing name; unknown output is not assumed to be text.
    assert row.display_name == "gpt-6-sol"
    assert row.output_modalities == ()


def test_a_malformed_provider_does_not_stop_the_others() -> None:
    """Fails if a junk provider or model list raises, or junk host fields pass."""
    sample = models_dev_sample()
    sample["junk"] = "not a provider"
    sample["mirror"].update(name=None, env="MIRROR_API_KEY", api=5)
    sample["anthropic"]["models"] = []
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    assert "junk" not in data["hosts"]
    assert data["hosts"]["anthropic"]["models"] == {}
    assert len(data["hosts"]["openai"]["models"]) == 6
    host = parse_catalogue_file(data, layer="memory").hosts["mirror"]
    assert (host.name, host.env, host.api) == ("mirror", (), None)


def test_parsing_a_file_edited_to_hold_bad_values_reads_them_as_unknown() -> None:
    """Fails if the parser trusts a cache file's value types."""
    data = _reduced()
    data["fetched_at"] = "yesterday"
    data["hosts"]["openai"]["models"]["gpt-6-sol"].update(
        context="big", price_input=-1, output=None
    )
    data["hosts"]["openai"]["models"]["junk"] = 4
    catalogue = parse_catalogue_file(data, layer="cache")
    row = catalogue.resolve("openai/gpt-6-sol")
    assert (row.context, row.price_input, row.output_modalities) == (None, None, ())
    assert "openai/junk" not in catalogue.entries
    assert catalogue.fetched_at is None
    assert catalogue.layer == "cache"


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("format", "format"),
        ("no_mistral", "mistral"),
        ("empty_openai", "openai"),
        ("hosts_list", "hosts"),
        ("family_labs_list", "family_labs"),
    ],
)
def test_validation_rejects_a_damaged_file(damage: str, message: str) -> None:
    """Fails if that check is missing and a damaged file would replace a good one."""
    data = _reduced()
    if damage == "format":
        data["format"] = 99
    elif damage == "no_mistral":
        del data["hosts"]["mistral"]
    elif damage == "empty_openai":
        data["hosts"]["openai"]["models"] = {}
    elif damage == "hosts_list":
        data["hosts"] = list(data["hosts"])
    else:
        data["family_labs"] = list(data["family_labs"])
    with pytest.raises(CatalogueDataError, match=message):
        validate_catalogue_file(data)


def test_validation_requires_only_the_hosts_it_is_told_to() -> None:
    """Fails if ``required_hosts`` is ignored in favour of the default."""
    data = reduce_models_dev(models_dev_sample(), fetched_at=FETCHED, hosts=["openai"])
    validate_catalogue_file(data, required_hosts=["openai"])
    with pytest.raises(CatalogueDataError, match="mirror"):
        validate_catalogue_file(data, required_hosts=["mirror"])


def test_validation_rejects_a_file_that_lost_most_of_its_rows() -> None:
    """Fails if a truncated download can replace a complete file."""
    good = _reduced()
    small = _reduced()
    for host in small["hosts"].values():
        host["models"] = dict(list(host["models"].items())[:1])  # 4 rows of 16
    with pytest.raises(CatalogueDataError, match="rows"):
        validate_catalogue_file(small, previous=good)
    validate_catalogue_file(good, previous=good)  # unchanged size is fine


def test_exactly_half_the_previous_rows_is_still_accepted() -> None:
    """Fails if the row threshold is off by one in either direction."""
    good = _reduced()
    half = _reduced()
    _keep_rows(half, 8)
    validate_catalogue_file(half, previous=good)
    under = _reduced()
    _keep_rows(under, 7)
    with pytest.raises(CatalogueDataError, match="rows"):
        validate_catalogue_file(under, previous=good)


@pytest.mark.parametrize(
    "canonical", ["deepseek-r9", 7, "/x", "deepseek/", "", ["openai/gpt-5-mini"]]
)
def test_an_unreadable_canonical_id_does_not_fall_back_to_the_family(
    canonical: Any,
) -> None:
    """Fails if a lab the source may have named is replaced by the family's lab."""
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-5-mini"]["canonical_model_id"] = canonical
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    assert data["family_labs"]["gpt-mini"] == "openai"
    row = parse_catalogue_file(data, layer="memory").resolve("openai/gpt-5-mini")
    assert (row.lab, row.lab_source) == (None, None)


def test_a_null_canonical_id_still_falls_back_to_the_family() -> None:
    """Fails if an explicit null is treated as an unreadable id."""
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-5-mini"]["canonical_model_id"] = None
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    row = parse_catalogue_file(data, layer="memory").resolve("openai/gpt-5-mini")
    assert (row.lab, row.lab_source) == ("openai", "family")


def test_a_canonical_id_without_a_model_is_no_evidence_for_its_family() -> None:
    """Fails if ``"lab/"`` adds a second lab to a family and empties its mapping."""
    sample = models_dev_sample()
    sample["mirror"]["models"]["mystery-1"].update(
        family="gpt-mini", canonical_model_id="otherlab/"
    )
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    assert data["family_labs"]["gpt-mini"] == "openai"


@pytest.mark.parametrize("kind", [7, False, ["embedding"], {"kind": "chat"}])
def test_an_unreadable_type_is_not_a_chat_row(kind: Any) -> None:
    """Fails if a type that cannot be read is taken as absent, meaning chat."""
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-6-sol"]["type"] = kind
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    row = parse_catalogue_file(data, layer="memory").resolve("openai/gpt-6-sol")
    assert not row.is_chat


@pytest.mark.parametrize("status", [1, True, ["deprecated"], {}])
def test_an_unreadable_status_is_treated_as_deprecated(status: Any) -> None:
    """Fails if a status that cannot be read leaves the row a default candidate."""
    sample = models_dev_sample()
    sample["openai"]["models"]["gpt-6-sol"]["status"] = status
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    row = parse_catalogue_file(data, layer="memory").resolve("openai/gpt-6-sol")
    assert row.is_deprecated


def test_parsing_reads_unreadable_values_in_a_file_the_same_way() -> None:
    """Fails if the parser turns a hand-damaged value back into "absent"."""
    data = _reduced()
    data["hosts"]["openai"]["models"]["gpt-5-mini"].update(
        canonical=7, type=7, status=7
    )
    row = parse_catalogue_file(data, layer="cache").resolve("openai/gpt-5-mini")
    assert (row.lab, row.is_chat, row.is_deprecated) == (None, False, True)


@pytest.mark.parametrize("key", ["canonical_model_id", "family"])
def test_validation_rejects_a_download_that_yields_no_family_labs(key: str) -> None:
    """Fails if an upstream rename that empties the lab map replaces a good file."""
    sample = models_dev_sample()
    for provider in sample.values():
        for row in provider["models"].values():
            row.pop(key, None)
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    with pytest.raises(CatalogueDataError, match="family_labs"):
        validate_catalogue_file(data, previous=_reduced())


@pytest.mark.parametrize("host_id", ["openai", "anthropic", "mistral"])
@pytest.mark.parametrize(
    ("key", "field"),
    [("limit", "context"), ("cost", "price"), ("modalities", "text output")],
)
def test_validation_rejects_a_required_host_that_lost_a_field(
    host_id: str, key: str, field: str
) -> None:
    """Fails if an upstream key rename replaces a good file with unusable rows."""
    sample = models_dev_sample()
    for row in sample[host_id]["models"].values():
        row.pop(key, None)
    data = reduce_models_dev(sample, fetched_at=FETCHED)
    with pytest.raises(CatalogueDataError, match=f"{host_id}.*{field}"):
        validate_catalogue_file(data, previous=_reduced())


@pytest.mark.parametrize(
    ("stored", "bad", "field"),
    [
        ("context", None, "context"),
        ("price_input", None, "price"),
        ("price_output", -1.0, "price"),
        ("output", ["audio"], "text output"),
    ],
)
def test_validation_needs_half_of_a_required_hosts_rows_to_be_usable(
    stored: str, bad: Any, field: str
) -> None:
    """Fails if the threshold is off by one, or one price alone counts as priced."""
    data = _reduced()
    rows = list(data["hosts"]["openai"]["models"].values())
    for row in rows:  # start from six fully usable rows
        row.update(price_input=1e-06, price_output=0.0)
    for row in rows[:3]:
        row[stored] = bad
    validate_catalogue_file(data)  # exactly half
    rows[3][stored] = bad
    with pytest.raises(CatalogueDataError, match=f"openai.*{field}"):
        validate_catalogue_file(data)
