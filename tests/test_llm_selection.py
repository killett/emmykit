"""`LLMs` selection when a model's skill or price is unknown.

Strategies are called directly on prepared candidates. The pool tests replace
`_build_model_info`, so no catalogue row, API key or network is involved.
"""

from __future__ import annotations

from typing import Any

import pytest

from emmykit import llm
from emmykit.llm import LLMConfig, LLMs, ModelInfo, SelectionContext
from emmykit.llm.catalogue import Catalogue


def _mi(
    name: str,
    *,
    cost: float = 1.0,
    code: float | None = None,
    general: float | None = None,
    local: bool = False,
    **meta: Any,
) -> ModelInfo:
    """Build a candidate priced at `cost` dollars per million tokens, in and out."""
    return ModelInfo(
        name=name,
        provider="P",
        context_window=100_000,
        input_cost_per_token=cost / 1e6,
        output_cost_per_token=cost / 1e6,
        available=True,
        is_local=local,
        runtime="openai-compatible" if local else None,
        cleared=True,
        code_skill=code,
        general_skill=general,
        meta=dict(meta),
    )


def _pick(strategy: str, cands: list[ModelInfo], **cfg: Any) -> str:
    """Return the name of the candidate a registered strategy picks."""
    models = LLMs()
    ctx = SelectionContext(
        tokens_in=1000,
        tokens_out=1000,
        min_context_tokens=0,
        require_cleared=False,
        extras={"config": LLMConfig(**cfg)},
    )
    return models._strategies[strategy](cands, ctx).name


def _pool_models(monkeypatch: pytest.MonkeyPatch, cands: list[ModelInfo]) -> LLMs:
    """Return an `LLMs` whose candidates are the prepared objects in `cands`."""
    monkeypatch.setattr(llm, "is_internet_available", lambda *args, **kwargs: True)
    for var in ("LLM_MODEL_SCORES_JSON", "VLLM_BASE_URL", "EMMYKIT_LLM_POLICY"):
        monkeypatch.delenv(var, raising=False)
    table = {mi.name: mi for mi in cands}
    models = LLMs(catalogue=Catalogue(hosts={}, entries={}, family_labs={}))
    monkeypatch.setattr(models, "_build_model_info", lambda model, cfg: table[model])
    return models


def _pool_config(cands: list[ModelInfo], **overrides: Any) -> LLMConfig:
    """Return a config whose candidate list is exactly `cands`."""
    return LLMConfig(
        only_cleared_models=False,
        candidate_models=[mi.name for mi in cands],
        **overrides,
    )


def test_model_info_leaves_new_and_skill_fields_unknown_by_default() -> None:
    """A candidate built without the optional facts claims none of them.

    Fails if a 0.5 skill, a limit, a lab or a date is invented as a default.
    """
    mi = ModelInfo(
        name="m",
        provider="P",
        context_window=1,
        input_cost_per_token=0.0,
        output_cost_per_token=0.0,
        available=True,
        is_local=False,
        cleared=False,
    )

    assert mi.code_skill is None
    assert mi.general_skill is None
    assert mi.code_skill_source == "none"
    assert mi.general_skill_source == "none"
    assert mi.host == ""
    assert mi.lab is None
    assert mi.max_output_tokens is None
    assert mi.release_date is None


def test_build_model_info_keeps_a_missing_table_skill_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skill that `model_info` lacks stays `None`; an override or its value is used.

    Fails if a missing skill becomes 0.5, `float(None)` raises, or the override
    or the value of `model_info` is dropped.
    """
    models = LLMs()
    monkeypatch.setattr(models, "_is_provider_available", lambda *args: True)
    monkeypatch.setattr(
        models, "_get_model_pricing_and_context", lambda model: (0.0, 0.0, 1)
    )
    monkeypatch.setattr(
        models, "_model_info", {"m": {"provider": "P", "code_skill": 0.8}}
    )

    plain = models._build_model_info("m", LLMConfig())
    overridden = models._build_model_info(
        "m", LLMConfig(model_scores={"m": {"general": 0.3}})
    )

    assert (plain.code_skill, plain.general_skill) == (0.8, None)
    assert (overridden.code_skill, overridden.general_skill) == (0.8, 0.3)


@pytest.mark.parametrize(
    "strategy", ["code_skill_then_price", "general_skill_then_price"]
)
def test_a_known_skill_outranks_an_unknown_one_whatever_the_price(
    strategy: str,
) -> None:
    """Even a skill of 0.0 beats no skill at all.

    Fails if unknown sorts as a middling or top score, price is compared first, or
    a known 0.0 is mistaken for unknown.
    """
    skill = "code" if strategy.startswith("code") else "general"
    weak = _mi("dear-weak", cost=9.0, **{skill: 0.1})
    zero = _mi("dear-zero", cost=9.0, **{skill: 0.0})

    assert _pick(strategy, [_mi("cheap-unknown", cost=0.1), weak]) == "dear-weak"
    assert _pick(strategy, [_mi("cheap-unknown", cost=0.1), zero]) == "dear-zero"


@pytest.mark.parametrize(
    "strategy", ["code_skill_then_price", "general_skill_then_price"]
)
def test_among_unknown_skills_the_cheaper_wins(strategy: str) -> None:
    """With nothing known, price decides.

    Fails if comparing `None` values raises, or the first listed model wins.
    """
    assert _pick(strategy, [_mi("a", cost=2.0), _mi("b", cost=1.0)]) == "b"


def test_multi_objective_scales_skill_within_the_pool() -> None:
    """0.50 and 0.55 are the pool's extremes, so they score 0 and 1, not 0.50 and 0.55.

    Fails if the raw skill is used: the price gap would then outweigh a 0.05 skill gap.
    """
    cands = [_mi("weak", cost=1.0, code=0.50), _mi("strong", cost=2.0, code=0.55)]
    assert (
        _pick("multi_objective", cands, weight_price=1.0, weight_code_skill=1.0)
        == "strong"
    )


def test_multi_objective_scales_general_skill_within_the_pool() -> None:
    """General skill is scaled like code skill.

    Fails if only code skill is scaled, so the price gap outweighs the raw 0.05.
    """
    cands = [_mi("weak", cost=1.0, general=0.50), _mi("strong", cost=2.0, general=0.55)]
    assert (
        _pick("multi_objective", cands, weight_price=1.0, weight_general_skill=1.0)
        == "strong"
    )


def test_multi_objective_gives_an_unknown_skill_the_median_penalty() -> None:
    """Known penalties are 0 (top) and 1 (low), so the unknown gets 0.5.

    First pool: totals are low 0.1 + 1.0, unknown 0.1 + 0.5, top 1.0 + 0.0, so the
    unknown wins; scored as the worst it would tie with 'low', listed first.
    Second pool: price is ignored, so 'top' wins; scored as the best the unknown,
    listed first, would.
    """
    both = {"weight_price": 1.0, "weight_code_skill": 1.0}
    first = [
        _mi("low", cost=1.0, code=0.3),
        _mi("unknown", cost=1.0),
        _mi("top", cost=10.0, code=0.9),
    ]
    assert _pick("multi_objective", first, **both) == "unknown"
    second = [_mi("unknown"), _mi("top", code=0.9), _mi("low", code=0.3)]
    assert (
        _pick("multi_objective", second, weight_price=0.0, weight_code_skill=1.0)
        == "top"
    )


def test_multi_objective_uses_the_median_not_the_mean_penalty() -> None:
    """Known penalties are 0, 0.1 and 1: median 0.1, mean about 0.37.

    Totals: unknown 0.4 + 0.1 beats rival 0.6 + 0.0. Fails if the mean is used,
    because the unknown would then total 0.77 and lose to the rival.
    """
    cands = [
        _mi("rival", cost=6.0, code=1.0),
        _mi("unknown", cost=4.0),
        _mi("near", cost=10.0, code=0.9),
        _mi("weak", cost=10.0, code=0.0),
    ]
    assert (
        _pick("multi_objective", cands, weight_price=1.0, weight_code_skill=1.0)
        == "unknown"
    )


def test_multi_objective_copes_with_equal_known_skills() -> None:
    """A pool whose known skills are all equal leaves the choice to price.

    Fails with ZeroDivisionError if scaling divides by `max - min`.
    """
    cands = [_mi("a", cost=2.0, code=0.4), _mi("b", cost=1.0, code=0.4)]
    assert _pick("multi_objective", cands, weight_code_skill=5.0) == "b"


def test_multi_objective_ignores_a_skill_nobody_has() -> None:
    """With no known value the skill weight adds nothing.

    Fails if taking the median or minimum of an empty list raises.
    """
    cands = [_mi("a", cost=2.0), _mi("b", cost=1.0)]
    assert _pick("multi_objective", cands, weight_code_skill=5.0) == "b"


def test_unknown_price_is_left_out_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model with no known price is not a candidate, and the reason says why.

    Fails if its placeholder price of 0 wins "cheapest", or it is dropped without
    the `unknown_price` reason.
    """
    cands = [_mi("known", cost=1.0), _mi("mystery", cost=0.0, price_unknown=True)]
    models = _pool_models(monkeypatch, cands)
    models.apply_config(_pool_config(cands))

    winner, reasons = models.alternative_model(strategy="cheapest", return_reasons=True)

    assert [mi.name for mi in models.list_candidates()] == ["known"]
    assert [row["name"] for row in models.describe_selection()["considered"]] == [
        "known"
    ]
    assert winner.name == "known"
    assert reasons["mystery"] == ["unknown_price"]


def test_unknown_price_is_costed_at_the_pool_maximum_on_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opting in keeps the model, at the highest known input and output prices.

    The two maxima come from different models. Fails if the placeholder price is
    kept, one model's pair is copied, an excluded model's price counts, or the
    prepared object is changed.
    """
    mystery = _mi("mystery", cost=0.0, price_unknown=True)
    dear_in = _mi("dear-in", cost=1.0)
    dear_in.input_cost_per_token = 7e-6
    dear_out = _mi("dear-out", cost=1.0)
    dear_out.output_cost_per_token = 9e-6
    unavailable = _mi("unavailable", cost=100.0)
    unavailable.available = False
    cands = [mystery, dear_in, dear_out, unavailable]
    models = _pool_models(monkeypatch, cands)

    models.apply_config(_pool_config(cands, allow_unknown_price=True))

    pool = {mi.name: mi for mi in models.list_candidates()}
    assert set(pool) == {"mystery", "dear-in", "dear-out"}
    assert pool["mystery"].input_cost_per_token == 7e-6
    assert pool["mystery"].output_cost_per_token == 9e-6
    assert (mystery.input_cost_per_token, mystery.output_cost_per_token) == (0.0, 0.0)
    assert mystery.meta == {"price_unknown": True}


def test_a_local_price_is_never_the_reference_for_an_unknown_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With only local prices known, the unknown remote model stays out.

    Fails if it is costed at the local model's price of zero, or left out
    without a reason.
    """
    cands = [_mi("home", cost=0.0, local=True), _mi("mystery", price_unknown=True)]
    models = _pool_models(monkeypatch, cands)
    models.apply_config(_pool_config(cands, allow_unknown_price=True))

    _, reasons = models.alternative_model(strategy="cheapest", return_reasons=True)

    assert [mi.name for mi in models.list_candidates()] == ["home"]
    assert reasons == {"home": [], "mystery": ["unknown_price"]}


def test_opting_in_with_no_known_price_leaves_no_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing to take a maximum of, the pool is empty and says why.

    Fails if the unknown price is imputed as 0.0, or `max()` of nothing raises.
    """
    cands = [_mi("mystery", cost=3.0, price_unknown=True)]
    models = _pool_models(monkeypatch, cands)

    with pytest.raises(RuntimeError, match="No candidates available.*unknown_price"):
        models.apply_config(_pool_config(cands, allow_unknown_price=True))


def test_the_maximum_prices_come_from_remote_candidates_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if a local model's price, here made absurdly high, is the maximum."""
    cands = [
        _mi("home", cost=500.0, local=True),
        _mi("known", cost=2.0),
        _mi("mystery", price_unknown=True),
    ]
    models = _pool_models(monkeypatch, cands)
    models.apply_config(_pool_config(cands, allow_unknown_price=True))

    pool = {mi.name: mi for mi in models.list_candidates()}
    assert pool["mystery"].input_cost_per_token == 2e-6
    assert pool["mystery"].output_cost_per_token == 2e-6


def test_describe_selection_flags_an_imputed_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails if an imputed price looks known, or a known one is flagged."""
    cands = [_mi("known"), _mi("mystery", price_unknown=True)]
    models = _pool_models(monkeypatch, cands)
    models.apply_config(_pool_config(cands, allow_unknown_price=True))

    considered = models.describe_selection()["considered"]
    assert {row["name"]: row["meta"].get("price_unknown") for row in considered} == {
        "known": None,
        "mystery": True,
    }


def test_cost_cap_applies_to_the_imputed_price(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cap sees the pool-maximum price, not the placeholder.

    Fails if the price rule runs after `max_estimated_cost`: the unknown model's
    placeholder of 0 would slip under the cap.
    """
    cands = [
        _mi("cheap", cost=1.0),
        _mi("dear", cost=50.0),
        _mi("mystery", cost=0.0, price_unknown=True),
    ]
    models = _pool_models(monkeypatch, cands)

    models.apply_config(
        _pool_config(cands, allow_unknown_price=True, max_estimated_cost=0.01)
    )

    assert [mi.name for mi in models.list_candidates()] == ["cheap"]


def test_cost_cap_on_a_pool_emptied_by_unknown_prices_reports_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty pool raises the usual explanation, cap or no cap.

    Fails with ValueError from `min()` of nothing if the cap runs on an empty pool.
    """
    cands = [_mi("mystery", price_unknown=True)]
    models = _pool_models(monkeypatch, cands)

    with pytest.raises(RuntimeError, match="unknown_price"):
        models.apply_config(_pool_config(cands, max_estimated_cost=1.0))
