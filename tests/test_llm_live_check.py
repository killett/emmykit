"""The live-check script, run entirely offline with a scripted `litellm`."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
import types
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pytest

from emmykit import llm
from emmykit.llm import LLMs
from tests._llm_samples import sample_catalogue

_PATH = Path(__file__).parents[1] / "scripts" / "llm_live_check.py"
_SPEC = importlib.util.spec_from_file_location("llm_live_check", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
live = importlib.util.module_from_spec(_SPEC)
sys.modules["llm_live_check"] = live
_SPEC.loader.exec_module(live)

OPENAI_KEY = "sk-proj-Zq8vN2kLw7RtYb5H"
ANTHROPIC_KEY = "sk-ant-Hj4mPx9QdS6cVg3T"
REPLY = "pong-reply-text"


class AuthenticationError(Exception):
    """Shaped as LiteLLM's: a status, a code and the response headers."""

    status_code = 401
    code = "invalid_api_key"
    llm_provider = "openai"
    litellm_response_headers: ClassVar = {
        "X-RateLimit-Limit-Requests": "500",
        "openai-organization": "org-emmysprivatelab",
        "Retry-After": "3",
    }


class Choice(types.SimpleNamespace):
    """An answer's choice, read either way."""

    def __getitem__(self, name: str) -> Any:
        """Read a field as LiteLLM's own objects also allow."""
        return getattr(self, name)


class Response(Choice):
    """A completion with headers where LiteLLM puts them, read either way."""

    _response_headers: ClassVar = {
        "x-ratelimit-remaining-tokens": "199",
        "openai-organization": "org-emmysprivatelab",
    }


def _raw(sent: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the requests that were not made through `LLMs`: no system message."""
    return [r for r in sent if len(r["messages"]) == 1]


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    """Fake two keys and `litellm`; return the list that records each request."""
    requests: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> Response:
        requests.append(kwargs)
        if kwargs.get("api_key") == live.BAD_KEY:
            raise AuthenticationError(f"Incorrect API key provided: {live.BAD_KEY}.")
        if "no-such-model" in kwargs["model"]:
            raise ValueError("no such model")
        usage = Choice(prompt_tokens=3, completion_tokens=4)
        choice = Choice(message={"content": REPLY}, finish_reason="stop")
        return Response(choices=[choice], usage=usage)

    fake = types.SimpleNamespace(completion=completion)
    monkeypatch.setitem(sys.modules, "litellm", fake)
    monkeypatch.setattr(llm, "is_internet_available", lambda *a, **k: True)
    for name in list(os.environ):
        if name.endswith(("_API_KEY", "BASE_URL", "API_BASE")):
            monkeypatch.delenv(name)
    monkeypatch.delenv("USE_LITELLM_PROXY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    monkeypatch.setattr(live, "THROTTLE_DB", tmp_path / "rate.db")
    monkeypatch.chdir(tmp_path)
    return requests


def _run(answer: str = "y", *argv: str) -> int:
    """Run the script on the sample catalogue, answering its question."""
    return live.main(
        list(argv),
        ask=lambda _: answer,
        make_llms=lambda: LLMs(catalogue=sample_catalogue()),
    )


def _cases(tmp_path: Path) -> list[dict[str, Any]]:
    """Return the recorded cases."""
    data = json.loads((tmp_path / live.DEFAULT_OUT).read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = data["cases"]
    return cases


def test_each_provider_gets_its_cheapest_cleared_models(
    sent: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Fails if a deprecated, unpriced or uncleared model is asked for.

    In the sample, gpt-5-mini is OpenAI's cheapest and gpt-free has no price.
    Sonnet is Anthropic's only model marked as refusing a temperature.
    """
    assert _run() == 0
    asked = {r["model"] for r in sent if "no-such-model" not in r["model"]}
    assert asked == {
        "openai/gpt-5-mini",
        "anthropic/claude-haiku-5-5",
        "anthropic/claude-sonnet-5-6",
    }


def test_a_cheaper_model_that_is_not_cleared_is_not_asked(
    sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the script chooses without the cleared policy.

    Mistral hosts a DeepSeek model, which the policy refuses; here it is made
    the cheapest one there.
    """
    monkeypatch.setenv("MISTRAL_API_KEY", "Tq7Lm2Xc9Vb4Nw8KpR3s")
    whole = sample_catalogue()
    row = whole.entries["mistral/deepseek-v4-1-flash-1017"]
    cheap = replace(row, price_input=1e-9, price_output=1e-9)
    live.main(
        ["--hosts", "mistral"],
        ask=lambda _: "y",
        make_llms=lambda: LLMs(catalogue=whole.extended([], [cheap])),
    )
    assert sent
    assert not [r for r in sent if "deepseek" in r["model"]]


def test_a_provider_without_a_key_is_left_alone(sent: list[dict[str, Any]]) -> None:
    """Fails if the default list of hosts is called whatever keys are set."""
    _run()
    assert not [r for r in sent if r["model"].startswith("mistral/")]


@pytest.mark.parametrize("answer", ["", "n", "no", "maybe"])
def test_nothing_is_sent_or_written_without_a_yes(
    answer: str, sent: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Fails if a request precedes the question or anything but yes is a yes."""
    assert _run(answer) == 1
    assert sent == []
    assert not (tmp_path / live.DEFAULT_OUT).exists()


def test_no_key_at_all_is_an_error(
    sent: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a run that could check nothing looks like a success."""
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert _run() == 1
    assert sent == []
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_the_file_holds_no_key_id_prompt_or_reply(
    sent: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Fails if a response, an exception or a header is saved whole."""
    _run()
    text = (tmp_path / live.DEFAULT_OUT).read_text(encoding="utf-8")
    for secret in (OPENAI_KEY, ANTHROPIC_KEY, "emmysprivatelab", REPLY, "messages"):
        assert secret not in text


def test_the_bad_key_case_records_the_shape_of_the_error(
    sent: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Fails if the class, status or rate-limit values stage 3 needs are lost."""
    _run()
    case = next(
        c
        for c in _cases(tmp_path)
        if c["case"] == "bad key" and c["model"] == "openai/gpt-5-mini"
    )
    assert case["outcome"] == "error"
    assert case["error"]["classes"][0].endswith(".AuthenticationError")
    assert case["error"]["status_code"] == 401
    assert case["error"]["code"] == "invalid_api_key"
    assert case["error"]["headers"] == {
        "names": [
            "openai-organization",
            "retry-after",
            "x-ratelimit-limit-requests",
        ],
        "rate_limits": {"retry-after": "3", "x-ratelimit-limit-requests": "500"},
    }


def test_the_real_key_is_never_passed_with_the_bad_key_case(
    sent: list[dict[str, Any]],
) -> None:
    """Fails if the case that should be refused is sent with the owner's key."""
    _run()
    with_key = [r["api_key"] for r in _raw(sent) if "api_key" in r]
    assert with_key == [live.BAD_KEY, live.BAD_KEY]


def test_raw_requests_are_sent_once(sent: list[dict[str, Any]]) -> None:
    """Fails if LiteLLM's own retries are left on for the recorded cases."""
    _run()
    raw = _raw(sent)
    assert raw
    assert all(r["num_retries"] == 0 and r["max_retries"] == 0 for r in raw)


def test_the_temperature_cases_differ_only_in_drop_params(
    sent: list[dict[str, Any]],
) -> None:
    """Fails if the comparison does not send a temperature to a refusing model."""
    _run()
    pair = [
        r
        for r in _raw(sent)
        if r["model"] == "anthropic/claude-sonnet-5-6" and "temperature" in r
    ]
    assert [r["temperature"] for r in pair] == [0.0, 0.0]
    assert [r.get("drop_params") for r in pair] == [None, True]


def test_the_long_prompt_is_only_sent_when_asked_for(
    sent: list[dict[str, Any]],
) -> None:
    """Fails if the costly case runs by default, or fits the model's context.

    Every sample model of the two providers has a context of 200,000 tokens or
    more, and a word is at least one token.
    """
    _run()
    assert max(len(r["messages"][-1]["content"].split()) for r in sent) == 1
    sent.clear()
    _run("y", "--long-prompt")
    long = [r for r in sent if len(r["messages"][-1]["content"].split()) > 200_000]
    assert sorted(r["model"] for r in long) == [
        "anthropic/claude-haiku-5-5",
        "openai/gpt-5-mini",
    ]


def test_the_cost_shown_covers_the_long_prompt(
    sent: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if the owner is asked to agree to less than it can cost.

    A word is two tokens: a real run counted 2,200,057 for 1,100,000 words.
    So 220,000 words cost $0.11 on gpt-5-mini ($0.25 per million) and $0.44 on
    Haiku ($1 per million), $0.55 more than without them.
    """
    _run("n")
    without = capsys.readouterr().out
    _run("n", "--long-prompt")
    with_it = capsys.readouterr().out
    cost = [float(text.split("$")[1].split()[0]) for text in (without, with_it)]
    assert cost[1] - cost[0] == pytest.approx(0.55, abs=0.03)


def test_a_failing_library_call_is_reported_and_the_rest_still_runs(
    sent: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if one broken provider passes as fine or ends the run."""
    works: Callable[..., Any] = sys.modules["litellm"].completion

    def broken(**kwargs: Any) -> Any:
        if kwargs["model"].startswith("openai/") and not _raw([kwargs]):
            raise ValueError(f"refused for {OPENAI_KEY}")
        return works(**kwargs)

    monkeypatch.setattr(sys.modules["litellm"], "completion", broken)
    assert _run() == 1
    library = {c["model"]: c for c in _cases(tmp_path) if c["case"] == "library"}
    assert library["openai/gpt-5-mini"]["outcome"] == "error"
    assert library["anthropic/claude-haiku-5-5"]["outcome"] == "ok"
    out = capsys.readouterr().out
    assert "FAILED  openai/gpt-5-mini" in out
    assert OPENAI_KEY not in out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"key {OPENAI_KEY} bad", "key [removed] bad"),
        ("Incorrect API key: sk-proj-Zq8v****Yb5H.", "Incorrect API key: [removed]."),
        (
            "in organization org-AbC123xyz on tokens",
            "in organization [removed] on tokens",
        ),
        ("ask jane.doe+x@example.org now", "ask [removed] now"),
        ("request req_011CSabcDEF failed", "request [removed] failed"),
        ("model gpt-5-mini is fine", "model gpt-5-mini is fine"),
        ("Unauthorized: Tq7L****R3s given", "Unauthorized: [removed] given"),
        ("2 * 3 ** 4", "2 * 3 ** 4"),
    ],
)
def test_redact(text: str, expected: str) -> None:
    """Fails if an identifier survives, or an ordinary message is mangled."""
    assert live.redact(text, [OPENAI_KEY]) == expected


@pytest.mark.parametrize("piece", [OPENAI_KEY, OPENAI_KEY[6:18], OPENAI_KEY[-12:]])
def test_the_file_is_not_written_with_a_piece_of_a_key(
    piece: str, tmp_path: Path
) -> None:
    """Fails if the last check looks for whole keys only."""
    out = tmp_path / "f.json"
    with pytest.raises(live.LeakError):
        live.write_fixtures(out, {"cases": [{"note": f"x{piece}y"}]}, [OPENAI_KEY])
    assert not out.exists()


def test_the_file_is_written_when_no_key_is_in_it(tmp_path: Path) -> None:
    """Fails if the last check refuses harmless data."""
    out = tmp_path / "f.json"
    live.write_fixtures(out, {"cases": [{"note": "fine"}]}, [OPENAI_KEY])
    assert json.loads(out.read_text(encoding="utf-8")) == {"cases": [{"note": "fine"}]}


WRONG = "wrong key first"
HAIKU = "anthropic/claude-haiku-5-5"
MINI = "openai/gpt-5-mini"


def _through_llms(sent: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Return model and key of the requests made through `LLMs`."""
    return [(r["model"], r["api_key"]) for r in sent if len(r["messages"]) == 2]


def test_a_library_case_records_who_answered_and_what_it_cost(
    sent: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Fails if `complete()` is not used, or its counts or cost are lost or swapped.

    The reply states 3 tokens in and 4 out. At $0.25 and $1 per million that is
    $0.00000475 on gpt-5-mini.
    """
    _run()
    case = next(
        c for c in _cases(tmp_path) if c["case"] == "library" and c["model"] == MINI
    )
    assert case["outcome"] == "ok"
    assert case["finish_reason"] == "stop"
    assert (case["tokens_in"], case["tokens_out"]) == (3, 4)
    assert case["cost"] == pytest.approx(4.75e-6)
    assert isinstance(case["seconds"], float) and 0 <= case["seconds"] < 30


def test_a_library_case_prints_the_model_the_cost_and_the_time(
    sent: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails if the cost or the time is not shown, or the cost is rounded away.

    3 tokens in and 4 out cost $0.000023 on Haiku, at $1 and $5 per million.
    """
    _run()
    out = capsys.readouterr().out
    assert re.search(rf"worked  {HAIKU}, through LLMs: \$0\.000023, \d+\.\d\d s\n", out)


def test_the_file_states_its_new_format(
    sent: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Fails if files of the old and the new shape carry the same number."""
    _run()
    data = json.loads((tmp_path / live.DEFAULT_OUT).read_text(encoding="utf-8"))
    assert data["format"] == 2


def test_behind_a_wrong_key_the_other_provider_answers(
    sent: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Fails if a provider lacks the case, or its attempts are not recorded."""
    assert _run() == 0
    cases = [c for c in _cases(tmp_path) if c["case"] == WRONG]
    assert [(c["asked"], c["model"], c["outcome"]) for c in cases] == [
        (MINI, HAIKU, "ok"),
        (HAIKU, MINI, "ok"),
    ]
    attempts = cases[0]["attempts"]
    assert [(a["model"], a["outcome"]) for a in attempts] == [
        (MINI, "account refused"),
        (HAIKU, "ok"),
    ]
    assert all(isinstance(a["seconds"], float) for a in attempts)


def test_only_the_first_provider_gets_the_wrong_key(
    sent: list[dict[str, Any]],
) -> None:
    """Fails if the wrong key reaches the second provider or a later case."""
    _run()
    assert _through_llms(sent) == [
        (MINI, OPENAI_KEY),
        ("anthropic/claude-haiku-5-5", ANTHROPIC_KEY),
        ("anthropic/claude-sonnet-5-6", ANTHROPIC_KEY),
        (MINI, live.BAD_KEY),
        (HAIKU, ANTHROPIC_KEY),
        (HAIKU, live.BAD_KEY),
        (MINI, OPENAI_KEY),
    ]


def test_with_one_key_there_is_no_wrong_key_case(
    sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if a wrong key is tried with no provider behind it."""
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert _run() == 0
    assert WRONG not in [c["case"] for c in _cases(tmp_path)]


def test_the_key_is_restored_when_the_run_is_interrupted(
    sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if Ctrl-C during the case leaves the wrong key in the environment."""
    works: Callable[..., Any] = sys.modules["litellm"].completion

    def interrupted(**kwargs: Any) -> Any:
        if len(kwargs["messages"]) == 2 and kwargs["api_key"] == live.BAD_KEY:
            raise KeyboardInterrupt
        return works(**kwargs)

    monkeypatch.setattr(sys.modules["litellm"], "completion", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run()
    assert os.environ["OPENAI_API_KEY"] == OPENAI_KEY


def test_the_details_of_the_attempts_are_redacted(
    sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fails if what a provider said is saved as it came."""
    works: Callable[..., Any] = sys.modules["litellm"].completion

    def talkative(**kwargs: Any) -> Any:
        if kwargs.get("api_key") == live.BAD_KEY:
            raise AuthenticationError("no such key in org-AbC123xyz")
        return works(**kwargs)

    monkeypatch.setattr(sys.modules["litellm"], "completion", talkative)
    _run()
    case = next(c for c in _cases(tmp_path) if c["case"] == WRONG)
    detail = case["attempts"][0]["detail"]
    assert "no such key in [removed]" in detail
    assert "AbC123xyz" not in (tmp_path / live.DEFAULT_OUT).read_text(encoding="utf-8")


def test_a_wrong_key_case_without_an_answer_fails_and_keeps_its_attempts(
    sent: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if a failover that did not work passes, or what was tried is lost."""
    works: Callable[..., Any] = sys.modules["litellm"].completion
    broken_keys: list[str] = []

    def nobody_behind(**kwargs: Any) -> Any:
        if len(kwargs["messages"]) == 2:
            if kwargs["api_key"] == live.BAD_KEY:
                broken_keys.append(kwargs["model"])
            elif broken_keys and broken_keys[-1] == MINI and kwargs["model"] == HAIKU:
                raise AuthenticationError("refused")
        return works(**kwargs)

    monkeypatch.setattr(sys.modules["litellm"], "completion", nobody_behind)
    assert _run() == 1
    case = next(c for c in _cases(tmp_path) if c["case"] == WRONG)
    assert case["outcome"] == "error"
    assert [a["model"] for a in case["attempts"]] == [MINI, HAIKU]
    assert f"FAILED  {MINI} with a wrong key" in capsys.readouterr().out


class ServiceUnavailableError(Exception):
    """A failure that may pass, shaped as LiteLLM's."""

    status_code = 503


def test_a_case_through_llms_is_one_request_with_the_scripts_time_limit(
    sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if a provider in trouble is asked again, waited for, or given minutes.

    The cost that the owner agrees to counts one request for each case.
    """
    monkeypatch.setattr(time, "sleep", lambda seconds: pytest.fail("it waited"))

    def busy(**kwargs: Any) -> Any:
        sent.append(kwargs)
        raise ServiceUnavailableError("overloaded")

    monkeypatch.setattr(sys.modules["litellm"], "completion", busy)
    assert _run() == 1
    through = [r for r in sent if len(r["messages"]) == 2]
    # Three library cases, and two with a wrong key that ask two models each.
    assert len(through) == 3 + 2 * 2
    assert {r["timeout"].read for r in through} == {live.TIMEOUT_SECONDS}


def test_a_second_run_does_not_wait_for_the_first(
    sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails if the requests of an earlier run hold this one up, or fail its cases."""
    monkeypatch.setattr(time, "sleep", lambda seconds: pytest.fail("it waited"))
    assert [_run() for _ in range(4)] == [0] * 4


@pytest.mark.parametrize(
    ("cost", "shown"),
    [(0.0201, "$0.03"), (0.0249, "$0.03"), (0.0001, "$0.01"), (0.07, "$0.07")],
)
def test_the_cost_is_rounded_up(
    cost: float,
    shown: str,
    sent: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fails if the owner agrees to less than the run can cost."""
    monkeypatch.setattr(live, "most_it_can_cost", lambda cases: cost)
    _run("n")
    assert f"This can cost {shown} at most." in capsys.readouterr().out


def test_a_reply_without_a_limit_is_priced_at_the_longest_one() -> None:
    """Fails if the request for a billion tokens is priced as one for 1,024.

    A provider that takes it can answer with as much as the model gives.
    """
    row = replace(sample_catalogue().entries[MINI], max_output=128_000)
    [case] = [c for c in live.choose_cases([row]) if c.name == "too many tokens"]
    # 102 tokens in at $0.25 per million, and 128,000 out at $1.
    assert live.most_it_can_cost([case]) == pytest.approx(25.5e-6 + 0.128)


def test_the_cost_of_a_wrong_key_case_is_that_of_the_model_behind() -> None:
    """Fails if the refused model is priced instead of the one that answers.

    (100 + 2) tokens in at $1 per million and 1024 out at $5 per million.
    """
    rows = sample_catalogue().entries
    case = live.Case(WRONG, rows[MINI], None, behind=rows[HAIKU])
    assert live.most_it_can_cost([case]) == pytest.approx(102e-6 + 5120e-6)
