"""Try `emmykit.llm` against the real providers, and record how they answer.

Run it on your own machine, with your API keys in the environment:

    python scripts/llm_live_check.py

It says what it will send and what that can cost at most, and asks before it
sends anything. For each provider whose key is set it

* sends "ping" through `LLMs`, as a program would, and says which model answered,
  what that cost and how long it took, which rate limits were learned from the
  answer (their names, not their values), and whether the rate log then holds the
  tokens that the reply used;
* asks the cheapest model through `LLMs` for the numbers from one to sixty, to
  measure how fast it answers: the case works if a speed was measured, even if
  the model spent all of its reply on reasoning and left no text;
* if a second provider has a key too, sends "ping" through `LLMs` with a wrong
  key for this one, to see that the second answers;
* sends a few more requests, most of them meant to be refused, to learn the
  shape of the provider's errors and rate-limit headers.

Only models that the cleared policy allows are asked. The results go to
`llm_live_fixtures.json`. That file holds no key, no prompt and no reply:
errors are recorded with keys, ids and addresses removed, headers by name only
except for the rate limits, and the file is not written at all if any piece of
a key is still in it. Read it before you pass it on.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import platform
import re
import sqlite3
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Final

from emmykit.llm import Completion, LLMConfig, LLMs
from emmykit.llm.catalogue import CatalogueEntry
from emmykit.llm.failover import Attempt
from emmykit.llm.litellm_transport import request_arguments
from emmykit.llm.rate_log import MIN_SPEED_TOKENS, RateLog
from emmykit.llm.transport import Request

HOSTS: Final = ("openai", "anthropic", "mistral")
DEFAULT_OUT: Final = "llm_live_fixtures.json"
PROMPT: Final = "ping"
SPEED_PROMPT: Final = "Write the numbers from one to sixty as words."
SPEED_MAX_TOKENS: Final = 2000
_SPEED_CASE: Final = "speed"  # the name of the case that measures how fast a reply comes
_LIMIT_WORDS: Final = {
    "rpm": "requests",
    "tpm_in": "tokens in",
    "tpm_out": "tokens out",
    "tpm_sum": "tokens",
}
TOKENS_PER_WORD: Final = 2  # as Anthropic counted it in a real run
SYSTEM: Final = "Answer with one word."
BAD_KEY: Final = "live-check-not-a-key"
MAX_TOKENS: Final = 1024  # room for a model that reasons before it answers
TIMEOUT_SECONDS: Final = 60.0
SPEED_TIMEOUT_SECONDS: Final = 120.0  # a slow model needs longer for its reply
# Not the throttle's usual file, so that this run leaves no trace in it.
THROTTLE_DB: Path = Path(tempfile.gettempdir()) / "emmykit_llm_live_check.db"
_MESSAGE_LIMIT: Final = 600
_KEY_PIECE: Final = 12

_RATE_LIMIT_HEADER: Final = re.compile(
    r"^(x-)?((anthropic-)?ratelimit.*|retry-after(-ms)?|should-retry)$"
)
_IDENTIFIERS: Final = re.compile(
    r"\b(?:sk|pk|org|proj|req|user|acct|key)[-_][\w*-]*[\d*A-Z][\w*-]*"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|[\w-]*\*{3,}[\w*-]*"  # a masked key of any kind
)


class LeakError(RuntimeError):
    """The results still hold a piece of a key."""


@dataclass(frozen=True)
class Case:
    """One request to make.

    Attributes:
        name: What the case is called in the results. A "speed" case sent through
            `LLMs` asks for a longer reply, to measure how fast it comes.
        row: The model it is about.
        arguments: What to pass to `litellm.completion` beyond the usual, or
            ``None`` to send it through `LLMs`.
        behind: For a case sent through `LLMs` with a wrong key for `row`'s
            provider: the model of another provider that is to answer.
        max_tokens: The most tokens that may be answered, for the cost.
        words: How often the prompt repeats its one word.
    """

    name: str
    row: CatalogueEntry
    arguments: Mapping[str, Any] | None = field(default_factory=dict)
    max_tokens: int = MAX_TOKENS
    words: int = 1
    behind: CatalogueEntry | None = None


def key_values(environ: Mapping[str, str]) -> list[str]:
    """Return every value in the environment that looks like a secret."""
    return [
        value.strip()
        for name, value in environ.items()
        if re.search(r"KEY|TOKEN|SECRET|PASSWORD", name.upper())
        and len(value.strip()) >= 8
    ]


def redact(text: str, secrets: Iterable[str]) -> str:
    """Remove keys, masked keys, ids and email addresses from a message."""
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, "[removed]")
    return _IDENTIFIERS.sub("[removed]", text)


def describe_headers(headers: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the names of the headers, and the values of the rate limits."""
    found = {
        str(name).lower().removeprefix("llm_provider-"): str(value)
        for name, value in dict(headers or {}).items()
    }
    return {
        "names": sorted(found),
        "rate_limits": {
            name: value
            for name, value in sorted(found.items())
            if _RATE_LIMIT_HEADER.match(name)
        },
    }


def describe_error(error: BaseException, secrets: Sequence[str]) -> dict[str, Any]:
    """Return what tells one kind of error from another."""
    classes = [
        f"{cls.__module__}.{cls.__qualname__}"
        for cls in type(error).__mro__
        if issubclass(cls, Exception) and cls is not Exception
    ]
    response = getattr(error, "response", None)
    headers = getattr(error, "litellm_response_headers", None) or getattr(
        response, "headers", None
    )
    status = getattr(error, "status_code", None)
    described: dict[str, Any] = {
        "classes": classes or ["builtins.Exception"],
        "status_code": status if isinstance(status, int) else None,
        "message": redact(str(error), secrets)[:_MESSAGE_LIMIT],
        "headers": describe_headers(headers),
    }
    for name in ("code", "type", "param", "llm_provider"):
        value = getattr(error, name, None)
        described[name] = None if value is None else redact(str(value), secrets)
    return described


def choose_cases(
    rows: Iterable[CatalogueEntry], *, long_prompt: bool = False
) -> list[Case]:
    """Choose the requests for one provider, from its loaded models.

    Args:
        rows: The provider's loaded models.
        long_prompt: Add a prompt that does not fit the context of the model
            that is cheapest to fill.
    """
    priced = sorted(
        (row for row in rows if row.price_known),
        key=lambda row: ((row.price_input or 0) + (row.price_output or 0), row.name),
    )
    refusing = [row for row in priced if row.accepts_temperature is False]
    cheapest = next((row for row in priced if row not in refusing), None)
    if cheapest is None:
        if not refusing:
            return []
        cheapest = refusing[0]
    # A provider that accepts any limit can answer with as much as the model gives.
    longest = cheapest.max_output or cheapest.context or MAX_TOKENS
    cases = [
        Case("library", cheapest, None),
        Case(_SPEED_CASE, cheapest, None, SPEED_MAX_TOKENS),
        Case("success", cheapest),
        Case("bad key", cheapest, {"api_key": BAD_KEY}, 0),
        Case("unknown model", cheapest, {"model": "no-such-model-live-check"}, 0),
        Case("too many tokens", cheapest, {"max_tokens": 10**9}, longest),
        Case("timeout", cheapest, {"timeout": 0.001}),
    ]
    if refusing:
        if refusing[0] is not cheapest:
            cases.append(Case("library", refusing[0], None))
        cases += [
            Case("temperature", refusing[0], {"temperature": 0.0}),
            Case(
                "temperature dropped",
                refusing[0],
                {"temperature": 0.0, "drop_params": True},
            ),
        ]
    known = [row for row in priced if row.context]
    if long_prompt and known:
        row = min(known, key=lambda row: (row.context or 0) * (row.price_input or 0))
        words = (row.context or 0) * 11 // 10
        cases.append(Case("prompt too long", row, words=words))
    return cases


def most_it_can_cost(cases: Iterable[Case]) -> float:
    """Return the cost in USD if every request is answered at full length."""
    # With a wrong key only the model behind is billed.
    billed = ((case, case.behind or case.row) for case in cases)
    return sum(
        (100 + TOKENS_PER_WORD * case.words) * (row.price_input or 0)
        + case.max_tokens * (row.price_output or 0)
        for case, row in billed
    )


def wrong_key_cases(cases: Sequence[Case]) -> list[Case]:
    """Choose, for each provider, the case that tries failover to the next one.

    Args:
        cases: The cases chosen for all providers.

    Returns:
        One case per provider, with the next provider's first model behind it;
        none if only one provider has a model to try.
    """
    firsts: dict[str, CatalogueEntry] = {}
    for case in cases:
        if case.arguments is None:
            firsts.setdefault(case.row.host, case.row)
    rows = list(firsts.values())
    if len(rows) < 2:
        return []
    return [
        Case("wrong key first", row, None, behind=rows[(i + 1) % len(rows)])
        for i, row in enumerate(rows)
    ]


@contextmanager
def _wrong_key(names: Iterable[str]) -> Iterator[None]:
    """Hold a wrong key in the variables that are set, and then put them back."""
    saved = {name: os.environ[name] for name in names if name in os.environ}
    try:
        os.environ.update(dict.fromkeys(saved, BAD_KEY))
        yield
    finally:
        os.environ.update(saved)


def _describe_attempts(
    attempts: Iterable[Attempt], secrets: Sequence[str]
) -> list[dict[str, Any]]:
    """Return what was tried, fit to be written down."""
    return [
        {
            "model": attempt.model,
            "outcome": attempt.outcome,
            "seconds": round(attempt.seconds, 2),
            "detail": redact(attempt.detail, secrets),
        }
        for attempt in attempts
    ]


def _last_counts(model: str) -> tuple[int, int] | None:
    """Return the tokens in and out of the model's last row in the rate log.

    Args:
        model: The model's canonical name.

    Returns:
        The counts; None if there is no such row or the log cannot be read.
    """
    if not THROTTLE_DB.is_file():
        return None
    try:
        with closing(sqlite3.connect(THROTTLE_DB)) as conn:
            row: tuple[int, int] | None = conn.execute(
                "SELECT tokens_in, tokens_out FROM requests WHERE name=? "
                "ORDER BY rowid DESC LIMIT 1",
                (model,),
            ).fetchone()
    except sqlite3.Error:
        return None
    return row


def _counted_as_used(model: str, done: Completion) -> bool | None:
    """Return whether the rate log holds the token counts that the reply states.

    Args:
        model: The model's canonical name.
        done: The reply.

    Returns:
        None if the reply states no counts.
    """
    stated = (done.tokens_in, done.tokens_out)
    if stated == (None, None):
        return None
    logged = _last_counts(model)
    return logged is not None and all(
        count is None or count == kept for count, kept in zip(stated, logged)
    )


def _observed(case: Case, done: Completion | None) -> dict[str, Any]:
    """Return what the rate log shows after a case sent through `LLMs`.

    Args:
        case: The case; one behind a wrong key shows nothing.
        done: The reply, or None if there is none.

    Returns:
        For a speed case the reply's length and the model's speed; for another,
        the names of the limits learned and whether the reply's tokens were counted.
    """
    model = case.row.name
    if case.behind is not None:
        return {}
    if case.name == _SPEED_CASE:
        speed = None
        # The log's figure can come from an earlier reply, so this one has to count.
        if done is not None and (done.tokens_out or 0) >= MIN_SPEED_TOKENS:
            speed = RateLog(THROTTLE_DB).speeds().get(model)
        return {
            "tokens_out": None if done is None else done.tokens_out,
            "speed": None if speed is None else round(speed, 1),
        }
    learned = RateLog(THROTTLE_DB).learned().get(model)
    return {
        "limits_learned": [
            name for name in _LIMIT_WORDS if learned and getattr(learned, name) > 0
        ],
        "counted_as_used": None if done is None else _counted_as_used(model, done),
    }


def run_library(
    case: Case, make_llms: Callable[[], LLMs], secrets: Sequence[str]
) -> dict[str, Any]:
    """Send the case's prompt through `LLMs`, and note what the rate log then shows.

    There is no other model to fall back on, unless the case has one behind a
    wrong key. Each model gets one request, as the cost that was shown says: a
    failure that may pass is neither tried again nor waited for.
    """
    rows = [row for row in (case.row, case.behind) if row is not None]
    try:
        llms = make_llms()
        llms.apply_config(
            _config(
                [row.host for row in rows],
                candidate_models=[row.name for row in rows],
                retries_per_model=0,
                rate_retry_max_wait=0,
                request_timeout=(
                    SPEED_TIMEOUT_SECONDS if case.name == _SPEED_CASE else TIMEOUT_SECONDS
                ),
            )
        )
        wrong = llms._hosts[case.row.host].env if case.behind is not None else ()
        timed = case.name == _SPEED_CASE
        prompt, system = (SPEED_PROMPT, "") if timed else (PROMPT, SYSTEM)
        with _wrong_key(wrong):
            done = llms.complete(prompt, system, case.row.name, 0.0, case.max_tokens)
    except Exception as error:  # noqa: BLE001 - every failure is a result
        failed: dict[str, Any] = {
            "outcome": "error",
            "error": describe_error(error, secrets),
        }
        if case.behind is not None:
            tried = getattr(error, "attempts", ())
            failed |= {
                "asked": case.row.name,
                "attempts": _describe_attempts(tried, secrets),
            }
        return failed | _observed(case, None)
    result: dict[str, Any] = {
        "outcome": "ok" if done.text.strip() else "empty reply",
        "model": done.model,
        "finish_reason": done.finish_reason,
        "tokens_in": done.tokens_in,
        "tokens_out": done.tokens_out,
        "cost": done.cost,
        "seconds": round(done.seconds, 2),
    }
    if case.behind is not None:
        result["asked"] = case.row.name
        result["attempts"] = _describe_attempts(done.attempts, secrets)
    return result | _observed(case, done)


def _print_library(case: Case, result: Mapping[str, Any]) -> bool:
    """Print how a case sent through `LLMs` went, and return whether it worked.

    A speed case works if a speed was measured, with text in the reply or not.
    """
    expected = (case.behind or case.row).name
    if case.name == _SPEED_CASE:
        worked = bool(result["speed"])
    else:
        worked = result["outcome"] == "ok"
    good = worked and result.get("model") == expected
    how = ", through LLMs" if case.behind is None else " with a wrong key"
    if case.name == _SPEED_CASE:
        how = ", timed through LLMs"
    line = f"{'worked' if good else 'FAILED'}  {case.row.name}{how}"
    if "error" in result:
        print(line)
        print(f"        {result['error']['message']}")
        _print_observed(result)
        return good
    cost = "cost unknown" if result["cost"] is None else f"${result['cost']:.6f}"
    answered = "" if case.behind is None else f" {result['model']} answered,"
    print(f"{line}:{answered} {cost}, {result['seconds']:.2f} s")
    _print_observed(result)
    return good


def _why_no_speed(tokens_out: int | None) -> str:
    """Say why a reply of this many tokens gave no speed."""
    if tokens_out is None:
        return "the reply states no token count"
    if tokens_out < MIN_SPEED_TOKENS:
        return f"the reply had {tokens_out} tokens, fewer than {MIN_SPEED_TOKENS}"
    return "the rate log holds no speed"


def _print_observed(result: Mapping[str, Any]) -> None:
    """Print in a short line what the rate log showed, if the case noted any."""
    if "speed" in result:
        speed = result["speed"]
        if speed is not None:
            shown = f"{speed} tokens/s"
        elif "error" in result:
            shown = "not measured"
        else:
            shown = f"not measured; {_why_no_speed(result['tokens_out'])}"
        print(f"        speed: {shown}")
    if "limits_learned" not in result:
        return
    words = [_LIMIT_WORDS[name] for name in result["limits_learned"]]
    learned = "nothing"
    if words:
        listed = " and ".join(filter(None, (", ".join(words[:-1]), words[-1])))
        learned = f"{listed} a minute"
    line = f"        learned: {learned}"
    if result["outcome"] != "error":
        counted = {
            True: "the rate log counted the tokens used",
            False: "the rate log did NOT count the tokens used",
            None: "the reply states no token counts",
        }[result["counted_as_used"]]
        line += f"; {counted}"
    print(line)


def run_raw(case: Case, litellm: Any, secrets: Sequence[str]) -> dict[str, Any]:
    """Send one request with `litellm.completion`, without any retry.

    An answer that cannot be read is a failure too. It must not end the run: what
    the requests before it showed is only written at the end.
    """
    prompt = " ".join([PROMPT] * case.words)
    request = Request(
        model=case.row.name,
        messages=({"role": "user", "content": prompt},),
        max_tokens=MAX_TOKENS,
        temperature=None,
        timeout=TIMEOUT_SECONDS,
        row=case.row,
    )
    usual = request_arguments(request)
    extra = dict(case.arguments or {})
    if "model" in extra:
        extra["model"] = f"{usual['model'].split('/')[0]}/{extra['model']}"
    arguments = {**usual, **extra}
    start = time.monotonic()
    try:
        answer = litellm.completion(**arguments)
        hidden = getattr(answer, "_hidden_params", None) or {}
        headers = getattr(answer, "_response_headers", None) or hidden.get(
            "additional_headers"
        )
        usage = getattr(answer, "usage", None)
        counts = {
            name: getattr(usage, name, None)
            for name in ("prompt_tokens", "completion_tokens")
        }
        return {
            "outcome": "ok",
            "seconds": round(time.monotonic() - start, 2),
            "finish_reason": str(answer["choices"][0]["finish_reason"]),
            "usage": {
                name: count for name, count in counts.items() if isinstance(count, int)
            },
            "headers": describe_headers(headers),
        }
    except Exception as error:  # noqa: BLE001 - every failure is a result
        return {
            "outcome": "error",
            "seconds": round(time.monotonic() - start, 2),
            "error": describe_error(error, secrets),
        }


def write_fixtures(out: Path, data: Mapping[str, Any], secrets: Iterable[str]) -> None:
    """Write the results, unless a piece of a key is in them.

    Raises:
        LeakError: A run of characters from a key was found; nothing is written.
    """
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    for secret in secrets:
        size = min(_KEY_PIECE, len(secret))
        if any(secret[i : i + size] in text for i in range(len(secret) - size + 1)):
            raise LeakError("a piece of a key is still in the results")
    out.write_text(text, encoding="utf-8")


def _config(hosts: Sequence[str], **options: Any) -> LLMConfig:
    """Return a config that loads only cleared models of these providers."""
    return LLMConfig(
        hosts=hosts,
        only_cleared_models=True,
        allow_local_models=False,
        rate_db_path=THROTTLE_DB,
        **options,
    )


def _versions() -> dict[str, str | None]:
    """Return the versions of what was used."""
    found: dict[str, str | None] = {"python": platform.python_version()}
    for name in ("emmykit", "litellm", "openai", "httpx"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Try emmykit.llm with real providers.")
    parser.add_argument("--hosts", nargs="+", default=list(HOSTS), metavar="HOST")
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    parser.add_argument(
        "--long-prompt",
        action="store_true",
        help="also send each provider a prompt too long for one of its models",
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    ask: Callable[[str], str] = input,
    make_llms: Callable[[], LLMs] = LLMs,
) -> int:
    """Run the check.

    Args:
        argv: The arguments; defaults to those of the process.
        ask: Asks a question and returns the answer.
        make_llms: Makes the object whose models are tried.

    Returns:
        0 if every request through `LLMs` was answered by the model that it was
        meant for, those with a wrong key included, every speed case measured a
        speed, and the results were written; else 1.
    """
    args = _parse(argv)
    names = ", ".join(f"{host.upper()}_API_KEY" for host in args.hosts)
    llms = make_llms()
    try:
        llms.apply_config(_config(args.hosts))
    except RuntimeError as error:  # no model is left, most often for want of a key
        print(f"No model to try. Is one of {names} set?\n{error}", file=sys.stderr)
        return 1
    # The rows behind model_info, for what a model accepts. All are cleared.
    rows = list(llms._entries.values())
    cases = [
        case
        for host in args.hosts
        for case in choose_cases(
            (row for row in rows if row.host == host), long_prompt=args.long_prompt
        )
    ]
    if not cases:
        print("No model with a known price to try.", file=sys.stderr)
        return 1
    cases += wrong_key_cases(cases)

    requests = [
        row for case in cases for row in (case.row, case.behind) if row is not None
    ]
    for host in args.hosts:
        mine = [row.name for row in requests if row.host == host]
        models = ", ".join(dict.fromkeys(mine))
        print(f"{host}: {len(mine)} requests, {models or 'none (no key set)'}")
    if any(case.behind for case in cases):
        print("Each provider's first model is also asked with a wrong key.")
    # Up to the next cent, and not one more for a trifle that a float is off by.
    cents = math.ceil(round(most_it_can_cost(cases) * 100, 6))
    print(f"This can cost ${cents / 100:.2f} at most.")
    if ask("Send these requests? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing was sent.")
        return 1

    # What an earlier run sent is no reason to wait, or to pass a model over.
    # A killed run can leave the files that SQLite keeps beside it.
    for suffix in ("", "-wal", "-shm"):
        THROTTLE_DB.with_name(THROTTLE_DB.name + suffix).unlink(missing_ok=True)
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm = importlib.import_module("litellm")
    setattr(litellm, "suppress_debug_info", True)  # noqa: B010 - untyped module
    secrets = key_values(os.environ)
    results = []
    failed = False
    for case in cases:
        if case.arguments is None:
            result = run_library(case, make_llms, secrets)
            failed |= not _print_library(case, result)
        else:
            result = run_raw(case, litellm, secrets)
            print(f"        {case.row.name}, {case.name}: {result['outcome']}")
        results.append({"case": case.name, "model": case.row.name, **result})

    selection = llms.describe_selection()
    data = {
        "format": 3,
        "created": datetime.now(UTC).date().isoformat(),
        "versions": _versions(),
        "platform": f"{platform.system()} {platform.machine()}",
        "catalogue": selection.get("catalogue"),
        "scores": selection.get("scores"),
        "cases": results,
    }
    try:
        write_fixtures(args.out, data, secrets)
    except LeakError as error:
        print(f"{args.out} was not written: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {args.out}. Please read it before you pass it on.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
