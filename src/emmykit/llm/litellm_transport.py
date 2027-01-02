"""Remote models, reached through LiteLLM.

One request is sent, once, and whatever goes wrong becomes one of the errors of
:mod:`emmykit.llm.transport`. In strict mode (``Request.pin_address``) a request
carries its host's own address and key, which overrule LiteLLM's other variables and
settings for an address or a key. It is refused while a setting is on that they do not
overrule: LiteLLM's proxy switch, with which LiteLLM would treat that address as its
proxy's; the fallbacks and aliases that replace the model; and ``litellm.headers``,
``litellm.proxy_auth`` and ``OPENAI_CUSTOM_HEADERS``, which add headers that can carry
another service's credential. Code that the program itself hooks into LiteLLM, such as
an HTTP client of its own, is not checked. A redirect that the provider's own server
answers with is accepted: LiteLLM may follow it.

This is the only module that imports LiteLLM, and only when it is needed: the
import takes seconds. Before a process's first request to Anthropic, LiteLLM 1.114.2
also fetches a list of header names from GitHub, without any key or prompt, unless
``LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS`` is ``True`` in the environment.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import socket
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Final

from emmykit.llm.catalogue import HostInfo, redirect_variables
from emmykit.llm.transport import (
    CONNECT_TIMEOUT,
    MAX_MESSAGE,
    SPENT_QUOTA,
    TOO_LONG_WORDS,
    AccountError,
    ContextTooLongError,
    ModelUnavailableError,
    RateLimitedError,
    Reply,
    Request,
    RequestRejectedError,
    TransientError,
    TransportError,
    account_words,
    no_answer,
    repeats_prompt,
    reply_text,
    retry_delay,
    whole_number,
)

_log = logging.getLogger(__name__)

# The lowest version that all of this works with; pyproject.toml asks pip for it.
MINIMUM_LITELLM: Final = "1.112.0"

# Host id -> LiteLLM's name for the provider, where they differ.
PROVIDER_PREFIX: Final[dict[str, str]] = {"google": "gemini"}

# Where a request goes in strict mode. LiteLLM adds "/v1" for Anthropic itself.
# Which of them LiteLLM can be given depends on its version: see host_addresses().
HOST_ADDRESS: Final[dict[str, str]] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "mistral": "https://api.mistral.ai/v1",
    "google": "https://generativelanguage.googleapis.com/v1beta",
}

# The OpenAI library adds the headers named here to its requests.
_HEADER_VARIABLE: Final = "OPENAI_CUSTOM_HEADERS"

# What an explicit address and key are known to overrule: the variables of
# redirects() that end like this, and one setting of LiteLLM.
_ADDRESS_ENDINGS: Final = ("BASE_URL", "API_BASE")
_ADDRESS_SETTING: Final = "litellm.api_base"

# LiteLLM 1.73.6 drops max_retries for these providers, and the OpenAI library
# then makes two retries of its own, unless the argument is allowed by name. For
# others, such as Anthropic, allowing it would put it in the request's body.
_ALLOW_MAX_RETRIES: Final = frozenset({"mistral", "xai"})

_MAX_LINKS: Final = 10  # of a chain of exceptions
_KEY_ENDINGS: Final = ("_API_KEY", "_AUTH_TOKEN")  # of variables that hold a key

# Exceptions of the HTTP library for a connection that broke after it was made.
_BROKEN: Final = ("NetworkError", "RemoteProtocolError", "ProxyError")

# What Mistral and LiteLLM write about a model that does not exist, in lower case.
_NO_MODEL_WORDS: Final = (
    "invalid_model",
    "invalid model:",
    "llm provider not provided",
)

# A delay named in a refusal, such as "retry in 31.5s" or "try again in 6m0s".
_AMOUNT: Final = (
    r"(\d+(?:\.\d+)?)\s*"
    r"(ms|milliseconds?|h|hours?|m|min|minutes?|s|sec|seconds?)(?![a-z])"
)
_NAMED_DELAY: Final = re.compile(
    rf"(?:retry|try again)\D{{0,30}}?((?:{_AMOUNT}[\s,]*)+)"
)
# By how a unit begins; the first that fits counts.
_SECONDS: Final = {"ms": 0.001, "milli": 0.001, "h": 3600.0, "m": 60.0, "s": 1.0}
_SHORT_QUOTA: Final = re.compile(r"per[\s_-]?(?:minute|second)")


class LiteLLMTransport:
    """Sends to every host that is not local, and to a host that is not known."""

    def __init__(self, *, addresses: Mapping[str, str] | None = None) -> None:
        """Set the addresses used in strict mode.

        Args:
            addresses: Host id -> the host's own address, by default those of
                ``host_addresses()``.
        """
        self._addresses = dict(host_addresses() if addresses is None else addresses)

    def handles(self, host: HostInfo | None) -> bool:
        """Say whether this transport sends to a host.

        Args:
            host: The host, or ``None`` when it is not known.

        Returns:
            ``False`` for a local server only.
        """
        return host is None or not host.is_local

    def is_installed(self) -> bool:
        """Say whether LiteLLM can be imported; :meth:`send` cannot do without it.

        Returns:
            ``False`` if :meth:`send` would raise ``ImportError``.
        """
        try:
            _import_litellm()
        except ImportError:
            return False
        return True

    def send(self, request: Request) -> Reply:
        """Send one request, once.

        Args:
            request: What to send.

        Returns:
            The model's answer; its text may be empty.

        Raises:
            TransportError: The request failed, or strict mode forbids it.
            ImportError: LiteLLM is not installed.
        """
        handled = sys.exc_info()[1]
        try:
            litellm = _import_litellm()
        except ImportError as error:
            raise ImportError(
                "LiteLLM is needed to send to remote models: "
                f"pip install 'emmykit[llm]' ({error})"
            ) from error
        _warn_if_too_old()
        arguments = request_arguments(request)
        if request.pin_address:
            arguments.update(self._pinned(request.host))
        try:
            response = litellm.completion(**arguments)
        except Exception as error:
            raise classify(error, request, handled=handled) from error
        return _read_reply(response)

    def count_tokens(self, request: Request) -> int | None:
        """Count the tokens of a request's prompt with LiteLLM's tokenizers.

        Args:
            request: The request to measure.

        Returns:
            The number of tokens, or ``None`` if LiteLLM cannot say.
        """
        try:
            litellm = _import_litellm()
            arguments = request_arguments(request)
            count = litellm.token_counter(
                model=arguments["model"], messages=arguments["messages"]
            )
        except Exception:  # noqa: BLE001 - a count is never worth a failure
            return None
        return whole_number(count) or None

    def _pinned(self, host: HostInfo | None) -> dict[str, str]:
        """Find what keeps a strict-mode request with its host.

        Args:
            host: The host the request is meant for.

        Returns:
            The arguments for the host's address and key. An address that is not
            known here is left out: LiteLLM then looks for it itself.

        Raises:
            RequestRejectedError: The request could go elsewhere.
            AccountError: The host's key is not set. LiteLLM could take another
                provider's for it.
        """
        if host is None:
            raise RequestRejectedError(
                "The model's host is not known, and only the host's own address "
                "is allowed; nothing was sent",
                sent=False,
            )
        in_the_way = obstacles(host, os.environ, self._addresses)
        if in_the_way:
            # Names only: an address can hold a password.
            found = ", ".join(in_the_way)
            raise RequestRejectedError(
                f"Requests for {host.id} cannot be kept at its own address "
                f"with its own key because of {found}; nothing was sent",
                sent=False,
            )
        keys = (os.environ.get(name, "") for name in host.env)
        key = next((key for key in keys if key.strip()), None)
        if key is None:
            names = " or ".join(host.env) or "no variable known for it"
            raise AccountError(
                f"{host.id} has no key ({names}); nothing was sent", sent=False
            )
        pinned = {"api_key": key}
        if host.id in self._addresses:
            pinned["api_base"] = self._addresses[host.id]
        return pinned


def _import_litellm() -> Any:
    """Import LiteLLM, and keep it from writing advice to the program's output.

    Returns:
        The module.

    Raises:
        ImportError: It is not installed.
    """
    import litellm

    litellm.suppress_debug_info = True
    return litellm


def _too_old() -> str | None:
    """Return the version of LiteLLM if it is older than what the extra asks for.

    Returns:
        The version; ``None`` if it is new enough, unreadable or not installed.
    """
    try:
        installed = version("litellm")
    except PackageNotFoundError:
        return None
    release = _release(installed)
    return installed if release and release < _release(MINIMUM_LITELLM) else None


def host_addresses() -> dict[str, str]:
    """Return the hosts' own addresses that the installed LiteLLM can be given.

    Given Google's, a LiteLLM older than what the extra asks for loses the model's
    name and sends the key as a token. So Google has none there, and strict mode
    refuses it if anything redirects it.

    Returns:
        Host id -> the host's own address.
    """
    left_out = {"google"} if _too_old() else set()
    return {host: at for host, at in HOST_ADDRESS.items() if host not in left_out}


@functools.cache  # so once per process
def _warn_if_too_old() -> None:
    """Warn if the LiteLLM that is installed is older than what the extra asks for."""
    if installed := _too_old():
        _log.warning(
            "LiteLLM %s is older than %s: a request to a host that does not let us "
            "connect can take as long as one that is answered slowly, except to "
            "OpenAI, and newer OpenAI models can refuse a request for its "
            "max_tokens. pip install 'emmykit[llm]' brings a newer one",
            installed,
            MINIMUM_LITELLM,
        )


def _release(text: str) -> tuple[int, ...]:
    """Read a version.

    Args:
        text: The version, such as ``"1.112.0rc1"``.

    Returns:
        Its first three numbers; empty if it does not begin with one.
    """
    found = re.match(r"\d+(?:\.\d+){0,2}", text)
    return tuple(int(part) for part in found[0].split(".")) if found else ()


def request_arguments(request: Request) -> dict[str, Any]:
    """Turn a request into the arguments of LiteLLM's ``completion()``.

    Connecting has a shorter limit than the answer. LiteLLM before 1.112.0
    keeps it for OpenAI only, and gives the others the whole time for both.

    Args:
        request: The request.

    Returns:
        The arguments, but for the address and the key of strict mode, which the
        transport adds.

    Raises:
        ImportError: The HTTP library that LiteLLM brings is missing.
    """
    import httpx

    model = request.model
    if request.row is not None:
        host = request.row.host
        model = f"{PROVIDER_PREFIX.get(host, host)}/{request.row.model_id}"
    arguments: dict[str, Any] = {
        "model": model,
        "messages": [dict(message) for message in request.messages],
        "max_tokens": request.max_tokens,
        "timeout": httpx.Timeout(
            request.timeout, connect=min(request.timeout, CONNECT_TIMEOUT)
        ),
        "num_retries": 0,
        "max_retries": 0,
    }
    if model.partition("/")[0] in _ALLOW_MAX_RETRIES:
        arguments["allowed_openai_params"] = ["max_retries"]
    if request.temperature is not None:
        arguments["temperature"] = request.temperature
        arguments["drop_params"] = True  # some models refuse one
    return arguments


def redirects(host: HostInfo, environ: Mapping[str, str]) -> list[str]:
    """List the variables that make LiteLLM use another address for a host.

    Args:
        host: The host.
        environ: Environment variables, such as ``os.environ``.

    Returns:
        The names of the variables, sorted.
    """
    prefix = PROVIDER_PREFIX.get(host.id, host.id)
    return redirect_variables(host, environ, prefixes=[prefix])


def library_redirects() -> list[str]:
    """List the settings of LiteLLM itself that change where or how requests go.

    Two of them replace the model, and with it the host. Two add headers, which can
    carry another service's credential.

    Returns:
        The names of those in force; none if LiteLLM is not imported yet.
    """
    module = sys.modules.get("litellm")
    return [
        f"litellm.{name}"
        for name in (
            "api_base",
            "use_litellm_proxy",
            "model_fallbacks",
            "model_alias_map",
            "headers",
            "proxy_auth",
        )
        if getattr(module, name, None)
    ]


def can_pin(
    host: HostInfo,
    environ: Mapping[str, str],
    addresses: Mapping[str, str] | None = None,
) -> bool:
    """Say whether requests can be kept at a host's own address.

    Args:
        host: The host.
        environ: Environment variables, such as ``os.environ``.
        addresses: Host id -> the host's own address, by default those of
            ``host_addresses()``.

    Returns:
        ``True`` if nothing redirects the host or adds headers, or if its address is
        known and nothing is set but what an address and a key overrule.
    """
    return not obstacles(host, environ, addresses)


def obstacles(
    host: HostInfo,
    environ: Mapping[str, str],
    addresses: Mapping[str, str] | None = None,
) -> list[str]:
    """List what keeps requests from a host's own address and key alone.

    For a host whose address is known, what an address and a key overrule is left out.
    A setting that nothing here knows to be overruled is an obstacle.

    Args:
        host: The host.
        environ: Environment variables, such as ``os.environ``.
        addresses: Host id -> the host's own address, by default those of
            ``host_addresses()``.

    Returns:
        Names of variables and settings; none if ``can_pin`` is true, as it is for
        a local server, whose requests LiteLLM does not send.
    """
    if host.is_local:
        return []
    found = redirects(host, environ) + library_redirects()
    # Not a redirect of the address, so redirects() does not list it.
    if environ.get(_HEADER_VARIABLE, "").strip():
        found.append(_HEADER_VARIABLE)
    if host.id not in (host_addresses() if addresses is None else addresses):
        return found
    return [
        name
        for name in found
        if name != _ADDRESS_SETTING and not name.endswith(_ADDRESS_ENDINGS)
    ]


def classify(
    error: Exception,
    request: Request | None = None,
    *,
    handled: BaseException | None = None,
) -> TransportError:
    """Say what kind of failure an exception from LiteLLM is.

    LiteLLM's class and status are often guesses. It gives status 500 to whatever
    has none, such as a refused connection, replaces some statuses that a server
    sent, and takes an answer it cannot read for a rate limit if the text happens
    to hold "429". So a status counts only if a server sent it, or if the
    exception at the root of the chain has it. A time-out counts only if the HTTP
    library reports it, or the status is 408.

    Args:
        error: What ``completion()`` raised.
        request: The request that failed. Its keys and its prompt are kept out of
            the message.
        handled: The exception that was being handled when the request was made.
            Python links it to ``error``, but it says nothing about the request.

    Returns:
        The failure, not raised; the caller chains it to ``error``.
    """
    links = _chain(error, handled)
    answered = _answered_status(links)
    status = answered
    if status is None:
        status = whole_number(getattr(links[-1], "status_code", None))
    headers = _error_headers(error, links)
    # A text that comes with a guess can quote the reply.
    answer = _answer_text(links)
    if status is None:
        text = no_answer(links)
    else:
        text = _message(error, answered, answer, request)

    late = any(_is_named(link, "TimeoutException") for link in links)
    if any(_is_no_connection(link) for link in links):
        text = no_answer(links, connection=True, timed_out=late)
        return TransientError(text, headers=headers, connection=True, timed_out=late)
    if late and answered is None:
        limit = None if request is None else request.timeout
        text = no_answer(links, timed_out=True, timeout=limit)
        return TransientError(text, headers=headers, timed_out=True)
    if status == 408:
        return TransientError(text, headers=headers, timed_out=True)
    if any(_is_named(link, *_BROKEN) for link in links):
        return TransientError(text, headers=headers)
    if status in (401, 402):
        return AccountError(text, headers=headers)
    if status in (403, 404):
        return ModelUnavailableError(text, headers=headers)
    if status in (400, 413, 422, 429):
        words = _words(error, links, answer)
        messages = () if request is None else request.messages
        if _is_account(status, account_words(words, messages), words):
            return AccountError(text, headers=headers)
        if any(phrase in words for phrase in TOO_LONG_WORDS):
            return ContextTooLongError(text, headers=headers)
        if any(phrase in words for phrase in _NO_MODEL_WORDS):
            return ModelUnavailableError(text, headers=headers)
        if status == 413:
            return ContextTooLongError(text, headers=headers)
        if status == 429:
            delay = retry_delay(headers, now=datetime.now(UTC))
            if delay is None:
                delay = _named_delay(words)
            return RateLimitedError(text, headers=headers, retry_after=delay)
    if status is not None and 400 <= status < 500:
        return RequestRejectedError(text, headers=headers)
    # A 500 that no server sent is LiteLLM's own: it could not read the answer.
    if status is not None and 500 <= status < 600 and (answered or status != 500):
        return TransientError(text, headers=headers)
    return RequestRejectedError(no_answer(links), headers=headers)


def _chain(error: BaseException, handled: BaseException | None) -> list[BaseException]:
    """Follow an exception to its causes, up to a server's answer.

    Args:
        error: The exception.
        handled: Where to stop: an exception that was there before.

    Returns:
        The exception and its causes, at most ten in all.
    """
    links: list[BaseException] = []
    link: BaseException | None = error
    while link is not None and link is not handled and len(links) < _MAX_LINKS:
        links.append(link)
        if _is_named(link, "HTTPStatusError"):
            break
        link = link.__cause__ or link.__context__
    return links


def _is_named(link: BaseException, *names: str) -> bool:
    """Say whether an exception's class, or a base of it, has one of some names.

    Args:
        link: The exception.
        *names: Class names; the classes themselves need not be installed.

    Returns:
        Whether one matches.
    """
    return any(cls.__name__ in names for cls in type(link).__mro__)


def _is_no_connection(link: BaseException) -> bool:
    """Say whether an exception means that the host was not reached.

    Args:
        link: One exception of a chain.

    Returns:
        Whether it does.
    """
    return isinstance(link, (ConnectionError, socket.gaierror)) or _is_named(
        link, "ConnectError", "ConnectTimeout"
    )


def _answered_status(links: Sequence[BaseException]) -> int | None:
    """Find the status that a server really sent.

    Args:
        links: The chain of exceptions.

    Returns:
        The status, or ``None`` if no server answered with an error.
    """
    for link in links:
        if _is_named(link, "HTTPStatusError"):
            return whole_number(
                getattr(getattr(link, "response", None), "status_code", None)
            )
    return None


def _answer_text(links: Sequence[BaseException]) -> str:
    """Read the refusal as the server sent it.

    Args:
        links: The chain of exceptions, which ends with the server's answer.

    Returns:
        The body; ``""`` if no server answered or the body is not at hand.
    """
    try:
        text = getattr(getattr(links[-1], "response", None), "text", None)
    except Exception:  # noqa: BLE001 - the HTTP library may not have read it
        return ""
    return text if isinstance(text, str) else ""


def _words(error: BaseException, links: Iterable[BaseException], answer: str) -> str:
    """Collect what a refusal says.

    Args:
        error: What LiteLLM raised.
        links: Its chain; the OpenAI library's errors keep a ``code`` and a
            ``type``.
        answer: What the server sent. LiteLLM may repeat only a part of it.

    Returns:
        The message, the answer and every ``code`` and ``type``, in lower case.
    """
    parts = [str(error), answer]
    for link in links:
        parts += [str(getattr(link, "code", None)), str(getattr(link, "type", None))]
    return "\n".join(parts).lower()


def _is_account(status: int, found: list[str], words: str) -> bool:
    """Say whether a refusal is about the account.

    Google words a limit per minute as OpenAI words a used-up account. A quota
    that is per minute, or that says when to try again, is not used up.

    Args:
        status: The status.
        found: The account phrases that count.
        words: What the refusal says, in lower case.

    Returns:
        Whether the key, the credit or the quota is the reason.
    """
    if status == 429 and found == [SPENT_QUOTA]:
        return _named_delay(words) is None and not _SHORT_QUOTA.search(words)
    return bool(found)


def _named_delay(words: str) -> float | None:
    """Read a delay from what a refusal says.

    Args:
        words: What the refusal says, in lower case.

    Returns:
        Seconds, or ``None`` if no delay is named.
    """
    named = _NAMED_DELAY.search(words)
    if named is None:
        return None
    return sum(
        float(number)
        * next(size for name, size in _SECONDS.items() if unit.startswith(name))
        for number, unit in re.findall(_AMOUNT, named[1])
    )


def _error_headers(
    error: BaseException, links: Iterable[BaseException]
) -> dict[str, str]:
    """Find the headers of a refusal.

    Args:
        error: What LiteLLM raised.
        links: Its chain.

    Returns:
        The headers under lower-case names; empty if there are none.
    """
    places = [getattr(error, "litellm_response_headers", None)]
    places += [
        getattr(getattr(link, "response", None), "headers", None) for link in links
    ]
    return next((found for found in map(_plain_headers, places) if found), {})


def _plain_headers(headers: Any) -> dict[str, str]:
    """Copy headers of any kind.

    Args:
        headers: A mapping, or anything else.

    Returns:
        The headers under lower-case names; empty for anything else.
    """
    if not isinstance(headers, Mapping):
        return {}
    return {str(name).lower(): str(value) for name, value in headers.items()}


def _read_reply(response: Any) -> Reply:
    """Read LiteLLM's answer.

    Args:
        response: What ``completion()`` returned.

    Returns:
        The reply. LiteLLM reports a usage that was not stated as zeros; no
        prompt has zero tokens, so both counts are then unknown.

    Raises:
        RequestRejectedError: There is no reply in the answer.
    """
    headers = _reply_headers(response)
    choices = getattr(response, "choices", None)
    if not choices:
        raise RequestRejectedError(
            "No usable answer: it has no choices", headers=headers
        )
    reason = getattr(choices[0], "finish_reason", None)
    usage = getattr(response, "usage", None)
    tokens_in = whole_number(getattr(usage, "prompt_tokens", None)) or None
    tokens_out = whole_number(getattr(usage, "completion_tokens", None))
    return Reply(
        text=reply_text(response),
        finish_reason=None if reason is None else str(reason),
        tokens_in=tokens_in,
        tokens_out=None if tokens_in is None else tokens_out,
        headers=headers,
    )


def _reply_headers(response: Any) -> dict[str, str]:
    """Find the headers of an answer.

    LiteLLM keeps them in one of two private places. In the second, the
    provider's own names have a prefix; the rest are LiteLLM's.

    Args:
        response: What ``completion()`` returned.

    Returns:
        The headers under the provider's names, in lower case.
    """
    direct = _plain_headers(getattr(response, "_response_headers", None))
    if direct:
        return direct
    hidden = getattr(response, "_hidden_params", None)
    extra = hidden.get("additional_headers") if isinstance(hidden, Mapping) else None
    named = _plain_headers(extra)
    prefix = "llm_provider-"
    own = {
        name.removeprefix(prefix): value
        for name, value in named.items()
        if name.startswith(prefix)
    }
    return own or named


def _message(
    error: BaseException, answered: int | None, answer: str, request: Request | None
) -> str:
    """Word an error's message without keys and without the prompt.

    Args:
        error: What LiteLLM raised.
        answered: The status a server sent, if one answered.
        answer: What the server sent.
        request: The request that failed, if known.

    Returns:
        One line of at most 300 characters.
    """
    start = "" if answered is None else f"HTTP {answered}: "
    text = str(error)
    if text.endswith(f"Error code: {answered}"):  # the OpenAI library's last resort
        text = f"{text}: {answer}"
    for key in _keys(request):  # before the text is cut, which could split a key
        text = text.replace(key, "[key]")
    text = " ".join(text.split())
    if request is not None and repeats_prompt(text, request.messages):
        text = f"{type(error).__name__}; the provider's text repeats the prompt"
    return f"{start}{text or type(error).__name__}"[:MAX_MESSAGE]


def _keys(request: Request | None) -> list[str]:
    """Collect the keys that an error could repeat.

    Args:
        request: The request that failed, if known.

    Returns:
        The request's key, those of its host and of every variable named like
        one, since LiteLLM knows more names than the catalogue, and those set in
        LiteLLM itself; longest first.
    """
    names = {name for name in os.environ if name.upper().endswith(_KEY_ENDINGS)}
    values: set[str] = set()
    if request is not None:
        names |= set(request.host.env if request.host else ())
        values.add(request.api_key or "")
    values |= {os.environ.get(name, "") for name in names}
    settings = getattr(sys.modules.get("litellm"), "__dict__", {})
    values |= {
        value
        for name, value in list(settings.items())
        if name.endswith("_key") and isinstance(value, str)
    }
    stripped = {value.strip() for value in values} - {""}
    return sorted(stripped, key=len, reverse=True)
