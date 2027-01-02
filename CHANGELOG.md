# Changelog

All notable changes to `emmykit` are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning is
[SemVer](https://semver.org/).

## [Unreleased]

## [0.15.0] - 2027-01-02

The cost of a long prompt is now right, and where only cleared models are allowed,
requests to Google always go to Google's own address.

### Changed

- With `only_cleared_models`, a request to Google carries Google's own address and key,
  as one to OpenAI, Anthropic or Mistral does. So `GEMINI_API_BASE` and
  `litellm.api_base` have no effect on it, where they made `LLMs` leave Google out.
  This needs LiteLLM 1.112.0 or later, as the `llm` extra does; with an older one,
  Google is still left out if it is redirected.
- The catalogue file has a new format, which holds the prices of long prompts. A file
  cached by an earlier version is downloaded again; without internet, the bundled one
  is used until then.

### Fixed

- The cost of a long prompt is no longer too low. Many models charge more for the whole
  request above some length: Claude Haiku 5.5 five times as much above 100,000 tokens,
  and most OpenAI models twice the input and 1.5 times the output price above 272,000.
  `answer.cost`,
  `max_estimated_cost` and the choice by price used the prices of a short prompt. The
  last two go by `assumed_prompt_tokens`, so raise it if your prompts are long.
- Google's two research agents, `deep-research-preview-04-2026` and
  `deep-research-max-preview-04-2026`, are no longer offered as chat models. Google
  answers them only through another API, which `emmykit` does not use.
- If the cleared policy leaves no model, as with a key for xAI alone, the error now
  names the policy file and the hosts. It only said that no candidates were available.
- `python -m emmykit.llm check` no longer blames a variable such as `XAI_API_BASE` for a
  host that the policy does not clear: without the variable, that host is still not used.

## [0.14.0] - 2027-01-01

Google's own API can now be used where only cleared models are allowed.

### Changed

- The bundled cleared policy clears Google's own API, so `only_cleared_models`, the
  default on NASA computers, now loads Google's models if a Gemini key is set. The
  strategy `code_skill_then_price` then picks `google/gemini-4-hydrogen` from the
  bundled data. Vertex AI and resellers of these models are still not cleared. While
  `GEMINI_API_BASE` or another redirect is set, Google is not used. To keep Google
  out, leave it out of `LLMConfig.hosts` or use a policy file of your own.

## [0.13.0] - 2027-01-01

Dates, file checks and video cutting no longer go wrong without a word: several
functions that returned a wrong answer, or left something out, now do it right or
raise an error.

To upgrade, look at these if you use them. The details come first below:

- `parse_datetime` raises `ValueError` for a missing date (`NaT`), and for a date out of
  range, where it could raise `OverflowError`.
- `LLMs.apply_config` raises `ValueError` for an unknown `selection_strategy`.
- `is_process_running` raises `ValueError` if the check itself fails.
- `filename_format` with `max_length` gives some names differently.
- `extract_and_concatenate_segments` adds the subtitles that you pass. Leave out
  `subtitle_file` for a video without them.

### Fixed

- `parse_datetime` raises `ValueError` for a missing date, `NaT`. It turned that of
  NumPy into 21 September 1677, without an error, and raised `TypeError` for that
  of pandas. Code that read data with missing dates can now meet the error.
- `parse_datetime` raises `ValueError` for every date before the year 1 or after
  9999, as documented. It raised `OverflowError` for many of them: with JD, MJD or
  units such as "days", or if the change of timezone crossed the limit. Code that
  catches `OverflowError` from it has to catch `ValueError` now.
- `LLMs.apply_config` raises `ValueError` for an unknown `selection_strategy`, as
  `alternative_model` does, and the earlier config stays in force. It silently
  took the cheapest model. Register a strategy of your own before you apply a
  config that names it.
- `is_process_running` raises `ValueError` if `pgrep` itself fails, such as for a
  name that is no valid pattern, as `kill_process` does. It answered False, and
  `start_only_one_instance` then started another instance.
- `filename_format` with `max_length` keeps a last word that just fits, and leaves
  no separator at the end. "abc def ghi" gave `abc` for 7 and `abc_def_` for 8, and
  now gives `abc_def` for both, so some names come out differently than before.
- `extract_and_concatenate_segments` adds the subtitles of `subtitle_file` to the new
  video, as a track that you can turn on and off in the player. It required the file
  and never used it. The new file must be an `.mkv`, `.mp4`, `.m4v` or `.mov`; for
  another type it raises `ValueError`, and for a missing file `FileNotFoundError`. The
  argument is now optional: leave it out for a video without subtitles, as you got
  before.
- `my_diff` no longer leaves out a deleted line that starts with `--`, such as an
  SQL comment or a `---` rule, or an added line that starts with `++`. It also
  numbered the lines after them too low. Only `diff_choice=0` was right. The
  fixers of `lint` ask "Apply these changes?" below this diff, so they could ask
  about a change without showing all of it.
- The debug messages about the rate log, and about rate-limit headers that cannot
  be read, no longer set up logging in a program that has not done so itself. They
  added a handler to the root logger, and a later `logging.basicConfig()` of the
  program then did nothing. Warnings still do this, as they are meant to be seen.
- `parse_datetime` with `format_str="JD"` or `"MJD"` no longer raises
  `AttributeError` for a value that is neither text nor a number. A date object,
  such as a `datetime` or a `numpy.datetime64`, raises `ValueError`, and any other
  type raises `TypeError`, as documented.
- `parse_datetime` reads NumPy integers and floats of every size like plain
  numbers. Of these it only took `float64`, and raised `TypeError` for the others.
  A `float32` is too coarse for a Julian Date: near today it can be 3 hours off.
- `adaptive_date_labels` labels NumPy integers and floats of every size too. It
  also only took `float64`, and raised `TypeError` for the others.
- `parse_datetime` reads a `numpy.datetime64` of every year from 1 to 9999. It
  refused those before September 1677 or after April 2262. Digits below a
  microsecond are now cut off, as pandas does, and no longer rounded.
- `parse_datetime` accepts subclasses of `datetime`, such as those of pendulum and
  freezegun. It raised `TypeError`.
- The error of `parse_datetime` for text that is no date has a line for each
  attempt. The first one ran on from the sentence before it.
- `my_diff` shows a change of the newline at the end of a file, as `diff` does:
  "\ No newline at end of file". If nothing else changed it showed nothing, and
  `diff_and_confirm` asked "Apply these changes?" below an empty diff.
- On Python 3.14, `safe_exists` no longer calls a file missing that lies in a
  folder you may not open. `Path.exists()` gives False for every error there, so
  `ensure_file` raised `FileNotFoundError` for such a file.
- `ensure_file`, `verify_script`, `detect_country`, `run_mypy` and `run_flake8` no
  longer hide later INFO messages if one of them is the first to log in a program
  that has not set up logging. 0.11.0 fixed this for `my_fopen` and `my_popen`.
- `if_filepath_then_read` no longer logs the error "Could not read file" for an
  empty file.
- `LLMs.tokenize` estimates GPT-6 and GPT-4.5 models with tiktoken's newest
  encoding, where the transport can't count. It used that of GPT-4 for them.
- The type hint of `adaptive_date_labels` allows a NumPy array, which the function
  always took. Type checkers rejected one.
- `multireplace` with `verbose=False` logs an error for a file that it could not
  process. It said nothing.
- `treeview_new_files` no longer leaves emmykit's own `treeview.py` out of a tree,
  which hid changes to it.
- The message of `verify_script` about a file that differs no longer says that the
  script is in emmykit's `files.py`.
- The estimate of a prompt's tokens, where the transport can't count, adds the few
  tokens around each chat message for OpenAI models on other hosts too, and for
  those that are newer than the catalogue.
- `python -m emmykit.llm show` and `check` try one download when you are offline, as
  `LLMs` does, and not three in a row.

## [0.12.0] - 2026-12-28

### Added

- `python -m emmykit` says which version is installed and which commands there
  are, and `python -m emmykit --version` prints the version alone.
- A mistyped model name gets a suggestion, as in "Did you mean
  openai/gpt-6-luna?". It is in the warning that the name is not in the
  catalogue, and in the error with `only_cleared_models`. What is sent, and
  which model answers, is as before.
- `apply_config()` warns if `candidate_models` or `model_filter` names a model
  that is not in the catalogue. Such a name was left out silently.

### Changed

- Claude models that may share a rate limit are counted together. Anthropic
  gives some models one limit, such as Claude Opus 5.6 and 5.5, and the
  responses do not say which. Each was counted alone, so together they could go
  over the limit and be refused. The learned limit of a Claude model now also
  counts the requests of the other models of its family, except those that have
  learned other limits. `model_info` and `describe_selection()` show this as the
  `scope` `"family"`. Models that have equal limits without sharing them, such as
  Claude Opus 5 and 4.8, are counted together too, so a wait can come early.

## [0.11.0] - 2026-12-27

Logging no longer ends or silences the program that uses it, no message is dropped
from the log files, and the output of a Python command is logged while it runs.

To upgrade: if your program catches the `OSError` that `configure_logging` raised
when it couldn't create the log folder, check for `None` instead. A Python command
run by `my_popen` no longer holds its output back; set `PYTHONUNBUFFERED` to an
empty string if you want the old behaviour.

### Changed

- A second call of `configure_logging` logs a warning if it asks for another level
  or log folder. It still changes nothing and returns the first call's handler.
- `my_popen` logs the output of a Python program while the program runs. The lines
  came all at once at the end, because Python holds its output back when it doesn't
  go to a terminal. `my_popen` now sets `PYTHONUNBUFFERED=1` for the command, unless
  the variable is already set.

### Fixed

- A call that suppresses its own messages no longer silences the whole program.
  `my_fopen(suppress_errors=True)` and `my_popen(suppress_info=True)`, when they
  were the first emmykit call in a program without logging set up, left the root
  logger at CRITICAL or ERROR, so later messages were lost. `is_python_script`
  and other functions that read files quietly did the same.
- `MemoryHandler` no longer ends the program when the arguments of a log message
  don't fit its text. It reports the mistake on stderr, as the standard handlers do.
- `configure_logging` returns `None`, as documented, when it can't create the log
  folder; it raised `OSError`. If logging was not set up before, messages then go
  to the console, where those below WARNING were lost.
- `print_all_errors` accepts that `None`, instead of failing at the end of the run.
- `configure_logging` and `fallback_logging_config` take a level name in any case.
  An unknown name raises `ValueError` before anything changes;
  `configure_logging` had already removed the existing handlers.
- Two runs with the same `basename` that start in the same second get log files of
  their own. The later one has `-1`, `-2` and so on after the time in the name.
- The log files are always UTF-8, and characters that can't be encoded, such as
  those in a file name that isn't valid text, are written as escapes. Such
  messages were missing from the files.
- Messages with a level between WARNING and ERROR appear on stdout. They were only
  in the files.
- The README called `MemoryHandler` a ring buffer. It keeps every error, without a
  limit.

## [0.10.0] - 2026-12-27

`LLMs` learns each model's rate limits from the provider's own replies and keeps
to them, and knows how fast each model answers. A program on an account with high
limits no longer waits as if it had low ones.

To upgrade: no setting was removed. Upgrade all programs that share a rate log
together, because one with 0.9.0 can wait without end beside a faster one with
this version. If you set `speed_floor`, it now has an effect.

### Added

- `LLMs` learns the rate limits of each OpenAI, Anthropic and Mistral model from
  the headers of its responses, refusals included, and keeps to them. All
  programs that share the rate log use what one of them learned.
- `LLMConfig.rate_limits` sets your own limits, for a model or for all models of
  a host, instead of the learned and assumed ones:
  `{"openai": RateLimits(rpm=500, tpm_sum=200_000)}`. A field that you leave out
  is not limited. A host's entry also holds for a model that is not in the
  catalogue, if its name starts with the host's id. A local server is limited
  only if it is named. `RateLimits` is new in the package.
- `describe_selection()` shows the `rate_limit` of each model that was
  considered. There and in `model_info`, it now has `tpm_sum` (tokens in and out
  together) and `source`: `config`, `learned`, `assumed` or `none`.
- The speed of a model is now measured: output tokens per second of the whole
  request, the wait for the first token included, as the median of its recent
  replies of 50 tokens or more. `model_info`, `ModelInfo` and
  `describe_selection()` hold it, with `speed_source` (`observed` or `none`)
  beside it, and the strategy `fastest`, `speed_floor` and `weight_speed` work
  with it. Only models that were used on this computer have a speed, so
  `fastest` prefers one of those. `speed_floor` decides which model is selected,
  not which may stand in for one that fails.
- `python -m emmykit.llm show` has a column `tokens/s`.
- The errors of a transport, `TransportError` and its kinds, say with `sent`
  whether the request was sent. A transport of your own that refuses before it
  sends can raise one with `sent=False`, and nothing then stays counted. A
  host that was not reached counts as not sent to.

### Changed

For programs that already used `rate_throttle`:

- The limits of 50 requests, 30,000 tokens in and 8,000 out a minute now hold
  only until a model's own are learned, so a program may wait less, or longer if
  its account allows less. The 50 requests stay in force for a model that states
  only token limits. A learned limit counts the requests of its model
  only. Models with nothing learned yet still share the assumed limits of their
  host.
- A request counts with the tokens that it used, once that is known, and no
  longer with `max_tokens`. Until then its reply counts with `max_tokens`, or
  with the model's longest recent reply if that is shorter. A request that was
  never sent does not count, one that timed out keeps what was counted for it,
  and one that failed in another way counts with its prompt only. So short
  replies and retries wait much less.
- The warning that announces a wait says whether the limits are set in
  `LLMConfig.rate_limits`, learned or assumed. So does `FailoverError`, if a
  model was passed over because of them.
- The rate log gains two tables, and a `name` column that holds the model of
  each request. Requests older than a day are deleted from it. A file of 0.9.0
  keeps working, and programs with either version can use it at the same time.
  A program that sends faster can, however, keep one with lower limits waiting
  without end, although the waiting one warns each minute. This happens to a
  program with 0.9.0 beside one with this version on an account whose limits are
  higher than the assumed ones, and to a program with its own lower
  `rate_limits` beside one without. Upgrade every program that shares the log,
  or give the slower one its own `rate_db_path`.
- Requests to a local server are not counted in the rate log, unless
  `rate_limits` names it. Only the time and the tokens of its replies are kept.
- With `rate_throttle=False` the rate log is left alone: nothing is learned and
  no speed is known.
- `LLMConfig.rate_db_path` takes its default when a config is made, not when
  emmykit is imported.

### Fixed

- A refusal that quotes a prompt about, say, a "credit balance" is no longer
  taken for a problem with the account, which rested the host for ten minutes.
- After the clock is set back, requests logged under the later time no longer
  make a call wait for as long as the clock was set back.

## [0.9.0] - 2026-12-26

`LLMs` answers each kind of failure in its own way, and can say what it did. A
program that calls it in a loop gets its answers although one provider hangs,
refuses everything or is lost for a moment.

To upgrade code that uses `LLMs`: remove `rate_retry_max_attempts` from your
`LLMConfig`, or replace it with `retries_per_model`. A subclass that overrides
`_litellm_call_args` or `_temperature_args` needs `transports` instead. The
`llm` extra now needs LiteLLM 1.112.0 or later.

### Added

- `LLMs.complete()` sends a prompt and returns a `Completion`: the reply, the
  model and the host that gave it, why it stopped, the tokens, the cost in USD,
  the time, and every request that was made, each as an `Attempt`. Its arguments
  are those of `send_prompt()`, all optional but the prompt.
- `FailoverError`, a `RuntimeError`, is raised when no model answered. Its
  `attempts` list every request and why it failed, and its text also says what
  was left alone, for how long and why.
- `LLMConfig.retries_per_model`, `max_failover_candidates` and
  `request_timeout`. By default, the time to wait for one answer goes by its
  length: 60 seconds and 0.1 for each token of `max_tokens`, at most 600, and
  always 600 for a local model.
- New warnings: when an answer ended at `max_tokens`, whether its text is cut off
  or empty; before a wait of more than 5 seconds for `rate_throttle`; for each
  declared local server that does not answer when a config is applied; and when
  LiteLLM is older than 1.112.0, what does not work then.
- `LLMs(transports=...)` replaces the way requests are sent. With
  `only_cleared_models`, every request has `pin_address` set: your transport must
  then use the host's own address and key, or refuse.
- The model catalogue keeps the most input tokens a model takes, as
  `max_input`, where models.dev states it. The catalogue file format is now 2:
  a cache written by an earlier version is refreshed, or the bundled snapshot
  is used instead.

### Changed

- `send_prompt()` returns `complete(...).text`. Its arguments are the same.
- **Breaking:** a failure decides by its kind what happens next. After a rate
  limit, or a temporary failure other than a time-out, the model is asked again,
  at most `retries_per_model` times; after a rate limit it is first waited for
  as long as the provider asks, unless that is longer than
  `rate_retry_max_wait`. Everything else goes straight to the next model. A
  refused key, or credit that is used up (402 included), also rules out the
  other models of that host. After any failure but a prompt that is too long,
  the models of other hosts are asked before the rest of that host's. At most
  `max_failover_candidates` models are asked, not counting one whose host could
  not be reached; of three or more, the last place is kept for a local model.
- **Breaking:** what failed is left alone for a while, across calls and
  `apply_config()`: a model that timed out for as long as that took, up to ten
  minutes. Before, the next success ended that, and the model you asked for was
  always asked. If it is left alone now, a warning says for how long, and which
  model is asked instead. If no other model is left, `apply_config()` selects
  among those that are left alone, and a call waits for those that a rate limit
  or a temporary failure keeps out, if they are back within
  `rate_retry_max_wait`, before it raises `FailoverError`. It does not wait for
  a model that timed out in the same call, and if no host can be reached at all,
  it waits for one of them only. A call that could ask no model at all asks one
  that is left alone, once: one that timed out, had a temporary failure or
  rejected a request. These take turns from call to call. So a program that names
  a single model loses one prompt to a time-out, not those that follow too.
- **Breaking:** `LLMConfig.rate_retry_max_wait` is now the longest time spent
  waiting on one model, all its waits together, except before the first request
  to the model that you asked for. Retries no longer depend on `rate_throttle`.
- `rate_throttle` now also counts and delays retries and requests to other
  models. One that would have to wait for longer than `rate_retry_max_wait`
  allows is not made, and the next model is asked.
- **Breaking:** a failover no longer applies the config again. The policy file is
  read by `apply_config()` only, `LLMs.model` stays the same, and the next models
  are the applied strategy's, one after another, whatever the strategy. With
  `only_cleared_models`, a next model that may not be sent to ends the call with
  `NotClearedError`. A local server that comes up after `apply_config()` is still
  found: before a call gives up, declared servers that had not answered are
  looked for again, at most once a minute.
- **Breaking:** a prompt that is over a model's input limit raises `ValueError`,
  as one that fills its context does. `max_tokens` is also cut to the longest
  reply that a model gives. In a failover, both are done for each model on its
  own, and a model that is too small is left out.
- **Breaking:** an answer without any choice, or whose first choice has neither a
  message nor a text, counts as a failure. Before, it was returned as text. An
  empty text is still returned.
- An empty system message is not sent.
- The `llm` and `all` extras require `litellm>=1.112.0`, up from 1.101.0. From
  that version on, the limit on connecting works for OpenAI, Anthropic and
  Mistral; before, an unreachable Anthropic or Mistral can hold a call for
  minutes.
- Connecting to a model's host is given up after 10 seconds, however long
  `request_timeout` allows for the answer. With an older LiteLLM, which a conda
  environment can still have, this holds for OpenAI and local servers only.
- A local model can have an id that LiteLLM would have requested under another
  name, such as one that starts with `responses/`; before, it was not sent to.
- Requests to a local server go straight to it, never through a proxy, and need
  no LiteLLM. Without it, only asking for a remote model raises `ImportError`:
  when a local model fails, the other local ones are still asked, without
  waiting for the remote ones.
- With `only_cleared_models`, requests carry the host's own address and key. So a
  variable such as `$OPENAI_BASE_URL`, or `litellm.api_base`, is ignored for
  OpenAI, Anthropic and Mistral; before, it left the host out. Any other host is
  still left out. A host whose own key variable is not set is not asked, where
  LiteLLM could have used another provider's key. Every remote host is left
  out, and requests are refused, while LiteLLM's proxy switch is on, as before,
  and now also while LiteLLM is set to use another model or to add headers: `litellm.model_fallbacks`,
  `litellm.model_alias_map`, `litellm.headers`, `litellm.proxy_auth` or
  `$OPENAI_CUSTOM_HEADERS`. Without `only_cleared_models`, these settings of
  `litellm` cause a warning, once per host, before a prompt is sent, but not
  before a paid availability probe. `NotClearedError` names the setting
  that keeps a host from being used, also if the host was left out when the
  config was applied.
- The paid availability probe of a host is sent, and its answer kept, separately
  with and without `only_cleared_models`.
- `python -m emmykit.llm check` still names a redirect that `only_cleared_models`
  ignores, but no longer exits 1 for it. It now reports
  `$OPENAI_CUSTOM_HEADERS`. `check` and `show --strict` both call a host that
  `only_cleared_models` cannot use `not usable in strict mode`, and name what is
  in the way.
- A deprecated model that you name in `send_prompt()` or `complete()` is sent with
  what the catalogue knows about it: its limits, its prices, its host's rate
  limits and whether it accepts a temperature. A warning says that it is
  deprecated. Before, it was sent as a model that is not in the catalogue. With
  `only_cleared_models` it is still refused, unless the config names it. A bare
  id that no model in use has, such as `mistral-large-2512`, now means the
  deprecated model of the active host that offers it; if several do, it is a
  `ValueError`.
- `tokenize()` uses `tiktoken` for OpenAI models only. For others, without
  LiteLLM, it counts words and punctuation marks.

### Removed

- **Breaking:** `LLMConfig.rate_retry_max_attempts`. Use `retries_per_model`.
- **Breaking:** the overridable hooks `LLMs._litellm_call_args` and
  `LLMs._temperature_args`. Pass `transports` instead.
- **Breaking:** the `llm` and `all` extras no longer install `tenacity`. Code of
  yours that imports it has to depend on it.

### Fixed

- At debug level, prompts and replies were written to the log, and so was a
  password in the address of a local server.
- LiteLLM wrote advice, such as "Give Feedback / Get Help", to the standard
  output of the program.
- `alternative_model()` starts from the config that you applied, not from the
  models that were left after applying it. So an override can also widen the
  choice, such as `hosts=[...]` or `only_cleared_models=False`; before, that
  needed `candidate_models=[]` too. It no longer changes the catalogue and the
  scores that are in use, and makes no paid availability probe if an override
  turns the probe off.

## [0.8.0] - 2026-12-26

`emmykit.llm` is rebuilt. Its models, prices, limits and skills now come from
open data that refreshes itself, instead of a table in the code, and a policy
file decides which models may be used where only cleared ones are allowed.
Nothing outside `emmykit.llm` changes. Requests still go through LiteLLM.

To upgrade code that uses `LLMs`: name models as `host/model_id`, such as
`openai/gpt-5-mini`; allow for skills that are `None`; and replace
`ollama_base_url` with `local_endpoints`.

OpenAI, Anthropic and Mistral were each tried live with this version. Google,
xAI, Groq and local servers were not.

### Changed

- **Breaking:** a model's `code_skill` and `general_skill` may now be
  `None`, meaning unknown, and default to `None` instead of 0.5. The skill
  strategies rank every model with a known skill above those without one.
- **Breaking:** `multi_objective` scales each skill to 0–1 across the
  candidates, and gives a model with an unknown skill the median of the
  known penalties.
- **Breaking:** a model whose price is unknown is left out, with the filter
  reason `unknown_price`, unless the new `LLMConfig.allow_unknown_price` is
  set. It is then costed at the highest known prices among the remote
  candidates, and flagged in `describe_selection()`; with no such price it
  is still left out. For a remote model, a price of zero for input or for
  output counts as unknown.
- `ModelInfo` has six new fields: `host`, `lab`, `max_output_tokens`,
  `release_date`, `code_skill_source` and `general_skill_source`. The last
  two say where a skill came from: `measured`, `inherited:<lab/model>`,
  `override` or `none`. `LLMs.model_info` has them too.
- **Breaking:** the skills of every model change in scale and value. A
  model's general skill now comes from Epoch AI's capability index, and its
  coding skill from the benchmark entries of models.dev. Each is a percentile
  from 0 to 1. A model with no score of its own takes that of the newest
  earlier scored model of its lab and family, or the lowest of several released
  on that day; failing that, it is unknown. A model whose release date names no
  day neither takes nor gives a skill this way.
- `LLMs` warns once for each benchmark metric behind the coding skill that has
  fewer than 8 scores in the data in use. If the packaged scoring rule file is
  broken, it warns once and every skill is unknown, except those in the config.
- `LLMs.model_info`, `ModelInfo.meta` and each considered model of
  `describe_selection()` have `code_skill_metric`: the benchmark metric that
  gave the coding skill, or `None`.
- **Breaking:** `LLMs` takes its models from a catalogue built from
  models.dev, cached on disk, instead of a table in the code. By default it
  uses OpenAI, Anthropic, Mistral, Google, xAI and Groq, each only if its
  API key is set. `LLMConfig.hosts` replaces that list: to use another host,
  name it there together with any default hosts you still want.
- **Breaking:** models that models.dev marks as deprecated, such as
  `openai/gpt-4o`, are candidates only when named in `candidate_models` or
  `model_filter`. With `only_cleared_models`, naming one only in
  `send_prompt()` raises `NotClearedError`, which says so.
- **Breaking:** `TTFT` and `speed` are unknown for every model, so
  `lowest_TTFT`, `fastest`, `speed_floor` and `prefer_low_TTFT` change
  nothing for now.
- By default the first `apply_config()` of a process may download
  `https://models.dev/api.json`, `https://models.dev/models.json` and
  `https://epoch.ai/data/benchmark_data.zip`, and write a cache file for each
  under the user cache folder: the first at most once a day, the two that hold
  scores at most once a week, or less often if `catalogue_max_age` is longer.
  If the catalogue could not be refreshed, the scores are not tried.
  `LLMConfig(catalogue_refresh="never")` or `EMMYKIT_LLM_REFRESH=never` turns
  that off. A failed or malformed download leaves the cached copy as it was,
  and none of that document is tried for an hour, except by
  `python -m emmykit.llm refresh`. None is
  tried without an internet connection or with `only_local_models`; the
  first `apply_config()` where neither holds then loads the catalogue again.
- **Breaking:** a model whose context window is known to be smaller than
  `assumed_prompt_tokens` plus `assumed_output_tokens` is left out, with the
  filter reason `context_too_small`.
- `send_prompt()` and the availability probe leave out the temperature for a
  model that is known not to accept one, with one warning per model.
  LiteLLM is also told to drop a temperature it would refuse, as recent
  releases do for many OpenAI models; until now such a model always failed.
- **Breaking:** the `llm` and `all` extras require LiteLLM 1.101.0 or later.
  Earlier ones send most current OpenAI models a setting that they reject.
- Each failed request and failover attempt is logged as a warning with the
  model and the error.
- **Breaking:** models are named `host/model_id`, such as
  `openai/gpt-5-mini`, in `LLMs.model` and everything `LLMs` returns.
  `send_prompt()`, `tokenize()`, `candidate_models`, `model_filter` and
  `model_scores` also accept a bare id that one active host offers; one
  offered by several is a `ValueError` that names the choices.
- **Breaking:** with `only_cleared_models`, `send_prompt()` raises
  `NotClearedError`, before anything is sent, for a model that is not among
  the loaded, cleared ones. Until now it sent any name it was given.
  Without `only_cleared_models`, a name that matches no loaded model is
  sent as given, with a warning.
- If the policy file is broken while a program runs, `send_prompt()` raises
  the policy error itself when failover reads the file again, and tries no
  other model.
- **Breaking:** the hook `LLMs._extra_litellm_args_for` is replaced by
  `_litellm_call_args`, which also returns the model string. Local models
  are sent to their own server through LiteLLM's OpenAI-compatible route.
  A local model that LiteLLM would request under another id, such as one
  named `responses/...`, is not sent to, and the next candidate is tried.
- Tokens for a local model are estimated without LiteLLM or tiktoken, which
  may try to download a tokenizer and stall when the internet is down.
- **Breaking:** `LLMs.model_info` is a read-only property, empty until
  `apply_config()` is called.
- **Breaking:** with `only_cleared_models`, what may be used is decided by a
  policy file that lists allowed hosts and labs. Models it refuses are not
  loaded, and a policy that contradicts itself raises `PolicyConflictError`.
  An edited or newly chosen policy file takes effect at the next
  `apply_config()`.
- **Breaking:** with `only_cleared_models`, a host is left out, with one
  warning per host, while an environment variable such as `OPENAI_BASE_URL` or
  `ANTHROPIC_API_BASE` changes the address its requests go to.
  `send_prompt()` checks again, and raises `NotClearedError` for a remote
  model if such a variable or `litellm.api_base` is set. LiteLLM's proxy
  switch, `USE_LITELLM_PROXY` or `litellm.use_litellm_proxy`, counts as such
  a setting for every remote host. Without `only_cleared_models`, any of
  these only causes a warning, once per host.
- **Breaking:** `LLMConfig.vllm_base_url` defaults to `None`, and
  `$VLLM_BASE_URL` is read when the config is applied. No vLLM server is
  assumed.
- A model's context window is 0 when unknown, instead of 8,192.
- With `allow_local_models=False`, no local server is contacted.
- `provider_filter` also accepts host ids, such as `"openai"`.
- If `apply_config()` cannot load its models, nothing stays selected.
- When `availability_probe_allow_costly` is set, the availability probe
  sends one one-token request per remote host, to its cheapest model with a
  known price, and the answer counts for all of the host's models.
  Otherwise it only checks that an API key is present.

### Added

- A snapshot of the model catalogue ships in the package, so `LLMs` has
  models to choose from on a first run with no network. It is derived from
  [models.dev](https://github.com/anomalyco/models.dev), whose MIT licence
  notice ships beside it.
- Snapshots of the two scores documents ship too, one derived from models.dev
  and one from Epoch AI's capability index (CC BY 4.0), with their notices.
- `python -m emmykit.llm` has three commands: `refresh` updates the cached
  model catalogue (or writes a snapshot), `show` lists the chat models of the
  main remote hosts whose API key is set (of every host with `--all-hosts`)
  and whether each is cleared, and `check` reports problems in
  the cleared policy and the data, models that have lost their lab, and
  hosts that an environment variable redirects.
- The three commands cover the skills too. `refresh` also updates both scores
  documents, and `refresh --snapshot` writes their snapshots beside the
  catalogue's. `show` has a header row and prints each model's general and
  coding skill with their sources, then which layer of the catalogue and of
  each scores document it used. It also names the benchmark metric behind each
  coding skill. With `--strict` it leaves out the rows of a redirected host, as
  `LLMs` does, and names the host on stderr. When `$LLM_MODEL_SCORES_JSON` is
  set, it says that the overrides in that file are not shown. `check` counts
  the known skills and reports hosts with no measured skill among their current
  models, stale scores and scoring-rule problems: a rule metric that is not in
  the data or has fewer than 8 scores, a newer version of one, an alias that
  matches no model, and Epoch names that no alias tells apart.
- With a broken scoring rule file, `check` reports it and still checks the
  policy, `show` lists the models without skills, and `refresh` updates the
  catalogue only and exits 1.
- Three environment variables: `EMMYKIT_LLM_REFRESH` (`auto` or `never`),
  `EMMYKIT_LLM_POLICY` (the cleared-policy file) and
  `EMMYKIT_LLM_CACHE_DIR` (the folder of the cached catalogue and scores).
- `refresh --snapshot` needs complete data only for OpenAI, Anthropic and
  Mistral; the other hosts of the snapshot need at least one model.
- A download with fewer than half the models of the cached catalogue is
  refused only while the cached one is at most 30 days old. So is a scores
  download that has lost more than half of what the copy in use holds. That
  copy is the cached one, or the bundled snapshot when there is no usable cache.
- A benchmarks download in which a metric behind the coding skill has fewer
  than 8 scores is refused, however old the copy in use is, if that copy has 8
  or more. `refresh` then exits 1 and says that the document was not updated.
- The cached benchmarks file keeps scores only for the metrics behind the
  coding skill, and a count of models for the other metrics of the same
  benchmarks. A file cached for other metrics, or in the earlier format, is
  downloaded again; until then a bundled snapshot made for the right metrics is
  used. A score is left out if its source mentions, anywhere in its address, a
  site that does not allow redistribution.
- An override in the policy for a host that the catalogue lacks is reported
  with the catalogue layer in use, and with the advice to refresh when that
  is only the bundled snapshot.
- `LLMs(catalogue=...)`, and the `LLMConfig` fields `local_endpoints`,
  `hosts`, `catalogue_refresh`, `catalogue_max_age`, `cache_dir` and
  `policy_path`.
- `LocalEndpoint`, `PolicyConflictError` and `NotClearedError`.
- `LLMs(scores=...)` sets the data that skills are taken from. By default it
  is loaded, cached and refreshed along with the catalogue. A catalogue given
  without scores leaves every skill unknown, except those in
  `LLMConfig.model_scores`.
- `describe_selection()` reports which layer of the catalogue and of each
  scores document was used and when it was fetched. For each model it says
  where the skills, the catalogue fields (`source`) and the lab
  (`lab_source`) came from.

### Removed

- **Breaking:** Ollama support, including `LLMConfig.ollama_base_url`. Use
  `local_endpoints` for a llama.cpp or vLLM server.

## [0.7.0] - 2026-10-19

### Fixed

- The README's table of contents did nothing when clicked on PyPI. PyPI
  points every in-page link at an id starting with `user-content-` but
  keeps the README's own anchors as written, so all 191 links missed.
  Each anchor now also carries the `user-content-` form, and the links
  work on PyPI, GitHub and in local previews.
- The README's `palette` link opened the `Palette` class, because both
  names had the anchor `palette`. The function's anchor is now
  `palette-1`; all other anchors are unchanged.
- `my_atomic_write` failed on every call. Current filelock rejects the
  default `lock_timeout=None`, and `atomicwrites` refused both append
  mode and an option the function passed it. It now uses only the
  standard library: the new contents go to a temp file in the same folder,
  are flushed to disk and are renamed over the target. An existing file
  keeps its permissions, append mode writes the old contents and the new
  data together, and `lock_timeout=None` waits for the lock indefinitely,
  as documented. Writing through a symlink updates the file it points to
  and keeps the link. The lock file now lives in
  `<cache>/emmykit/locks/`, named by a hash of the target's path, instead
  of beside the target: current filelock versions leave lock files in
  place, deliberately, because deleting them can let two processes hold
  the lock at once (filelock issue #574).
- `fix_mojibake` could lose the file it was fixing. With
  `make_backup=True`, the default, it renamed the original to the backup
  name before writing the fixed text, so when that write failed (and it
  always did, see `my_atomic_write` above) only the `.bak` file remained.
  The backup is now a copy, and the original stays in place until the
  fixed text replaces it.
- `LLMs` model selection raised `NameError: name 'replace' is not
  defined` on every call to `apply_config`, `refresh_selection`,
  `alternative_model` and (once a config was applied) `get_config`, and
  so on every failover inside `send_prompt`. The 0.3.0 split had dropped
  `replace` from `llm.py`'s `dataclasses` import.
- `import emmykit` configured the root logger (level INFO, format
  `%(message)s`) while computing `COMPUTER_NAME`, so a program's own
  `logging.basicConfig()` after the import silently did nothing.
  `get_computer_name(rawlog=True)` and
  `analyze_computer_name_results(..., rawlog=True)`, which log nothing,
  now leave logging unconfigured too; with `rawlog=False` they behave as
  before.
- `round_out` bumped some values that already had the requested number of
  significant figures: `round_out(1.11, 3)` gave `1.12`, because the
  float 1.11 is really 1.1100000000000001 (30 of the 900 three-figure
  values in [1, 10) were affected). Results also carried binary tails
  (`round_out(2.3, 2)` gave `2.3000000000000003`), and values below
  `10**-max_digits` came back unconverted, e.g. `0` as an `int`. It now
  rounds the number as written, always returns a plain `float`, and no
  longer needs numpy.
- `kill_process` crashed after every successful kill: `pgrep` exits with
  status 1 when nothing matches, and the re-check raised
  `CalledProcessError` instead of printing "process successfully killed".
  When no process matched in the first place it raised `ValueError`
  instead of printing "No … process found." and returning. Both now
  behave as written; a real `pgrep` failure still raises `ValueError`.
- `set_system_volume` raised `UnboundLocalError` instead of falling back
  to `pactl` when pulsectl was installed but couldn't load, for example
  without libpulse. It now logs a warning and uses `pactl`.
- `my_popen` hung forever when a command printed bytes that aren't valid
  in the locale's encoding and then more than a pipe's worth of output:
  the reader thread died on the decode error, the pipe filled, and the
  command blocked. Undecodable bytes now come through as U+FFFD (�).
- `parse_datetime` decided between converting to the target timezone
  and attaching it by looking at the input text, not at what was parsed.
  A time with a named zone was given the target zone instead of being
  converted: `"Tue, 25 Jun 2025 14:00:00 EST"` came back as 14:00 UTC
  (correct: 19:00 UTC), and `"2025-06-25 14:00:00 UTC"` with New York
  as 14:00 New York time. A trailing year such as `"18-Oct-2002"` was
  mistaken for a UTC offset, and the result then depended on the
  machine's local timezone. Now anything that parses with a zone or
  offset is converted and anything without one is attached, and a naive
  value that `should_convert=True` forces to convert is read as UTC
  rather than as local time.
- `parse_datetime` shifted years into the target timezone: `"2002"` or
  `2002.0` with New York gave 19:00 on 31 December 2001, although the
  docstring says midnight on 1 January and `"2002-10"` already gave
  midnight. Years and decimal years are now read in the target timezone,
  so `"2002"` is midnight on 1 January there and 2002.5 is noon on 2 July
  there; results in UTC, the default, are unchanged. An epoch written as
  a year (`"days since 2000"`) follows suit.
- `parse_datetime` cut a `pandas.Timestamp` to midnight and dropped its
  timezone, the docstring's own example included, because a Timestamp
  is also a `datetime.date`. It now keeps its time and zone.
- `parse_datetime` raised `UnboundLocalError` instead of the intended
  `ValueError` when the epoch in a format string such as
  `"days since notadate"` couldn't be parsed.
- `parse_datetime` with `timezone="Naive"` turned a `numpy.datetime64`
  into the machine's local wall time, so the same call gave different
  answers on different hosts. It now gives the datetime64's own UTC wall
  time.
- `is_internet_available` reported no connection behind a proxy that
  drops direct TCP: the TCP step used up the attempt's whole time budget,
  so the HTTP probe, which works through proxies, never ran. TCP, DNS and
  HTTP now each get `timeout_per_step`, as the name says, so an attempt
  with nothing reachable can take up to about three times that long.
- `LLMs.send_prompt` could wait forever when one request on its own needed
  more tokens than 90% of the model's per-minute cap (for example a
  prompt of over 27,000 tokens to gpt-4.1): the rate throttle slept 60
  seconds at a time waiting for room that could never exist. Such a
  request now waits only until no other request is in the minute window,
  then goes out with a warning.
- `ensure_file`'s messages for an empty file read "BLAHFile is empty" (the
  `raise_on_empty` error) and "BLAH2File is empty" (the warning), debugging
  leftovers seen by every function that checks its input file. Both now
  read "File is empty: <path>".
- `check_python_formatting` logged a note-to-self in capitals, "LOOK FOR
  logging.debug STATEMENTS THAT USE F-STRINGS…", at WARNING level on every
  call. It is gone.
- `interactive_flake8` never took its "No flake8 errors—nothing to do."
  shortcut, because it tested flake8's report object for truth, and that
  object is always true. On a clean file it went on to run flake8 again
  as a subprocess and query autopep8. It now checks the error count.
- `ask_and_autopep8`'s error for an empty file read
  `('Empty file: %s', '/path')`, and a non-integer `diff_choice` made the
  logging call itself fail ("--- Logging error ---") instead of saying
  what was wrong. Both messages now name the file or value.
- `interactive_flake8` treated a flake8 that couldn't run (for example
  "No module named flake8") as a file with no issues. It now raises
  `RuntimeError` with flake8's message.
- `my_diff` (and so `diff_and_confirm` and the lint helpers) drew lines
  that were only added in red, the colour for deleted lines, ignoring
  `added_color`. They are now drawn in `added_color`, yellow by default,
  and the docstrings give the defaults correctly.
- `my_plural` without the `inflection` extra pluralised its own list of
  f-word exceptions with "-ves" anyway (chief → "chieves", roof →
  "rooves", cliff → "clifves"), because it checked the list against the
  word with its f removed. Those words now just add "s".
- `my_title_case` capitalized letters after apostrophes and digits, as
  `str.title()` does: "don't" became "Don'T" and "2nd" became "2Nd". It
  now capitalizes only each word's first letter (and each hyphenated
  part's, so "well-known" is still "Well-Known").
- `prompt_then_choose(default="")` showed "(default )" but refused
  Enter. Any default other than `None`, including an empty string, is now
  returned when Enter is pressed.
- `configure_logging` removed the root logger's handlers before opening
  its log files, so when a file couldn't be created the program was left
  with no logging at all, and a first file that did open was never closed.
  The files are now opened first; on failure nothing changes.
- `MaxLevelFilter` skipped `logging.Filter.__init__`, so its instances had
  no `name`.
- `decimal_year_to_datetime` (and so `parse_datetime` with a number or a
  numeric string) raised `OverflowError` instead of `ValueError` for
  infinite or enormous years such as `"1e10"`, and couldn't convert any
  time in the year 9999. Both now work as documented.
- `extract_timestamp` accepted any character before "pkl"
  (`"…123456xpkl"`), and its docstring now says it reads names ending in
  `YYYYMMDD-HHMMSS.pkl`. `parse_timezone` rejected a full zone name with
  surrounding spaces (`" America/New_York "`) although abbreviations
  with spaces worked.
- `seconds_in_unit("rs")` and `("qs")` returned 1e27 and 1e30
  (ronnasecond, quettasecond). Units are case-folded, so "rs" can't tell
  ronna (R) from ronto (r); as with "ms", the lowercase symbol now means
  the small prefix: rontosecond (1e-27) and quectosecond (1e-30), which
  are also accepted by name. Ronnaseconds and quettaseconds are still
  accepted by name.
- `human_quantity`'s error for a width too narrow for the value named an
  `si=` setting, which only `human_bytesize` has. It now reports
  `system='si'` or `system='iec'`; `human_bytesize`'s message is unchanged.
- `is_internet_available`'s DNS step looked only at the first lookup to
  finish, so one test name failing quickly (for example a filtering
  resolver's NXDOMAIN) gave False although another name would have
  resolved. Any success now counts. The DNS and TCP steps also return as
  soon as one attempt succeeds, instead of waiting for the slowest.
- `detect_country` asked IPinfo where 8.8.8.8 (Google's DNS server) is, so
  with a token set it reported the same country wherever you were. It
  now asks about your own address (`/lite/me`). The token travels in an
  `Authorization` header instead of the URL of a `curl` command, so it no
  longer shows up in the process list or in DEBUG logs.
- `check_if_command_exists` ran the `which` program, so it raised
  `FileNotFoundError` on systems without one. It now uses
  `shutil.which`.
- `treeview_new_files` ignored `last_mtime`: without `last_file_path` it
  always reset the cutoff to 0, so every file counted as new. The
  caller's `last_mtime` is now used; `last_file_path`, when given, still
  takes precedence.
- `load_ast_var` raised `FileNotFoundError("Failed to open …")` for an
  empty module. It now returns None, as for any variable the module
  doesn't define. Its docstring no longer promises an `AttributeError`
  that was never raised.
- `LLMs.alternative_model(strategy="multi_objective", ...)` scored with the
  applied config's weights and assumed token counts, ignoring the
  overrides passed to it. Strategies now receive the config they are
  selecting for in `SelectionContext.extras["config"]`.
- `LLMs.refresh_selection()` re-applied the resolved config, so if the
  first selection happened offline (which forces `only_local_models`)
  remote models stayed excluded after reconnecting. It now re-applies the
  config last passed to `apply_config`.
- `LLMs.send_prompt` sent a prompt that filled the model's whole context
  window with `max_tokens=0`, because the `ValueError` meant for that
  case was raised inside a `try` that swallowed it. It now raises.
- `LLMs.send_prompt` raised when its rate log (`rate_db_path`) couldn't
  be created, despite failing open on every other rate-log problem. It
  now logs a warning and sends without throttling.
- Without litellm installed, the model availability check called
  `sys.exit(1)`. It now reports the model as unavailable.
- litellm's `completion_with_retries` ignores `max_retries` and makes
  `num_retries` attempts, 3 by default, so the paid 1-token availability
  probe could be billed three times and every send under Tenacity made
  three attempts per try. The calls now pass `num_retries`: one attempt
  for the probe, two under Tenacity, three otherwise (unchanged).
- `LLMs.send_prompt` returned the reply's raw content when it wasn't a
  plain string: a list of segments (Anthropic-style replies) or None
  (for example a tool call). It now always returns a string, joining the
  text segments and giving "" when there is no text.
- `to_jsonable(namespace, roundtrip=False)` returned the namespace's own
  attribute dict unconverted, so a `Path` or `datetime` inside it broke
  `json.dumps` and changes to the result changed the namespace. It is now
  converted like a dict. With `roundtrip=True`, an encoder error inside a
  namespace was swallowed and the namespace stored as a string; it now
  propagates, as it does inside a dict.
- `remove_prefix_from_filename` raised `IndexError` for a name that was
  nothing but the prefix and separators (`"PFX"`, `"PFX__"`). It now
  leaves such a file alone and returns False. Its docstring now says True
  means the file was renamed.
- `remove_prefix_from_html_title` missed titles whose tag has attributes
  (`<title lang="en">`), and it rewrote every file as UTF-8, so a
  CP1252 page kept its `windows-1252` declaration over UTF-8 bytes. It
  now finds any `<title …>` and writes the file back in the encoding it
  was read in.
- `combine_html_files` wrote the text "None" for a file without `<head>`
  or `<body>`, nested each file's whole `<body>` element inside the new
  one, and logged "Saved combined HTML" even after the write had failed.
  It now uses each body's contents (or a bare fragment whole), skips a
  missing head, and lets a failed write raise `OSError`, as documented.
- `find_ffmpeg` raised `FileNotFoundError` when `FFMPEG` (or
  `FFMPEG_PATH`, `IMAGEIO_FFMPEG_EXE`) named a file that no longer
  exists. It now warns and goes on to `PATH` and the other places, and
  its docstring gives the order it actually searches in.
- `get_video_duration_seconds` never used its per-stream fallback when a
  file's container had no duration, because `ffprobe` was run without
  `-show_streams` and so reported no streams.
- `ensure_image_built` read the Dockerfile's first line without closing
  the file, in the locale's encoding. It now closes it and reads UTF-8.
- `compile_code` said a missing file compiled. Given `"scripts/build.py"`
  and no such file, it compiled the text itself (`scripts / build.py` is
  a valid expression) and returned True. A one-line string that ends in
  `.py` or contains a path separator is now a file path, and a missing
  one raises `FileNotFoundError`; one-line code such as `x = 1/2` needs
  `force_source=True`. A file that couldn't be read compiled as an empty
  module and returned True; it is now False, with the error logged. Files
  are compiled from their bytes, so a file Python itself can't decode
  (not UTF-8, and no coding line) is False too. A folder raises
  `IsADirectoryError` whether given as a string or a `Path`.
- `check_python_version` misread most minimum versions, because it stored
  them as a float and took the minor version as `int((v - 3) * 100)`:
  3.13 gave 12 and 3.11 gave 10, so it accepted a Python one minor
  version too old. It also raised `FileNotFoundError` for a command that
  wasn't installed and could crash on unexpected `--version` output. It
  now asks the interpreter for `sys.version_info` (in isolated mode, with
  a 10-second timeout), compares `(major, minor)` tuples, and returns False
  for a missing, failing or slow interpreter. A newer major version now
  passes too, matching `requires-python`, which has no upper bound.
- `fix_mojibake` left CP1252 files as CP1252 unless they also contained
  mojibake, although its docstring promises to recode them to UTF-8. A
  file that isn't valid UTF-8 is now always written back as UTF-8.

### Removed (breaking)

- `CheckResult`, `InflectEngine` and `FormatChecker` from the top-level
  namespace. All three were helpers for a single public function and
  became public only because the 0.3.0 split exported every name in
  `univ_defs.py` without a leading underscore. `CheckResult` holds the
  probe results that `is_internet_available` reduces to a `bool`; nothing
  public returns or accepts one. `InflectEngine` is the type hint for the
  `inflect` engine behind `my_plural`. `FormatChecker` is the AST visitor
  behind `check_python_formatting`. They are now `_CheckResult`,
  `_InflectEngine` and `_FormatChecker` in their modules, and none of the
  three public functions changes.

### Changed

- Public surface: 193 → 190 names.
- `tests/_baseline_signatures.json` updated to match.
- The README's opening line now gives the size of the public surface as
  `tools/generate_readme.py` counts it, so it can no longer drift. It had
  said 181.
- The `files` extra no longer installs `atomicwrites`, which is archived
  upstream and no longer used.
- Library functions no longer end the program when they fail; they raise,
  with the message they used to log, so the caller decides what happens.
  `my_critical_error` itself still exits, for scripts.
  - `ensure_docker_installed`, `ensure_daemon_running` and
    `ensure_image_built` raise `RuntimeError` instead of calling
    `sys.exit(1)`, and `run_with_docker_fixes` passes it on. When the
    Dockerfile can't be read, the `OSError` is the cause.
  - `LLMs.send_prompt` raises `ImportError` when litellm isn't installed,
    and `RuntimeError` when the request and every failover attempt fail,
    with the last attempt's error as the cause.
  - `download_file` raises `OSError` instead of `SystemExit` (and, when
    the existing file's size couldn't be read, `sys.exit(1)` with the
    message only logged). Too little free space is `errno.ENOSPC` and is
    still not retried. When every attempt fails, the last error is the
    cause.
  - `multireplace` raises the `ValueError`, `FileNotFoundError` and
    `NotADirectoryError` its docstring lists instead of `sys.exit(2)`, and
    passes Ctrl-C on as `KeyboardInterrupt` instead of `sys.exit(130)`.
- `TEXT_ENCODINGS`, the encodings `my_fopen` tries in turn, is now four:
  UTF-8 (a leading BOM is removed), UTF-16 (only for a file that starts
  with a UTF-16 BOM), CP1252, then latin-1. The old 146-item list had
  latin-1 second, and latin-1 accepts any bytes, so nothing after it was
  ever tried. Every file that wasn't UTF-8 was read as latin-1, which
  turned CP1252's curly quotes and euro sign into control characters and
  left a NUL after every letter of a UTF-16 file. The list also named
  codecs that don't decode text (base64, bz2, hex, quopri, rot-13, uu,
  zlib). Because the UTF-8 BOM no longer reaches the text, `multireplace`
  and `ask_and_replace` now write such a file back without it.
  `TEXT_ENCODINGS_SET` follows the new list.
- `PY_VERSION`, the float `3.12`, is now `MIN_PYTHON_VERSION`, the tuple
  `(3, 12)`, which compares correctly with `sys.version_info` (as a float,
  3.10 is 3.1). A test keeps it equal to `requires-python`.
  `check_python_version` takes it as the default for its new `minimum`
  argument.
- `find_preferred_python_version` is now `find_python`, since it returns
  an interpreter rather than a version. It returns the interpreter's
  absolute path instead of a bare command name, finds it with
  `shutil.which` instead of running `which`, and takes a `minimum`
  argument (default `MIN_PYTHON_VERSION`). With a floor such as 3.10, it
  now looks for `python3.10`; the float version made that `python3.1`.

## [0.6.3] - 2026-10-17

### Fixed

- Some `AdaptiveDateFormatter` subclasses came back from `pickle` or
  `copy.deepcopy` as the wrong class, a regression in 0.6.2. A subclass
  that lists `Formatter` itself, `class S(AdaptiveDateFormatter,
  Formatter)`, silently came back as a plain `AdaptiveDateFormatter`
  without its overrides; with `Formatter` listed first it came back as a
  bare matplotlib `Formatter`; and a subclass of `type(fmt)` could not be
  pickled. Every subclass now comes back as itself. Subclasses that list
  only `AdaptiveDateFormatter` were never affected.
- Subclasses lost ordinary Python behaviour in 0.6.1. A constructor
  parameter of their own, positional or keyword, raised `TypeError` from
  `AdaptiveDateFormatter.__new__()`; their `__getstate__` and
  `__setstate__` were ignored by `pickle` and `copy.deepcopy`, so a
  subclass holding a lock could not be pickled; and values kept in
  `__slots__` were lost. Construction and copying now work as for any
  class. The switch to the `Formatter`-backed class moved from `__new__`
  into `__init__`, so a subclass's `__init__` must call
  `super().__init__()`, and the signature is 0.6.0's again. Pickling takes
  the state from `__getstate__` and restores it without calling
  `__init__`, as Python's default pickling does, so a subclass whose
  `__init__` has required arguments unpickles too.

### Changed

- Formatters pickled by 0.6.3 cannot be unpickled by earlier versions.
  Pickles from earlier versions still load.
- The class docstring now says that `__init_subclass__` hooks also see the
  class built at run time, and that a subclass listing `Formatter` among
  its bases, `class S(AdaptiveDateFormatter, Formatter)`, gets none.

## [0.6.2] - 2026-10-17

### Fixed

- Type checkers rejected `AdaptiveDateFormatter` where matplotlib wants a
  `Formatter`: `ax.xaxis.set_major_formatter(AdaptiveDateFormatter())` was
  an `arg-type` error under mypy, though every instance is a `Formatter` at
  run time. The class now declares `Formatter` as its base for type
  checkers only (behind `TYPE_CHECKING`); at run time nothing changes and
  `import emmykit` still does not import matplotlib. A
  `cast(Formatter, ...)` workaround can go.
- `type(fmt)(...)` built a second run-time class on top of the first, and
  the result could not be pickled. It now constructs an ordinary
  formatter of the same class.
- `round_out` returned a `numpy.float64` despite its `-> float`
  annotation, so its repr depended on the numpy major version
  (`np.float64(3.15)` under numpy 2, `3.15` under numpy 1), and three
  pinned results failed on numpy 1.26. It now returns a plain `float`.
  `np.float64` already subclassed `float`, so arithmetic and `isinstance`
  checks behave as before. The test suite passes on numpy 1.26.4 with
  matplotlib 3.8.4 as well as on numpy 2.

## [0.6.1] - 2026-10-17

### Fixed

- `AdaptiveDateFormatter` never adapted on a real axis. It was not a
  `matplotlib.ticker.Formatter`, so `set_major_formatter` silently wrapped
  it in a `FuncFormatter`, which asks for one label at a time;
  `format_ticks`, the method that compares the ticks, never ran, and every
  label fell back to day precision. A four-year axis read `2021-01-01,
  2021-07-01, ...` instead of `2021-01, 2021-07, ...`, on the x axis and on
  colorbars alike. Every instance is now a real `Formatter`, so matplotlib
  installs it as-is. `adaptive_date_labels` was always correct and is
  unchanged.
- `import emmykit` still does not import matplotlib: the formatter builds
  its matplotlib-backed class on first construction. Without matplotlib,
  construction raises an `ImportError` that names `emmykit[datetime]`.
  Figures carrying the formatter still pickle.
- The constructor keywords are unchanged. Its signature now reads
  `-> 'AdaptiveDateFormatter'` rather than `-> 'None'`, because it comes
  from the new `__new__`; the public surface is otherwise unchanged at
  193 names.
- New tests draw the formatter on a real x axis and colorbar. There were
  none before, which is how this shipped.

## [0.6.0] - 2026-08-23

### Added

- `as_unit` on `human_quantity` and `choose_prefix`: name the unit you want
  and the formatter stops choosing for you. `human_quantity(0.02, METERS,
  as_unit="cm")` is `"2.0 cm"` under the default engineering mode, and
  `choose_prefix(ticks, METERS, as_unit="cm")` pins a whole axis to `("c",
  0.01)` without reading the ticks at all — the case that matters for a
  colorbar whose data would otherwise pick its own scale.
- The string is parsed against the `Unit` you passed, so custom units work
  too: `"cm"`, `"centimeter"`, `"centimeters"`, `"m"`, `"KiB"`,
  `"kibibytes"`, and both micro spellings, `"µm"` and `"um"`, each echoed
  back as written. The spelling of the request decides the spelling of the
  result. Matching is case-sensitive: `"KB"` raises rather than guessing
  between `"kB"` and `"KiB"`.
- `mode` is bypassed, since it only ever governed automatic selection, and a
  binary prefix implies the binary system. `system="iec"` is never a default,
  so a decimal prefix under it raises.

### Changed

- `human_quantity`'s `long_units` default is now `None`, meaning "follow the
  `as_unit` spelling, short otherwise". Every 0.5.0 call behaves identically;
  the sentinel is what lets an explicit `long_units=False` beat a long
  `as_unit`.
- Public surface unchanged at 193 names. `human_bytesize` is untouched, and
  its 4032-case baseline still passes byte-for-byte.
- `requires-python` drops its upper bound: `>=3.12,<3.14` becomes `>=3.12`.
  The cap locked the package out of every Python after 3.13 for no reason
  the code supports — the base is stdlib-only and nothing here depends on a
  language feature that a later release removes. The floor stays 3.12, and
  the `Programming Language :: Python` classifiers still list only the
  versions actually tested.

## [0.5.0] - 2026-08-23

### Added

- `human_quantity(num, unit, ...)` in `emmykit.humanize`: the general
  form of `human_bytesize`, formatting any quantity with an SI or IEC
  prefix (`"3.2 ZJ"`, `"1.5 KiB"`, `"1.5 kilometers"`). Units are
  `Unit` value objects carrying symbol, singular and plural long names,
  since long names are not derivable from the symbol (`"Hz"` →
  `"hertz"`/`"hertz"`); `BYTES`, `METERS`, `GRAMS`, `SECONDS`, `JOULES`,
  `WATTS` and `HERTZ` ship ready-made.
- Values below 1.0 now reach a prefix. `mode="engineering"` (default)
  keeps to powers of 1000, so `0.02` metres is `"20.0 mm"`;
  `mode="full_si"` also allows deci, centi, deka and hecto, so the same
  value is `"2.0 cm"`. Micro is `"µ"` (U+00B5), or `"u"` with
  `ascii_micro=True`. The binary system has no submultiples, so
  `system="iec"` with `mode="full_si"` raises `ValueError` rather than
  silently falling back to decimal prefixes.
- `choose_prefix(values, unit, ...)` returns one `(symbol, factor)` pair
  for a whole set of values — the shared scale an axis or colorbar needs,
  so ticks read `"0.1"`, `"0.2"`, `"1.1"` against a single `"cm"` label
  instead of drifting between `"1 mm"` and `"1 cm"`. The choice comes
  from the largest finite magnitude; NaN and infinity are ignored, and
  empty or all-zero sets return the unprefixed scale `("", 1.0)`.
- `emmykit.palette` (layer 0, stdlib-only): `Palette`, a frozen value
  object holding an ordered tuple of qualitative `series` colours plus
  the `background` / `foreground` / `grid` roles a figure needs;
  `palette(name)` and `palette_names()` over a registry that ships
  `"light"` and `"dark"`; `contrast_ratio(color, background)` returning
  the WCAG 2.1 ratio; and `MIN_CONTRAST_RATIO` (4.5), the threshold every
  series colour clears against its own palette's background. Colour is
  now usable without constructing an `Options` — the reason for the
  extraction. Requesting an unregistered name raises `ValueError` listing
  the names that are registered.
- `Palette.rc_params()` returns a matplotlib rcParams mapping — the
  colour cycle plus figure/axes/savefig face colours, text/label/edge and
  tick colours, and the grid colour — so
  `with plt.rc_context(palette.rc_params()):` themes every artist without
  the caller naming a colour. This is the only matplotlib-aware code in
  the module and it imports lazily; the rest is stdlib, and matplotlib
  stays an optional dependency.
- Series colours derive from the Okabe-Ito colourblind-safe set, minus
  black (a role here, and invisible on the dark palette) and minus yellow
  (`#F0E442`, which converges on the darkened orange once both are forced
  to clear 4.5:1 against white). Per-theme readability comes from
  shifting luminance toward or away from the background only as far as
  the threshold requires, not from picking replacements by eye.

### Fixed

- `PlotOptions.lightcolors` ended with `"lightpurple"`, which is in
  neither matplotlib's CSS4 nor its base colour table, so
  `matplotlib.colors.to_rgb` raised `ValueError` for any caller reaching
  the fifth entry. Every colour is now an explicit `#RRGGBB` string, and
  a test resolves every colour of every registered palette through
  `to_rgb`.
- Dark mode left unreadable colours in `PlotOptions.colors`. The old
  `_apply_theme` swapped only `black` → `darkgrey`, leaving `purple`
  (2.2:1 on black), `blue` (2.4:1) and `green` (4.1:1) in place, and
  relied on the caller remembering to reach for `lightcolors` instead —
  which nothing enforced and forgetting was silent. The dark palette's
  six series colours now measure 4.5:1 to 9.3:1 against its own
  background, asserted in a test.

### Removed (breaking)

- `detect_shell`, `find_shell_rc_file` and `find_additional_alias_files`
  in `emmykit.python_env`, and their re-exports from the top-level
  namespace. They existed to support a script installing itself by
  appending an alias to the user's shell configuration file. `veny`, the
  only known consumer, now ships a console-script entry point
  (`[project.scripts]`) and deleted its alias installer, which left all
  three with no caller. `emmykit.python_env` keeps
  `check_python_version` and `find_preferred_python_version`.
- The five `Options` fields the group used: `shell`, `rc_file`, `alias`,
  `alias_command` and `additional_alias_files`. `alias` and
  `alias_command` had no reader and no writer anywhere in the library —
  they were the payload the consumer's installer filled in. This is a
  softer break than the function removal: `Options` has no `__slots__`,
  so external code can still assign these attributes; only code that
  *reads* the former `None` default without assigning first now raises
  `AttributeError`.
- Drop the 24 stdlib re-exports from the public surface, taking it from
  202 names to 178. In full: the modules `os`, `sys`, `re`, `errno` and
  `logging`; `Path`, `chain`, `Enum`, `ThreadPoolExecutor` and
  `annotations`; `dataclass`, `field` and `replace` from `dataclasses`;
  the eight `typing` names `Any`, `Final`, `Literal`, `Protocol`,
  `TextIO`, `Type`, `TypeAlias` and `overload`; and `Callable`,
  `Iterable` and `Sequence` from `collections.abc`.

  They were preserved in 0.3.0 to match `dir(univ_defs)` exactly, since
  the legacy single-file module imported them at its top level and the
  split had to reproduce its surface name-for-name. That parity is worth
  less than it looked: callers reached the module as `import univ_defs
  as ud`, never by star-import, so the re-exports were only ever
  reachable as `ud.os` / `ek.os` — an access pattern nobody used.

  Two halves with different risk. Removing the corresponding import
  lines from `__init__.py` is what actually makes `ek.os` raise
  `AttributeError`; those imports serve no other purpose, as
  `__init__.py`'s own body never uses them and no submodule imports them
  back out of the package. Removing the 24 `__all__` entries affects
  `from emmykit import *` and nothing else, so it is invisible to
  `import emmykit as ek` callers.

  Surveyed on 2026-08-16 across every known consumer: `veny` (108 `ek.*`
  accesses), `killett/utilities` (16 scripts, 134 `ek.*` accesses across
  25 distinct names), and the five pre-split scripts that became
  `utilities` (35 `ud.*` accesses). Zero uses of any of the 24 in 277
  accesses — no star-import and no `from emmykit import` of a re-exported
  name anywhere. Callers should import these directly from the stdlib.

### Changed

- `human_bytesize` is now a thin wrapper over the general formatter. Its
  name, signature and output are unchanged byte-for-byte, including the
  three behaviours the general formatter deliberately does not inherit:
  no submultiples (`0.5` stays `"0.5 B"`), no prefix promotion after
  rounding (`999999` with `si=True` stays `"1000.0 kB"`, where
  `human_quantity` gives `"1.0 MW"` for the same shape of input), and
  infinity walking the table to the largest prefix (`"inf QiB"`, where
  `human_quantity` renders non-finite values unprefixed, `"inf m"`).
  `tests/_baseline_human_bytesize.json` pins 4032 (value, option)
  combinations, including both width-constrained `ValueError` messages.
- Public surface: 205 → 202 names.
- `tests/_baseline_signatures.json` updated to match.
- Options JSON written by 0.4.0 still loads. `load_options_from_json`
  restores attributes with a `setattr` loop over whatever keys the file
  holds, so the five removed keys reload as dynamic attributes rather
  than raising. Newly written files simply no longer contain them, since
  `save_options_to_json` serializes `options.__dict__` wholesale.
- Public surface: 202 → 178 names. Combined with the shell/alias removal
  above, 0.5.0 takes the package from 205 to 178 — a deliberate 13%
  reduction, not a packaging accident.
- `python_env` is now documented at layer 2 rather than layer 5. After
  the shell/alias removal its only intra-package import is
  `emmykit._version` (L1). The stale number implied an L4 dependency was
  legal, which is the coupling that removal deleted.
- `tools/generate_readme.py` no longer carries the `STDLIB_REEXPORTS`
  frozenset, which existed solely to keep the 24 out of the README.
- Public surface: 178 → 183 names, the five `emmykit.palette` exports.
- Public surface: 183 → 193 names, the ten `emmykit.humanize` exports
  (`Unit`, seven ready-made units, `human_quantity`, `choose_prefix`).
- `PlotOptions` now holds a `Palette` (new `palette` attribute) and
  exposes `colors`, `lightcolors`, `background_color` and `text_color` as
  read-only properties delegating to it. Readers are unaffected; the
  values change (hex strings from the Okabe-Ito-derived series rather
  than matplotlib colour names) and *writers* now raise `AttributeError`,
  since a settable `colors` would let a caller reintroduce exactly the
  unreadable dark-mode list this release removed. Set `dark_mode` to
  change theme, or use `emmykit.palette` directly.
- `PlotOptions._base_colors`, `._base_lightcolors` and `._apply_theme()`
  are gone. Private, but `_apply_theme` was documented as the hook a
  child class inherited through `dark_mode`; that responsibility now sits
  in the `dark_mode` setter, which swaps the whole palette in one step.
- `PlotOptions.lightcolors` is now derived rather than hand-maintained:
  each entry is its `colors` counterpart blended half-way toward the
  background, so the two lists correspond positionally at any length.
  Under the old lists that correspondence was coincidental.
- `myfigsize`, `fsize`, `dpi_choice`, `markers` and `linestyles` stay on
  `PlotOptions` unchanged — geometry and dash/marker cycles are not
  colour, and a caller with its own geometry conventions should be able
  to take the palette without inheriting a figure size.
- `emmykit.<submodule>` attribute access (e.g. `emmykit.json_io`) is
  intentionally unavailable: `__init__.py` strips submodule attributes
  after import, so reach a submodule with `from emmykit.json_io import X`
  or `import emmykit.json_io as jio` — plain `import emmykit.json_io`
  does not leave `emmykit.json_io` resolvable afterward, since the module
  is already in `sys.modules` and the import system skips re-attaching it
  to the parent package. `palette` is the one name where module and
  function collide: `emmykit.palette` is the lookup *function*, and the
  scrub-list deliberately omits the name so that binding survives.
  `from emmykit.palette import palette` — the documented form — resolves
  through `sys.modules` and is unaffected.

## [0.4.0] - 2026-08-14

Adds a public extension point to the JSON round trip, and removes the
five embedded command-line programs plus the `sys.path` shim.

### Added

- `register_json_type()` / `unregister_json_type()` in
  `emmykit.json_io`, re-exported from the top-level namespace. A
  consuming package can now teach `to_jsonable` / `from_jsonable` about
  its own types without `emmykit` importing that package — the library
  supplies the mechanism, the consumer supplies the knowledge. This also
  reaches `save_options_to_json` / `load_options_from_json`, which call
  the converters internally.

  Previously an unrecognized object fell through to `str(obj)`. That
  fails silently, not loudly: the reloaded file holds a repr string
  where a lookup object should be, and membership tests degrade to
  substring matching (`"ma" in restored` is `True` because the repr
  happens to contain those letters). Nothing raises; the answers are
  just wrong.

  - Dispatch is by `isinstance`, so subclasses of a registered class are
    handled. When two registrations match, the more specific class wins;
    unrelated ties resolve to the most recently registered handler.
  - A registered handler is consulted before every built-in encoder and
    before the `str()` fallback.
  - With `roundtrip=True` the result is `{"__type__": tag, **encode(obj)}`;
    with `roundtrip=False` the bare payload is returned, untagged.
  - The mapping returned by `encode` is itself passed back through the
    converter, so it may contain `Path`, `set`, `datetime`, or another
    registered type. The recursion guard stays in effect across that call.
  - **Encode-only registration** — omitting *both* `tag` and `decode`
    (supplying one without the other raises) serializes the object
    through its encoder but never tags it, in either `roundtrip` mode, so
    it reloads as a plain `dict`. This is a first-class mode, not an
    oversight: some objects can be *described* faithfully but not
    *rebuilt* faithfully, and a readable snapshot plus an honest `dict`
    beats a decoder that fabricates a plausible-but-wrong object.
  - Reusing a registered tag or class raises unless `replace=True`;
    the built-in tags now exposed as `BUILTIN_JSON_TAGS` are rejected
    outright.

- `BUILTIN_JSON_TAGS` — the frozenset of `__type__` tags owned by the
  built-in encoders, so callers can see what a custom tag must avoid.

- `tests/test_json_registry.py` — 42 tests covering round trips, nesting
  inside `dict`/`list`/`set`, `roundtrip=False`, encode-only mode,
  subclass and specificity dispatch, duplicate/built-in tag rejection,
  the recursion guard reached through a registered encoder, and
  unregistration.

### Removed (breaking)

- `PRINTALL_SCRIPT`, `MYDIFF_SCRIPT`, `MYAUDIT_SCRIPT`,
  `MULTIREPLACE_SCRIPT`, and `TREEVIEW_SCRIPT` — the five standalone
  command-line programs carried as string constants in
  `emmykit.embedded_scripts`. They now live as real `.py` files in
  [killett/utilities](https://github.com/killett/utilities), where they
  can be linted, type-checked, tested and imported like ordinary code —
  none of which is possible for a string constant inside the library
  they import.
- `UNIV_DEFS_SYS_PATH_SCRIPT` — deleted outright, not moved. It existed
  because `univ_defs.py` was a loose file that no `sys.path` entry
  pointed at, so a standalone script could not import it. `emmykit` is
  an installed package, so `import emmykit` already works anywhere the
  package is installed; the shim solves a problem packaging has already
  solved. It was also already broken: the constant pointed `sys.path` at
  the *inner* `.../site-packages/emmykit` directory, which would expose
  `json_io`, `constants` and friends as top-level modules and still
  would not make `import emmykit` work.
- `SETUP_CARTOPY_SCRIPT` is unaffected and stays in
  `emmykit.embedded_scripts`.

### Changed

- Public surface: 208 → 205 names (six constants removed, three names
  added).
- `tests/_baseline_signatures.json` updated to match. This is the first
  deliberate divergence from the legacy `dir(univ_defs)` surface.

## [0.3.0] - 2026-06-05

First public release. Splits the historical single-file `univ_defs.py`
module (9 922 LOC, 243 top-level symbols) into a 32-module layered
package.

### Added

- `pyproject.toml` with hatchling build backend, Python ≥3.12,<3.14.
- `[project.optional-dependencies]` covering 22 lazily-imported
  third-party packages, grouped into 8 domains (`datetime`, `text`,
  `lint`, `llm`, `media`, `files`, `inflection`, `html`) plus an `all`
  umbrella.
- Apache-2.0 LICENSE.
- 208-symbol `__all__` matching the legacy `dir(univ_defs)` surface.
- `tests/test_public_api.py` — pins the post-split surface against
  `tests/_baseline_signatures.json` (name set, callable signatures,
  submodule importability).
- `tests/test_pure_helpers.py` — parametrized byte-comparison of ~30
  pre-recorded pure-helper outputs against `tests/_baseline_pure_helpers.json`.
- `tools/extract_symbols.py` — AST-based extractor used to produce
  each module's source verbatim from `univ_defs.py`; handles decorators
  and auto-emits `typing` / `collections.abc` imports.

### Changed

- Package now exposes 32 submodules across 9 dependency layers:
  - **L0**: `constants`, `extensions`, `net_targets`, `embedded_scripts`
  - **L1**: `_version`, `paths_ensure`, `options`, `text_constants`,
    `numeric_helpers`, `inflect_utils`, `logging_utils`
  - **L2**: `safe_paths`, `file_io`
  - **L3**: `io_subprocess`
  - **L4**: `prompts`, `introspection`, `humanize`, `datetime_utils`,
    `json_io`, `diff_view`
  - **L5**: `text`, `hosts`, `network`, `python_env`, `files`
  - **L6**: `lint`
  - **L7**: `treeview`, `docker_utils`, `system`, `media`, `html_files`
  - **L8**: `llm`
- `import emmykit` is side-effect-free; every third-party dep is
  imported lazily inside the function that uses it.
- Module-level annotations now compile cleanly under
  `typing.get_type_hints()` (Task-2 review caught missing `Final`/`Any`
  imports masked by PEP 563).

### Removed

- The flat `univ_defs.py` module (replaced by the layered package).

### Migration

For consumers of the legacy `univ_defs.py`:

```python
# before
import univ_defs
from univ_defs import parse_datetime, Options, LLMs

# after
import emmykit as ek
from emmykit import parse_datetime, Options, LLMs
```

A single string replacement (`univ_defs` → `emmykit`) covers every
documented import path. Underscore-prefixed names are not part of the
public API and may break across releases.
