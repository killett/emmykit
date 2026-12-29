# Hygiene notes

A running log of smells that hygiene passes looked at and **deliberately kept**,
with the reason, so later passes don't argue about them again. Locations are
`module.function`, not line numbers, which drift.

The pass of 2026-12-29 changed no code, so what it found and left open is
logged here too, under "Open findings" at the end. Delete an entry there once
it is fixed or decided.

## Pass of 2026-10-18/19 (whole repo)

### Kept because the design asks for it

- **No linter or formatter config.** The owner's decision; not to be re-suggested.
- **Code layout from the `univ_defs.py` split**: aligned assignments, one-line
  `if …: logging.debug(...)`, "extracted from univ_defs.py" module docstrings,
  "for mypy" asserts. docs/design.md §4.5 and §6 asked for a verbatim copy;
  `constants.IGNORED_CODES` explains the style codes it tolerates.
- **`if logging.getLogger().isEnabledFor(logging.DEBUG):` guards.** Not
  redundant: an unguarded `logging.debug()` installs a stderr handler on the
  root logger. Moving to `getLogger(__name__)` would be a library-wide decision.
- **`fallback_logging_config()` at the top of public functions.** Its documented
  purpose (`logging_utils.fallback_logging_config`). The exception is code that
  runs at import, which must not configure logging (`hosts.get_computer_name`
  with `rawlog=True`, tested in `tests/test_hosts.py`).
- **Third-party imports inside function bodies.** A bare install is
  stdlib-only (docs/design.md §2, `[project.optional-dependencies]`).
- **`lint._make_format_checker` building `_FormatChecker` at import.** A benign
  forward reference (docs/design.md §2, §3.2).
- **`palette` missing from `__init__`'s submodule scrub list**, and
  **`options` importing the private `palette._mix`**: both explained where they
  occur.
- **"32 submodules" in the README and in `__init__`.** Correct: 32 public
  modules plus `_version`. (The audit miscounted it as 33.)

### Kept because they still do a job

- **`json_io._coerce_log_mode`**: lets Options JSON written before 0.5.0 load.
- **`safe_paths._is_file` / `_is_dir` / `_IS_PY_3_13`**: needed while the
  floor is Python 3.12; drop together once it is 3.13.
- **`embedded_scripts.SETUP_CARTOPY_SCRIPT`**: the module comment says why it
  outlived the other script constants in 0.4.0.
- **`humanize.human_bytesize`'s legacy quirks** and its `promote` /
  `clamp_non_finite` flags: pinned by `tests/_baseline_human_bytesize.json`.
- **`AdaptiveDateFormatter`'s class swap in `__init__`, `__reduce__` /
  `_new_without_init`, and `_FormatterBase = object` at run time**: see
  CHANGELOG 0.6.1–0.6.3 and the inline comments.
- **`datetime_utils._TZ_ABBREV_TO_ZONE` choosing one zone for CST and IST**:
  flagged in comments there. **`numeric_helpers._UNIT_SECONDS` leaving out
  Ms/Ps/Zs/Ys**: casefold collisions, explained there.
- **The five near-identical `except` blocks in `hosts.get_hostname_*`**: a
  shared helper would change the logged method name, because
  `return_method_name()` reads its caller's frame.
- **Broad `except Exception` blocks that carry an intent comment**
  (`io_subprocess.my_popen`, `io_subprocess.my_fopen`,
  `hosts.get_computer_name`, `treeview`, `text`, `llm`, `media`).
- **`llm`'s overridable hooks** (`_default_candidate_models`,
  `_after_selection`) and the `alternative_model` overloads.
- **`lint.run_mypy`'s unused `options` parameter**: kept for a uniform
  signature, as its docstring says.
- **Tests:** JSON tag literals written out in `tests/test_json_registry.py`
  (they pin the contract independently of the module); tests of the private
  `palette._shift_to_contrast` and `humanize._resolve_as_unit` (the guards
  can't be reached through the shipped palettes); `eval(raw)` in
  `tests/test_humanize._decode_value` (only evaluates numeric literals the
  test file wrote, as its comment says).

### Left for now: not clearly an improvement, or tied to an open bug

- **The five recursion guards in `json_io._to_jsonable` /
  `_encode_registered`.** One helper would have to pass the recursion marker
  through the tuple and set branches' post-processing, which reads worse than
  the explicit copies.
- **The bugbear options built twice**: as command-line flags in
  `lint._gather_via_cli` and as keyword arguments in `run_flake8`. They feed
  two different flake8 interfaces, so one helper would need both shapes.
- **`safe_paths`' suppressed-errno debug log, written four times.** A helper
  must keep `return_method_name()` pointing at the right frame, and `safe_paths`
  is a third covered by tests.
- **`llm`'s `getattr(cfg, …, default)` calls and the `"multi_objective"`
  literal.** Best cleaned up with `llm`'s other open bugs. (Corrected
  2026-12-29: this note also listed a `9e9` unknown-price placeholder as an
  open bug. The December rewrite removed it: an unknown price is now marked
  `meta["price_unknown"]` in `LLMs._build_model_info` and handled in
  `LLMs._pool_of`. One `getattr(cfg, …, default)` is left, in
  `LLMs._probe_provider_available`. The `9E99` of `_DEFAULT_MODEL_PARAMETERS`
  is another sentinel, which PROGRESS.md lists.)
- **Private entries in `tools/_layout.json`.** Only public names are read now;
  the private ones served the deleted `tools/extract_symbols.py`. Deriving the
  whole map from the module ASTs would retire the file.

## Pass of 2026-12-29 (whole repo, audit only)

This pass changed no code. It was the first to see the `llm` package of the
December rewrite. What it kept comes first; what it found and left open is
under "Open findings" below.

### Kept because the copies model different things

- **Two duration parsers, each with its own `_SECONDS` table.**
  `llm.rate_limits._duration` reads a reset header such as `100ms` or `7m12s`;
  `llm.litellm_transport._named_delay` reads a delay out of the words of a
  refusal. Different grammars.
- **Two mappings from an HTTP status to a kind of error**:
  `llm.litellm_transport.classify` and `llm.local_transport._refusal`. They
  differ on purpose: a 403 is a model that is not available from a provider and
  an account refusal from a local server, and each has a test
  (`tests/test_llm_litellm_transport.py`, `tests/test_llm_local_transport.py`).
- **`llm.transport.whole_number` and `llm.rate_log._count`**: the second adds
  the bound of what SQLite holds.
- **`_message` in both `llm.litellm_transport` and `llm.local_transport`**:
  different inputs.

### Kept because a test or the public surface pins them

- **`llm.transport._delta_text`**, which reads a streamed fragment although
  neither transport asks for a stream (`llm.local_transport` sends
  `"stream": False`). It is one of the shapes the public `reply_text` accepts,
  and `tests/test_llm_transport.py` has cases for it.
- **The debug line "refresh skipped: it failed less than an hour ago" in
  `llm.refresh._refresh_if_due`**, which says `REFRESH_RETRY_AFTER` in words.
  It is log text, so changing it is not behavior-preserving.
- **`SPEED_PROMPT` written out again in `tests/test_llm_live_check.py`**: it
  pins the prompt that `scripts/llm_live_check.py` sends, like the tag literals
  of `tests/test_json_registry.py`.

### Left for now: not clearly an improvement

- **`llm.__main__._stale` repeating the test of `llm.refresh._age`** (no time,
  or a time without a zone, is unknown). Three lines; the limit is shared
  (`STALE_WARNING_AGE`) and the two report differently.
- **`LLMs._build_model_info` and `LLMs._hydrated` reading the public
  `model_info` back**, and the names `_old_shape` / `_old_shapes`. Consistent
  as long as that view is built one-to-one from the catalogue rows.
- **The same decisions tested at two levels**: through `LLMs.apply_config` in
  `tests/test_llm.py` and through `load_rows` in `tests/test_llm_loading.py`.
  `load_rows` also serves the command line, and the `LLMs` tests check the
  warnings and `model_info` too.
- **`NOW`, `OLD`, `LOGGER` and `_warnings` written out in both
  `tests/test_llm_refresh.py` and `tests/test_llm_scores_refresh.py`.** The
  two files test the two halves of `llm/refresh.py`, whose split PROGRESS.md
  defers; the copies would then part.
- **Test constants that arrived after the tests that could use them**: `MINI`,
  `LUNA`, `SOL`, `LOCAL`, `PAID` and `ELSEWHERE` in `tests/test_llm.py`, `D`
  and `BOX` in `tests/test_llm_failover.py`. Older tests still spell the
  values out; replacing them all is churn.
- **The second assertion of
  `tests/test_hosts.test_computer_name_constant_matches_a_fresh_lookup`**,
  which repeats the expression that defines `hosts.IS_NASA_COMPUTER`.
- **The `if logger.isEnabledFor(logging.DEBUG): logger.debug(...)` guards in
  `io_subprocess.my_popen` and `my_fopen`.** Since 0.11.0 these call a
  `Logger` object, which installs no handler, so the reason given above for
  guarding `logging.debug()` does not apply to them. They are harmless and
  match the rest of the file.

### Open findings

Audited at commit `778553f`. Nothing below has been fixed or decided. An entry
marked *unchecked* rests on one reviewer's reading; the others were checked
against the code a second time.

#### Safe to fix: low risk and strictly behavior-preserving

A docstring edit under `src/` also needs the README regenerated.

Source:

- **Redundant.** The vLLM address fallback (`VLLM_BASE_URL` unless the config
  sets one) is written out in both `LLMs._warn_unknown_limits` and
  `LLMs._configured_endpoints`.
- **Redundant.** `_MOST = 2**63 - 1` in `llm.rate_log` repeats
  `llm.rate_limits._MOST`; the module already imports from `rate_limits`.
- **Redundant.** `LiteLLMTransport._pinned` calls `can_pin()` and then
  `obstacles()`, and `can_pin` is `not obstacles(...)`. Change the call site
  only: `can_pin` is public.
- **Redundant.** `llm.scores_data.reduce_benchmarks` spells out what
  `_mappings` does; the other five sites call the helper.
- **Dead.** Standard-library imports inside a function that repeat a
  module-level import: `math` in `LLMs._rough_token_count`, `os` in
  `network._should_use_proc_cap`, `urllib.request` in
  `network._build_http_opener` and `network._http_probe`.
- **Dead.** `except subprocess.CalledProcessError` in
  `system.is_process_running`: `subprocess.run` is called without
  `check=True`, so it cannot fire.
- **Dead.** The "is not a file" check in `text.fix_mojibake`, right after
  `ensure_file()` has raised for the same condition.
- **Structural.** `lint._gather_flake8_issues` is a one-hop wrapper around
  `lint._gather_via_cli`, left when `_gather_via_app` was deleted. Merging them
  also touches `tools/_layout.json` and the October note on the bugbear
  options.
- **Magic.** The format `"%(asctime)s - %(levelname)s - %(message)s"` is
  written in both `logging_utils.fallback_logging_config` and
  `logging_utils.configure_logging`. Share the string only: one sets a
  `datefmt` and the other does not.
- **Naming.** Annotations in `datetime_utils` use `dt`, `np` and `pd`, which
  the module never binds, since the imports are inside functions:
  `format_date_range`, `parse_timezone`, `decimal_year_to_datetime`,
  `_parse_iso`, `_finalize_datetime`, `parse_datetime`,
  `_normalize_to_datetime` and the alias `AnyDateTimeType`. Imports under
  `TYPE_CHECKING` settle it.
- **Documentation.** Comments and docstrings that contradict the code:
  - `LLMConfig`: the comments on `weight_TTFT` and `weight_speed` say the
    reverse of what the `multi_objective` strategy computes, and the comment
    above the weights names `_resolve_config()`, where the defaults are set
    in `LLMs._hydrated`.
  - `LLMs._build_model_info`: the comment on `price_unknown` names
    `_selection_pool()`; unknown prices are handled in `LLMs._pool_of`.
  - `LLMs._provider_of`: the docstring says requests are logged under this
    name. They are logged under `LLMs._logged_provider`.
  - `llm.models_dev`: the module docstring repeats `FORMAT_VERSION` as the
    literal 2.
  - `llm.refresh._read_file` parses every file as layer `"stale-cache"`, the
    snapshot included, and its docstring does not say so.
  - *Unchecked:* the comment on `_SET_BY_LOADING` in `llm` names only
    `alternative_model()` (`LLMs._find_late_servers` restores them too); the
    "Hard caps first" comment in the `multi_objective` key sits over code
    that only warns; `lint.interactive_flake8` and
    `lint._gather_flake8_issues` present `options.bugbear_choice` as the
    caller's choice, though `run_flake8` overwrites it;
    `media.get_video_duration_seconds` lists a `ValueError` that no path
    raises and omits `subprocess.TimeoutExpired`; `media.set_system_volume`
    says `change_mute` mutes "instead of" setting a volume, though both paths
    set it; the step comments of `media.find_ffmpeg` are numbered out of
    order; `network._check_once` speaks of a total time budget where it is
    one per step; the comment on `humanize._SI_FULL_MULTIPLES` ("only
    reachable in `mode="full_si"`") predates `as_unit`;
    `diff_view.diff_and_confirm` credits `my_fopen()` with a `ValueError` that
    `ensure_file` raises; `io_subprocess.my_fopen` documents `rawlog` as a
    log format, though it also silences every message;
    `safe_paths.ensure_dir` omits its `ValueError` for symlinks;
    `files.filename_format` lists `.tar.gz` as a known extension; a comment
    in `logging_utils.configure_logging` says "current working directory"
    where the default is `./logs`.

Tools and scripts:

- **Dead.** `_read_module_source` in `tools/generate_readme.py` returns
  `lines` and `tree`, which its one caller, `_gather`, never reads.
- **Documentation.** The module docstring of `tools/generate_readme.py` names
  `/workspace/emmykit/README.md`; the script writes `README.md` at the repo
  root. *Unchecked:* four more comments there disagree with the code
  (`ModuleRenderRule` on a name in both `omit` and `condense.names`; drop
  notes said to be prepended; `_value_preview` on `embedded_scripts`;
  `_inline_comment_for_lineno` on "just after the assignment").
- **Magic.** `scripts/llm_live_check.py` writes `case.name == "speed"` five
  times, in `_observed`, `run_library` and `_print_library`.
- **Documentation.** `main` in `scripts/llm_live_check.py`: the Returns text
  does not say that a speed case without a measured speed also gives 1.

Tests:

- **Typing.** `CONFIG`, `STRICT`, `LENIENT` and `PAID` in `tests/test_llm.py`
  are inferred as `dict[str, bool]` or `dict[str, object]` and passed as
  `LLMConfig(**…)` at about 165 sites. Annotating them `dict[str, Any]`
  clears 2,062 of the 2,132 errors that `mypy .` reported.
- **Dead.** `raising=False` in three tests of `tests/test_llm_refresh.py`
  (`test_http_fetch_returns_a_chunked_body_whole`,
  `test_http_fetch_stops_a_body_over_the_size_cap`,
  `test_http_fetch_stops_a_trickled_body_at_the_time_limit`). The constants
  exist, so the flag only hides a rename, after which the tests would run
  against the real limits. `_MODULE` there is the same leftover.
- **Dead.** `SONNET` in `tests/test_llm_live_check.py`; the alias `Send` in
  `tests/test_llm_litellm_transport.py`; `world.asked.clear()` in
  `test_a_host_is_put_off_for_one_run_only` and
  `test_a_host_that_hangs_is_put_off_until_its_model_is_back`
  (`tests/test_llm_failover.py`), where `asked` is not read afterwards.
- **Redundant.** Copies with one reason to change:
  - `CREDIT_PROMPT`, `QUOTED` and `OWN_WORDS` in both
    `tests/test_llm_local_transport.py` and
    `tests/test_llm_litellm_transport.py`.
  - `TB_MAX`, `DEEP_SWE` and `METRICS` in both
    `tests/test_llm_scores_refresh.py` and `tests/test_llm_scores_data.py`;
    they equal `sample_rule().code_metrics` of `tests/_llm_samples.py`.
  - `_errors` in both `tests/test_lint.py` and `tests/test_introspection.py`.
  - Seeding a speed in the rate log: `_measured` in `tests/test_llm.py`,
    `_floored` in `tests/test_llm_complete.py`, and three tests there that do
    it inline.
  - `root_with_sentinel` in `tests/test_logging_utils.py`, an older copy of
    `unconfigured_logging` in `tests/_helpers.py`.
  - `test_it_works_without_litellm` (`tests/test_llm_local_transport.py`) and
    `test_signatures_match_baseline_under_another_home`
    (`tests/test_public_api.py`) start a subprocess by hand where
    `run_python` of `tests/_helpers.py` exists.
  - The local class `LibraryMissingError`, defined twice in
    `tests/test_llm_failover.py`.
  - *Unchecked:* `_data` in `tests/test_llm_scores.py` and `_scores` in
    `tests/test_llm_cli.py` repeat `sample_scores()` of
    `tests/_llm_samples.py`; the Google host and row of `_with_google` in
    `tests/test_llm.py` are built again inline in two tests.
- **Naming and documentation.** Text that describes an earlier design:
  - The module docstring of `tests/test_llm.py` ("run entirely offline …
    every real socket connection fails"): the tests that use
    `this_machine_only` connect to 127.0.0.1.
  - `test_model_info_keeps_the_old_shape` (`tests/test_llm.py`) and
    `test_build_model_info_keeps_a_missing_table_skill_unknown`
    (`tests/test_llm_selection.py`).
  - The header "what the package offers" in `tests/test_llm_complete.py`,
    which fits only the first test under it.
  - The row comments of `test_a_quoted_prompt_is_not_about_the_account`
    (`tests/test_llm_litellm_transport.py`), which state the fault that a
    row catches as if it were the behaviour.
  - *Unchecked:* `test_the_file_states_its_new_format` and a docstring in
    `tests/test_llm_live_check.py`, and
    `test_the_sample_helper_holds_both_documents` in
    `tests/test_llm_scores_data.py`, describe the change that added them.
- **Naming.** Tests assign the private `ScriptedTransport._otherwise` of
  `tests/_llm_fakes.py`; it should be public.
- **Naming.** `tests/test_llm_scores.py` is the only test module that imports
  a helper relatively (`from ._llm_samples`).
- **Magic.** `tests/test_llm_cli.py` takes the five skill cells with
  `[-6:-1]` in five places.

#### Needs the owner's decision

- **An unknown `selection_strategy`.** `LLMs.apply_config` silently uses
  cheapest and still stores the unknown name, which `describe_selection()`
  then reports. `LLMs.alternative_model` raises `ValueError` for the same
  name. Making them agree changes behavior.
- **Fields that are written and never read**: `HostInfo.openai_compatible`,
  `CatalogueEntry.open_weights` and `Catalogue.family_labs` in
  `llm.catalogue`. All three are public, and the first two are keys of
  catalogue file format 2.
- **`PolicyError` is imported into `emmykit.llm` and not used there.** The
  package has no `__all__`, so nothing says whether it is a re-export.
- **Loading the scores for a catalogue is coded twice**, in
  `LLMs._load_models` and in `main` of `llm.__main__`, and the `refresh`
  argument has drifted: `LLMs` passes `"never"` unless the catalogue came from
  the cache, and the command line always passes its mode.
- **`_mapping`, `_text` and `_parse_time` are identical in `llm.models_dev`
  and `llm.scores_data`.** One home for them needs a new private module, which
  touches the layout pins.
- **"Is this an OpenAI model" is decided two ways** in the fallback token
  count: by the host's display name in `LLMs._count_chat_tokens`, and by host,
  lab or name prefix in `LLMs._count_text`. Making them agree changes
  estimates.
- **About 100 lines of docstring-style checking in `lint` cannot run.**
  `_FormatChecker` is only ever built with the default `doc_style="None"`, so
  `_check_docstring_style` returns at once. A note-to-self `logging.warning`
  sits in the dead part.
- **`introspection.if_filepath_then_read`.** Its `except` clauses for
  `FileNotFoundError`, `PermissionError` and `UnicodeDecodeError` are
  unreachable, since `my_fopen` returns `None` for all three, and the
  docstring promises a re-raise.
- **`media.extract_and_concatenate_segments(subtitle_file)`.** The required
  argument is only printed; ffmpeg never gets it. Public signature.
- **A commented-out ipinfo block in `system.detect_country`**, which names a
  variable that exists nowhere (`ipinfo_timeout_seconds`).
- **Private names imported across modules**: `file_io._replace_atomically` by
  `llm.refresh`; `llm.policy._unknown_hosts_error` by `llm` and
  `llm.__main__`; `llm.local._without_secrets` by `llm`.
- **`llm.failover._MAX_DETAIL` and `llm.transport.MAX_MESSAGE`** are both
  300, the length an error text is cut to.
- **The fixture that refuses sockets, clears the environment and fakes keys
  is written out per file**: `offline_with_openai_key` and
  `this_machine_only` in `tests/test_llm.py`, `environment` in
  `tests/test_llm_complete.py`, `world` in `tests/test_llm_outages.py`, and
  inline in `tests/test_llm_cli.py` and `tests/test_llm_snapshot.py`. The
  lists of variables have drifted (see the possible bugs), and fake clocks
  are rebuilt per file too. One shared fixture is a medium-risk change.
- **Tests that check less than they say.**
  `test_llm_section_carries_the_module_docstring`
  (`tests/test_readme_generator.py`) takes a slice that now also spans the
  `llm.failover` section. `test_shifting_stops_as_soon_as_the_threshold_is_met`
  (`tests/test_palette.py`) would pass for a result of `#FFFFFF`.
- **`OPENAI` in `tests/test_llm_rate_limits.py`** equals `OPENAI_LIMITS` of
  `tests/_llm_fakes.py`, beside `ANTHROPIC` and `MISTRAL` samples that exist
  only there. Import the shared one, or move all three.
- *Unchecked:*
  - `llm.failover._is_unsent` and `_Run._sent` use "sent" in another sense
    than `TransportError.sent`.
  - A broad `except Exception` without an intent comment in
    `lint.multireplace` (silent when `verbose=False`) and twice in
    `json_io.from_jsonable`.
  - `_every_chat_row` in `llm.__main__` repeats a filter of `llm.loading`
    ("an override of a row that exists but was left out is not misspelt").
  - `io_subprocess.my_fopen` repeats the pair "log an error, or an info if
    errors are suppressed" eleven times.
  - Two `__file__` leftovers of the single-file days: `files.verify_script`
    logs that the script is "in" `files.py`, and
    `treeview.treeview_new_files` hides only its own module.
  - `test_build_model_info_keeps_a_missing_table_skill_unknown` patches three
    private methods to assert what tests through `list_candidates()` cover.
  - `test_check_knows_the_litellm_name_of_a_host` and
    `test_refresh_reports_success` (`tests/test_llm_cli.py`) each assert a
    subset of what another test of the same call asserts.
  - `test_the_first_metric_wins_over_a_better_later_one`,
    `test_a_parent_must_be_strictly_earlier` and
    `test_a_skill_of_zero_is_known` (`tests/test_llm_scores.py`) each assert
    one row of a table that another test checks in full.
  - `scripts/llm_live_check.py` reads the private `LLMs._hosts` and
    `LLMs._entries`.
  - The comment on `LAYER_ORDER` in `tools/generate_readme.py` says that
    sections come out top-down, but two entries sit out of order.
  - `tests/test_llm.py` uses names hundreds of lines before it defines them,
    and its strict-mode tests are in two places.
  - `RateLog._open`: PROGRESS.md says that the condition
    `new or wait >= _SEND_WAIT` is no longer needed. The reviewer agrees and
    adds that the comment above it is stale, but that dropping it is not
    neutral: `finish()` and `release()` would then also try to switch a file
    to WAL.

#### Possible bugs

Not hygiene: each needs its own fix, with a test.

Confirmed by running:

- **`diff_view.my_diff`** (default `diff_choice`): the check that skips the
  `---` and `+++` file headers also drops body lines. A deleted line
  `-- sql comment` is not shown, and the line after it is numbered one too
  low. An added line that starts with `++` is caught by the same check.
- **`datetime_utils.parse_datetime`**: the error for a string that cannot be
  parsed runs two sentences together ("…timezone (UTC).Failed to parse…").
- **`datetime_utils.parse_datetime`** raises `TypeError` ("unknown format")
  for an instance of a subclass of `datetime.datetime`. Possibly intended.
- **`_inline_comment_for_lineno` in `tools/generate_readme.py`** catches
  `tokenize.TokenizeError`, which does not exist; the name is `TokenError`.
  Unreachable in practice, as the text has just passed `ast.parse`.

Confirmed by reading:

- **Root `logging.debug()` without the `isEnabledFor` guard**: twice in
  `LLMs._settle`, and once each in `RateLog.reserve`, `finish`, `release`,
  `learned` and `speeds`. In a program without logging set up, the first one
  reached installs a stderr handler, which the guards exist to prevent (see
  the pass of October).
- **`LLMs._probe_provider_available`**: `availability_probe_ttl_sec=0`
  becomes 60 s through `float(… or 60.0)`. The reviewer adds that 0 means
  "ask every time" where the same setting is used elsewhere (*unchecked*).
- **`LLMs._count_text`**: when no transport can count, a `gpt-6` name gets
  `cl100k_base`, because the list of newer families stops at `gpt-5`. It
  affects an estimate only.
- **`introspection.if_filepath_then_read`**: an existing empty file logs
  "Could not read file" at ERROR and returns `""`.
- **`logging_utils.return_method_name`** calls `frame.clear()` on a frame
  that is still running, which always raises; a DEBUG line "Failed to clear
  frame" follows each time. The reviewer ran it.
- **`system.is_process_running`**: a failure of `pgrep` itself returns False
  without a word.
- **`run_raw` in `scripts/llm_live_check.py`**: `usage = answer["usage"] or
  {}` is followed by `usage[name]`, so an answer without usage raises
  `KeyError` after paid requests. `choose_cases` there adds the "library"
  case twice for a provider whose priced models all refuse a temperature.
- **`world` in `tests/test_llm_outages.py`** does not clear
  `EMMYKIT_LLM_POLICY` or `LLM_MODEL_SCORES_JSON`, which `environment` in
  `tests/test_llm_complete.py` does. A value in the developer's shell is then
  read by the tests of that file.
- **`environment` in `tests/test_llm_complete.py`** does not clear `*_PROXY`,
  which the three other fixtures that drive the real LiteLLM do.

Unchecked:

- **Logging before `fallback_logging_config()`**: `lint.run_flake8` logs
  before it calls it, and `lint.run_mypy`, `safe_paths.ensure_file`,
  `files.verify_script` and `system.detect_country` log without calling it.
  As the first emmykit call of a program without logging, they leave the root
  logger at WARNING and later INFO lines are lost: the failure that 0.11.0
  fixed for `my_fopen` and `my_popen`.
- **`files.filename_format("abc def ghi", max_length=7)`** gives `abc`, and
  `max_length=8` gives `abc_def_`; a comment there describes a check that the
  code does not make.
- **`llm.litellm_transport.classify`**: a connection that the provider resets
  after the request went out is classed as "could not connect"
  (`_is_no_connection`), with `sent=False`. The host then rests as
  unreachable and the rate-log reservation is released. The stage 3 plan and
  a test ask for this mapping, so it may be intended.
- **`safe_paths.safe_exists`** may answer differently on Python 3.14, if
  `Path.exists()` there returns False for any `OSError`. Not run: it is from a
  reviewer's memory of the documentation.
