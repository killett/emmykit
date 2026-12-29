# Hygiene notes

A running log of smells that hygiene passes looked at and **deliberately kept**,
with the reason, so later passes don't argue about them again. Locations are
`module.function`, not line numbers, which drift.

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

This pass changed no code; its findings went to the owner. It was the first to
see the `llm` package of the December rewrite. Kept:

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
