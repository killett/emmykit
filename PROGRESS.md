# PROGRESS

Read this first in every session (see `AGENTS.md`).

## Current work

**Modernizing the LLM module** — started 2026-12-23. Stages 0 and 1 of the
design (the package move; the catalogue and the cleared policy) are built
and reviewed on branch `llm-catalogue-and-policy`, which is not merged.

- Research notes: `docs/superpowers/specs/2026-12-23-llm-modernization-research.md`
- Design doc: `docs/superpowers/specs/2026-12-23-llm-modernization-design.md`
  — **approved by the owner on 2026-12-24**.
- Plan for stages 0 and 1 and the scores spike, all 15 tasks done:
  `docs/superpowers/plans/2026-12-24-llm-catalogue-and-policy.md`.
  Task state lives in the `.tasks.json` beside it, not here.
- Scores spike report, with the rule the owner accepted:
  `docs/superpowers/specs/2026-12-24-llm-scores-spike.md`.
- Plan for stage 2 (scores), written 2026-12-24, not started:
  `docs/superpowers/plans/2026-12-24-llm-scores.md`, with its own
  `.tasks.json`.
- Later stages (2 scores, 3 transport and client, 4 limiter, 5 optional
  extras) each get their own plan. Stage 2 needs nothing more from the
  owner. Stages 3 and 4 need the fixtures from the owner's live smoke
  script.
- Inputs: `src/emmykit/llm/`; `old_conversation/` (untracked, the owner's
  material — read, do not commit or edit without being asked).
- **Next action:** the fixes for the whole-branch review of
  `llm-catalogue-and-policy` are committed (the review, the brief and
  `fix-wave-report.md` are in the git-ignored folder
  `.superpowers/sdd/2026-12-24-llm-catalogue-and-policy/`, whose
  `progress.md` is the execution ledger). Have them reviewed, then
  copy the ledger's rulings into the stage 1 plan. Then carry out the
  stage 2 plan on the same branch.

## Deferred items

- `pixi.lock` covers `linux-aarch64` only. The other three platforms need a
  `pixi install` on the macOS host.
- The git pre-commit hook is not installed. Installing it from the container
  would write a container-only Python path into the bind-mounted repo.
- `python -m build` (RELEASING.md step 5) is not in the pixi environment.
- `pyproject.toml` has no ruff or mypy configuration. `pixi run lint` reports
  about 600 findings and `pixi run format` would rewrite 68 files. Neither
  has been applied.
- `tests/test_llm.py::test_prompt_filling_the_context_window_is_a_value_error`
  fails instead of skipping when litellm is not installed.

- The LiteLLM send path honours proxy environment variables, so a local
  endpoint's key and prompts can pass through a proxy unless `NO_PROXY`
  covers the host. The fix belongs to the stage 3 transport work. (Local
  *discovery* already bypasses proxies.)
- LiteLLM also honours provider base-URL variables such as
  `OPENAI_BASE_URL`, because remote models are given no `api_base`. Strict
  mode now refuses a host that one of them (or `litellm.api_base`)
  redirects; outside strict mode there is only a warning. Passing the
  address explicitly belongs to the stage 3 transport work.
- Tokens for a local model are only estimated, by counting words and
  punctuation. A better count (the server's own tokenize endpoint) belongs
  to the stage 3 transport work.
- From design section 5.2, deferred to the stage 3 plan: filling a missing
  limit or price from LiteLLM's cost map and reading its `deprecation_date`;
  asking the transport whether a host's credentials are present.
- `src/emmykit/__main__.py` does not exist, although the owner's global
  rules ask for a runnable package. Not part of the LLM work.

Deferred by the catalogue and policy plan (stages 0 and 1):

- llama.cpp's `/props` answer (`default_generation_settings.n_ctx`) is taken
  from its documentation and has not been checked against a live server.
  If the shape differs, a llama.cpp model's context is unknown and prompts
  are not shortened to fit. Check it with the owner's smoke script in
  stage 3.
- A local model whose served id LiteLLM would request under another name
  (for example one starting `responses/`) is refused. Stage 3's own
  transport removes the limit.
- A failed attempt in the failover loop is not logged, so a refusal or a
  provider error leaves no trace when a later candidate succeeds. Stage 3's
  `complete()` returns the attempts.
- A catalogue download whose server sends its headers very slowly can hold
  a caller past the 60 s limit; `urllib` offers no hook, so the fix is a
  watchdog thread. It needs a broken or hostile server and cannot damage
  the cache.
- `alternative_model()` starts from the resolved config, so its `hosts=`
  and `only_cleared_models=` overrides have no effect unless
  `candidate_models=[]` is passed too. Older than this work.
- A deprecated model named only in `send_prompt()` is treated as absent
  from the catalogue. Naming it in `candidate_models` or `model_filter` is
  the supported way.
- The denied name patterns are a tripwire and can be spelled around:
  `yi:34b`, `yi34b`, `deep-seek-r1` and a zero-width space inside a name
  all pass. The allowlists of hosts and labs are the gate.

## Cross-cutting decisions

- **Approach (owner, 2026-12-23):** a small core with clear seams in which
  LiteLLM stays the default transport; a standard-library adapter is a
  second path added later; `model_registry.py` is reworked into the
  catalogue builder, not discarded.

- **Endpoints in scope (owner, 2026-12-23):** OpenAI, Anthropic and Mistral
  called directly; a local llama.cpp server or vLLM later. Ollama is out
  (the owner no longer wants it). No cloud platforms, aggregators or
  institutional gateways are planned, but the owner hopes to add more
  endpoints soon, so reach must not shrink.

- **Live provider calls (owner, 2026-12-24):** the owner runs a small smoke
  script on their own machine and hands back a fixtures file. Provider keys
  never enter the build environment.
- **Design approved (owner, 2026-12-24)**, including these calls: canonical
  `host/model_id` names; `cleared` as a fail-closed allowlist of labs and
  hosts; local models cleared only by explicit declaration; unknown price is
  not zero; stages 1 and 2 released together as 0.8.0.

- **`model_registry/` and the branch (owner, 2026-12-24):** "continue. 1. delete that untracked model_registry directory. 2. stay open" — the directory is deleted, and branch `llm-catalogue-and-policy` stays open, unmerged, until stage 2 (scores) is on it.
- **Scores rule (owner, 2026-12-24):** "I like your recommendations" — the whole reply, to five questions asked together. The recommendations it accepts for scoring: coding skill uses the narrower rule (Terminal-Bench 4.1, else DeepSWE 1.1), not the mean of three benchmarks; Epoch's "Mistral Small 3.1" counts for Mistral's current Small models (general skill 0.316); Epoch's "Mistral 5 Flash Preview" and "Nano Preview" do not count for the released models. General skill stays the percentile on Epoch's capability index. Report: `docs/superpowers/specs/2026-12-24-llm-scores-spike.md`.
- **Cleared policy file (owner, 2026-12-24):** "I like your recommendations" — the whole reply, to five questions asked together. The recommendations it accepts for this file: add the name patterns a reviewer found missing (`chatglm`, `codeqwen`, `qwq`, `kimi`, `hunyuan`, `ernie`, and Yi written `yi_` or `yi `); keep an override of `true` able to clear a model whose host or lab is not on the allowlists (only the denied lists stop it), and say so in the file's header. The question "Are the four policy lists right as they stand?" carried no recommendation. The owner had the four lists in full in the same message and asked for no change; reading that as acceptance is Claude's interpretation, not the owner's words.

## Gotchas

- The sandbox entrypoint skips first-time setup in a directory that is
  already a git repository, so this repo had no lock or environment until
  commit `009d045`.
- conda-forge's ruff ships no Python module; the `lint` and `format` tasks in
  `pixi.toml` call the `ruff` binary directly for that reason.
- LiteLLM resolves to 1.73.6 in this environment (conda-forge has no
  linux-aarch64 build of recent releases). `import litellm` fetches its cost
  map from GitHub; set `LITELLM_LOCAL_MODEL_COST_MAP=True` to stay offline.
- The owner's old `model_registry/` directory (a script, its March 2026
  JSON and notes) was superseded by `emmykit.llm` and deleted at the owner's
  request on 2026-12-24. It was never tracked, so git has no copy. Design
  section 5.11 records what was carried over and how each note was answered.
- The downloads behind the scores spike report (models.dev and Epoch AI,
  2026-12-24) are in the git-ignored scratch folder
  `.superpowers/sdd/llm-spike-data/`. They
  are not in the repository; the report lists their checksums.
- `python -m emmykit.llm check --all-hosts` exits 1 on the bundled snapshot
  because the labs `xai` and `sdaia` are on neither policy list. Both occur
  only on hosts that are not cleared. Without `--all-hosts`, on OpenAI,
  Anthropic and Mistral, it prints `ok`.
- models.dev has benchmark scores for only about a third of the rows for
  OpenAI, Anthropic and Mistral (29 of 86 on 2026-12-23), about 40% of those
  rows have no `canonical_model_id`, and models released in the last few
  days have no scores yet. Unknown skill is the normal case, not an edge.
- `README.md` is generated by `tools/generate_readme.py` and
  `tests/test_readme_generator.py` fails when it is stale, so regenerate it
  in every commit that touches `src/emmykit/`. The generator's own `--check`
  always fails in a container (the hostname differs); use the test.
- The public surface is pinned by `tests/_baseline_signatures.json`,
  `emmykit.__all__` and `tools/_layout.json`; all three change together.
- `python3` in the container is a wrapper that runs pixi; use
  `/usr/bin/python3` for scratch scripts that must not touch the project
  environment.

## Open questions

None open.

Answered and recorded under "Cross-cutting decisions": what `cleared`
means (lab and host), how far the public API may change, the approach,
and the endpoints in scope.
