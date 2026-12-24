# PROGRESS

Read this first in every session (see `AGENTS.md`).

## Current work

**Modernizing the LLM module** — brainstorming, started 2026-12-23.

- Research notes: `docs/superpowers/specs/2026-12-23-llm-modernization-research.md`
- Design doc: `docs/superpowers/specs/2026-12-23-llm-modernization-design.md`
  — **approved by the owner on 2026-12-24**.
- Plan for stages 0 and 1 and the scores spike:
  `docs/superpowers/plans/2026-12-24-llm-catalogue-and-policy.md`.
  Task state lives in the `.tasks.json` beside it, not here.
- Later stages (2 scores, 3 transport and client, 4 limiter, 5 optional
  extras) each get their own plan when their inputs exist: the owner's
  accepted scoring rule, and the fixtures from the owner's live smoke script.
- Inputs: `src/emmykit/llm/__init__.py`; `model_registry/` and `old_conversation/`
  (both untracked, the owner's material — read, do not commit or edit
  without being asked).
- **Next action:** the owner answered both reviews on 2026-12-24 (see
  "Cross-cutting decisions"). The policy-file changes the owner accepted
  are applied. Next: Task 14 (wrap-up), the whole-branch review, and the plan
  for stage 2. All twelve build tasks of the plan are done and reviewed; the
  work is on branch `llm-catalogue-and-policy`, not merged.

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
- LiteLLM also honours provider base-URL variables: with `OPENAI_BASE_URL`
  set, a cleared `openai/...` model is sent to that URL with the OpenAI key,
  because remote models are given no `api_base`. This is not new; the fix
  belongs to the stage 3 transport work.
- Tokens for a local model are only estimated, by counting words and
  punctuation. A better count (the server's own tokenize endpoint) belongs
  to the stage 3 transport work.
- From design section 5.2, deferred to the stage 3 plan: filling a missing
  limit or price from LiteLLM's cost map and reading its `deprecation_date`;
  asking the transport whether a host's credentials are present.
- `src/emmykit/__main__.py` does not exist, although the owner's global
  rules ask for a runnable package. Not part of the LLM work.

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
- `model_registry/model_registry.py` cannot refresh: the Artificial Analysis
  endpoint it calls was retired on 2026-11-04 and returns HTTP 410.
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

1. Is `cleared` about the originating lab, the host, or both?
2. How much may the public API (`LLMs`, `LLMConfig`, `send_prompt`) change?
3. Answered 2026-12-23: see Cross-cutting decisions.
4. Answered 2026-12-24: see Cross-cutting decisions.
