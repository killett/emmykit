# PROGRESS

Read this first in every session (see `AGENTS.md`).

## Current work

**Modernizing the LLM module** — brainstorming, started 2026-12-23.

- Research notes: `docs/superpowers/specs/2026-12-23-llm-modernization-research.md`
- Design doc: `docs/superpowers/specs/2026-12-23-llm-modernization-design.md`
  — **approved by the owner on 2026-12-24**.
- Plan: being written.
- Inputs: `src/emmykit/llm.py`; `model_registry/` and `old_conversation/`
  (both untracked, the owner's material — read, do not commit or edit
  without being asked).
- **Next action:** write the implementation plan from the approved design,
  stage by stage (design section 5.12).

## Deferred items

- `pixi.lock` covers `linux-aarch64` only. The other three platforms need a
  `pixi install` on the macOS host.
- The git pre-commit hook is not installed. Installing it from the container
  would write a container-only Python path into the bind-mounted repo.
- `python -m build` (RELEASING.md step 4) is not in the pixi environment.
- `pyproject.toml` has no ruff or mypy configuration. `pixi run lint` reports
  about 600 findings and `pixi run format` would rewrite 68 files. Neither
  has been applied.
- `tests/test_llm.py::test_prompt_filling_the_context_window_is_a_value_error`
  fails instead of skipping when litellm is not installed.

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
- `python3` in the container is a wrapper that runs pixi; use
  `/usr/bin/python3` for scratch scripts that must not touch the project
  environment.

## Open questions

1. Is `cleared` about the originating lab, the host, or both?
2. How much may the public API (`LLMs`, `LLMConfig`, `send_prompt`) change?
3. Answered 2026-12-23: see Cross-cutting decisions.
4. Answered 2026-12-24: see Cross-cutting decisions.
