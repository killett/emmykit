# PROGRESS

Read this first in every session (see `AGENTS.md`).

## Current work

**Modernizing the LLM module** — brainstorming, started 2026-12-23.

- Research notes: `docs/superpowers/specs/2026-12-23-llm-modernization-research.md`
- Design doc: not written yet (no approach chosen).
- Plan: none yet.
- Inputs: `src/emmykit/llm.py`; `model_registry/` and `old_conversation/`
  (both untracked, the owner's material — read, do not commit or edit
  without being asked).
- **Next action:** the owner answers which endpoints their programs call
  (open question 1 below); then lay out two or three approaches for them to
  pick from, then write the design doc.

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

None yet.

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
- `python3` in the container is a wrapper that runs pixi; use
  `/usr/bin/python3` for scratch scripts that must not touch the project
  environment.

## Open questions

1. Which endpoints do the programs actually call, at home and on the NASA
   machines: only OpenAI / Anthropic / Mistral direct plus local Ollama or
   vLLM, or also cloud platforms, aggregators or an institutional gateway?
2. Is `cleared` about the originating lab, the host, or both?
3. How much may the public API (`LLMs`, `LLMConfig`, `send_prompt`) change?
4. Must LiteLLM stay the transport, or may it become optional?
