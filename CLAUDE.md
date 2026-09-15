# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Practice project for learning multi-agent orchestration mechanics against the raw Anthropic Messages API — no agent framework (LangGraph/CrewAI/etc). An orchestrator agent decomposes a user question into sub-topics and dispatches worker agents (each with server-side web search) to research each one, then synthesizes a final answer. Goal is understanding the mechanics, not production use.

## Commands

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...        # required to actually run; not needed for tests

python main.py "What caused the fall of the Roman Empire?"   # run
python main.py                                                # prompts via input() if no arg

pytest -v                              # run all tests — no real API calls, no cost
pytest tests/test_orchestrator.py -v   # single file
pytest tests/test_worker.py::test_research_resumes_after_pause_turn -v   # single test
```

Tests never call the real API — `client.messages.create` is replaced with `unittest.mock.Mock`/scripted `SimpleNamespace` responses. Keep it that way; a real end-to-end run is done manually with `python main.py`, not in the test suite.

## Architecture

```
main.py  →  orchestrator.run(client, question) -> str
              loop (max MAX_TURNS): client.messages.create(model=ORCHESTRATOR_MODEL, tools=[research_tool])
                while stop_reason == "tool_use":
                  for each tool_use block named "research": call worker.research(client, topic)
                  append all tool_results as one user message, continue loop
                return final text block on stop_reason != "tool_use"

              worker.research(client, topic) -> str
                client.messages.create(model=WORKER_MODEL, tools=[web_search])
                web_search is a server-side tool; if stop_reason == "pause_turn" (search hit
                its own internal iteration limit), append the assistant turn and resume —
                up to 3 turns total — then join and return all text blocks
```

- `config.py` — model ID constants (`ORCHESTRATOR_MODEL`, `WORKER_MODEL`) and `get_client()`, which raises a clear `RuntimeError` (no stack trace) if `ANTHROPIC_API_KEY` is unset.
- `orchestrator.py` — the orchestrator's agentic loop. `research` is declared as a client-side tool (schema only, `RESEARCH_TOOL`); when Claude calls it, the orchestrator dispatches synchronously to `worker.research()` per tool_use block (sequential, not parallelized — see Out of Scope) and returns all results as `tool_result` blocks in a single user message. Loop is bounded by `MAX_TURNS` and raises `RuntimeError` if exceeded.
- `worker.py` — one worker call using the server-side `web_search_20250305` tool (the basic variant; `web_search_20260209`'s dynamic filtering isn't supported on `claude-haiku-4-5`). Loop bounded to 3 turns total to handle `pause_turn` resumption.
- `main.py` — CLI entry point; catches `RuntimeError` from `config.get_client()` and general exceptions from `orchestrator.run()`, printing `Error: {message}` and exiting non-zero instead of a traceback.

Design rationale and full spec: `docs/superpowers/specs/2026-09-15-multi-agent-research-assistant-design.md`. Plan: `docs/superpowers/plans/2026-09-15-multi-agent-research-assistant.md`.

## Out of scope (intentional, don't "fix")

- Worker calls are sequential (`for` loop), not threaded/async in parallel.
- No persistence or multi-turn conversation memory across CLI runs.
- No retry logic beyond the SDK's built-in default (`max_retries=2`).
- `web_search` tool errors (e.g. `max_uses_exceeded`) are surfaced as-is in the worker's returned text, not treated as a hard failure — a partial research answer still has value as orchestrator context.
