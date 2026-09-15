# Multi-Agent Research Assistant — Design

## Purpose

Practice project to learn multi-agent orchestration mechanics from
scratch, using the Anthropic Messages API directly (no agent framework).
Goal is understanding, not production use.

## Scenario

An orchestrator agent takes a user's question, breaks it into
sub-topics, dispatches a worker agent per sub-topic to research it (web
search), then synthesizes the worker results into one final answer.

## Architecture

```
main.py
  -> orchestrator.run(question) -> str
       loop: client.messages.create(model=ORCHESTRATOR_MODEL, tools=[research_tool])
         while stop_reason == "tool_use":
           for each tool_use block named "research":
             call worker.research(topic) -> str
           append tool_result(s), continue loop
         return final text block
       worker.research(topic) -> str
         client.messages.create(model=WORKER_MODEL, tools=[web_search])
         handles its own tool loop (web_search is server-side, may span
         multiple turns) — resumes on pause_turn, up to 3 calls total,
         returns final text
```

## Components

- `config.py` — model ID constants (`ORCHESTRATOR_MODEL = "claude-sonnet-5"`,
  `WORKER_MODEL = "claude-haiku-4-5"`), and `get_client()` that reads
  `ANTHROPIC_API_KEY` and raises a clear `RuntimeError` with setup
  instructions if unset (no stack trace).
- `worker.py` — `research(client, topic: str) -> str`. Claude call with
  the server-side `web_search_20250305` tool (the basic variant —
  `web_search_20260209`'s dynamic filtering isn't supported on
  `claude-haiku-4-5`). Server tool runs entirely on Anthropic's side; if
  a response comes back with `stop_reason == "pause_turn"` (the search
  tool hit its own internal iteration limit), the function appends the
  assistant turn and resumes, up to 3 turns total, then extracts the
  final text block from the response.
- `orchestrator.py` — `run(client, question: str) -> str`. Manual
  agentic loop:
  - system prompt instructs Claude to decompose the question into
    sub-topics and call the `research` tool once per sub-topic
    (parallel tool calls allowed — one assistant turn can contain
    multiple `research` tool_use blocks)
  - `research` is declared as a client tool (schema only); when Claude
    calls it, orchestrator dispatches to `worker.research()` for each
    block and returns all `tool_result`s in a single user message
  - loop ends on `stop_reason == "end_turn"`; return the text block
- `main.py` — CLI: `python main.py "<question>"` (or prompts via
  `input()` if no arg), prints the final answer.

## Data Flow

1. User question enters via CLI.
2. Orchestrator sends question + `research` tool schema to
   `claude-sonnet-5`.
3. Claude responds with one or more `research` tool_use blocks.
4. Orchestrator calls `worker.research(topic)` for each block — each is
   an independent `claude-haiku-4-5` call with `web_search`.
5. Worker results returned as `tool_result` blocks in one message.
6. Orchestrator loop repeats until Claude returns `end_turn` with the
   synthesized answer.
7. `main.py` prints it.

## Error Handling

- Missing `ANTHROPIC_API_KEY`: `get_client()` raises `RuntimeError`
  with a one-line fix ("export ANTHROPIC_API_KEY=... — get one at
  console.anthropic.com"). `main.py` catches this at startup and prints
  the message instead of a traceback.
- API errors (rate limit, bad request, connection) during a run:
  caught in `main.py`, printed as `"Error: {message}"`, exit non-zero.
  No retry logic beyond the SDK's built-in default (`max_retries=2`).
- `web_search` tool errors (e.g. `max_uses_exceeded`): surfaced as-is
  in the worker's returned text — not treated as a hard failure, since
  a partial research answer is still useful context for the
  orchestrator.

## Testing

No real API calls in tests (avoids cost). One test file,
`tests/test_orchestrator.py`, monkeypatches `client.messages.create`
with a fake that returns scripted responses:
1. First call returns a `tool_use` block for `research("topic A")`.
2. Orchestrator should call the (mocked) `worker.research` and send
   back a `tool_result`.
3. Second scripted response returns `stop_reason: end_turn` with final
   text.
4. Assert the returned text matches and that the message history sent
   on call 2 contains the correct `tool_result` shape (`tool_use_id`
   matches, `role: user`).

This exercises the loop's control flow and message-building logic
without spending money. Real end-to-end testing happens manually once
API credits exist.

## Out of Scope

- No framework (LangGraph/CrewAI/etc.) — the point is seeing the raw
  mechanics.
- No persistence, no multi-turn conversation memory across CLI runs.
- No parallel *execution* of workers (sequential `for` loop calling
  workers one at a time) — could thread/async later, not needed to
  learn the pattern.
- No mocking of the real API for a "free demo run" — code is written
  and unit-tested now; a real run is deferred until the user adds API
  credits.
