# Multi-Agent Research Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a small, framework-free multi-agent research assistant (orchestrator + worker agents) against the Anthropic Messages API, to learn agentic-loop mechanics directly.

**Architecture:** Orchestrator agent (Claude Sonnet 5) runs a manual `while` loop, dispatching a client-side `research` tool to worker agents (Claude Haiku 4.5, each making one call with the server-side `web_search` tool) and synthesizing their results into a final answer.

**Tech Stack:** Python 3.14, `anthropic` SDK (`pip install anthropic`), `pytest` for tests.

**Spec:** `docs/superpowers/specs/2026-09-15-multi-agent-research-assistant-design.md`

## Global Constraints

- No real API calls in tests — all `client.messages.create` calls are mocked. Tests must run with zero cost and no network.
- Model IDs: orchestrator `claude-sonnet-5`, worker `claude-haiku-4-5` (from spec).
- No agent framework (LangGraph/CrewAI/etc.) — hand-rolled loop only.
- Missing `ANTHROPIC_API_KEY` must fail with a clear message, not a traceback.

---

### Task 1: Project scaffolding + config

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `config.ORCHESTRATOR_MODEL: str`, `config.WORKER_MODEL: str`, `config.get_client() -> anthropic.Anthropic` (raises `RuntimeError` if `ANTHROPIC_API_KEY` is unset).

- [ ] **Step 1: Create `requirements.txt`**

```
anthropic>=1.0.0
pytest>=8.0.0
```

- [ ] **Step 2: Create `.gitignore`**

```
__pycache__/
*.pyc
.venv/
venv/
.env
```

- [ ] **Step 3: Write the failing test**

Create `tests/test_config.py`:

```python
import pytest
import anthropic
import config


def test_get_client_raises_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        config.get_client()


def test_get_client_returns_client_with_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")
    client = config.get_client()
    assert isinstance(client, anthropic.Anthropic)
```

- [ ] **Step 4: Run test to verify it fails**

Run: `pip install -r requirements.txt && pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'config'`

- [ ] **Step 5: Write minimal implementation**

Create `config.py`:

```python
import os

import anthropic

ORCHESTRATOR_MODEL = "claude-sonnet-5"
WORKER_MODEL = "claude-haiku-4-5"


def get_client() -> anthropic.Anthropic:
    """Build an Anthropic client, failing clearly if no API key is configured."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Get a key at "
            "console.anthropic.com and run: export ANTHROPIC_API_KEY=sk-..."
        )
    return anthropic.Anthropic()
```

- [ ] **Step 6: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS (2 tests)

- [ ] **Step 7: Commit**

```bash
git add requirements.txt .gitignore config.py tests/test_config.py
git commit -m "feat: add project scaffolding and API key config"
```

---

### Task 2: Worker agent

**Files:**
- Create: `worker.py`
- Test: `tests/test_worker.py`

**Interfaces:**
- Consumes: `config.WORKER_MODEL` (from Task 1)
- Produces: `worker.research(client, topic: str) -> str`

- [ ] **Step 1: Write the failing test**

Create `tests/test_worker.py`:

```python
from types import SimpleNamespace
from unittest.mock import Mock

import worker
import config


def test_research_returns_text_from_response():
    fake_response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Paris is the capital of France.")],
        stop_reason="end_turn",
    )
    client = Mock()
    client.messages.create.return_value = fake_response

    result = worker.research(client, "capital of France")

    assert result == "Paris is the capital of France."


def test_research_calls_correct_model_and_tool():
    fake_response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="summary")],
        stop_reason="end_turn",
    )
    client = Mock()
    client.messages.create.return_value = fake_response

    worker.research(client, "some topic")

    _, kwargs = client.messages.create.call_args
    assert kwargs["model"] == config.WORKER_MODEL
    assert kwargs["tools"] == [{"type": "web_search_20260209", "name": "web_search"}]
    assert "some topic" in kwargs["messages"][0]["content"]


def test_research_joins_multiple_text_blocks():
    fake_response = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="Part one. "),
            SimpleNamespace(type="server_tool_use", name="web_search"),
            SimpleNamespace(type="text", text="Part two."),
        ],
        stop_reason="end_turn",
    )
    client = Mock()
    client.messages.create.return_value = fake_response

    result = worker.research(client, "topic")

    assert result == "Part one. Part two."
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_worker.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'worker'`

- [ ] **Step 3: Write minimal implementation**

Create `worker.py`:

```python
import config

WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search"}


def research(client, topic: str) -> str:
    """Research a single sub-topic with a worker agent and return a summary."""
    response = client.messages.create(
        model=config.WORKER_MODEL,
        max_tokens=1024,
        tools=[WEB_SEARCH_TOOL],
        messages=[{
            "role": "user",
            "content": f"Research this topic and give a concise summary: {topic}",
        }],
    )
    text_blocks = [block.text for block in response.content if block.type == "text"]
    return "".join(text_blocks)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_worker.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add worker.py tests/test_worker.py
git commit -m "feat: add worker agent with web search"
```

---

### Task 3: Orchestrator agent loop

**Files:**
- Create: `orchestrator.py`
- Test: `tests/test_orchestrator.py`

**Interfaces:**
- Consumes: `config.ORCHESTRATOR_MODEL` (Task 1), `worker.research(client, topic: str) -> str` (Task 2)
- Produces: `orchestrator.run(client, question: str) -> str`

- [ ] **Step 1: Write the failing test**

Create `tests/test_orchestrator.py`:

```python
from types import SimpleNamespace
from unittest.mock import Mock

import orchestrator


def test_run_dispatches_research_tool_and_returns_final_answer(monkeypatch):
    tool_use_response = SimpleNamespace(
        content=[SimpleNamespace(
            type="tool_use", id="tool_1", name="research", input={"topic": "topic A"},
        )],
        stop_reason="tool_use",
    )
    final_response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Final answer.")],
        stop_reason="end_turn",
    )
    client = Mock()
    client.messages.create.side_effect = [tool_use_response, final_response]

    monkeypatch.setattr(
        orchestrator.worker, "research", lambda client, topic: f"summary of {topic}"
    )

    result = orchestrator.run(client, "What is X?")

    assert result == "Final answer."
    assert client.messages.create.call_count == 2


def test_run_sends_correct_tool_result_shape(monkeypatch):
    tool_use_response = SimpleNamespace(
        content=[SimpleNamespace(
            type="tool_use", id="tool_1", name="research", input={"topic": "topic A"},
        )],
        stop_reason="tool_use",
    )
    final_response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Final answer.")],
        stop_reason="end_turn",
    )
    client = Mock()
    client.messages.create.side_effect = [tool_use_response, final_response]

    monkeypatch.setattr(
        orchestrator.worker, "research", lambda client, topic: f"summary of {topic}"
    )

    orchestrator.run(client, "What is X?")

    second_call_kwargs = client.messages.create.call_args_list[1].kwargs
    last_message = second_call_kwargs["messages"][-1]
    assert last_message == {
        "role": "user",
        "content": [{
            "type": "tool_result",
            "tool_use_id": "tool_1",
            "content": "summary of topic A",
        }],
    }


def test_run_handles_multiple_parallel_research_calls(monkeypatch):
    tool_use_response = SimpleNamespace(
        content=[
            SimpleNamespace(type="tool_use", id="tool_1", name="research", input={"topic": "A"}),
            SimpleNamespace(type="tool_use", id="tool_2", name="research", input={"topic": "B"}),
        ],
        stop_reason="tool_use",
    )
    final_response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Combined answer.")],
        stop_reason="end_turn",
    )
    client = Mock()
    client.messages.create.side_effect = [tool_use_response, final_response]

    monkeypatch.setattr(
        orchestrator.worker, "research", lambda client, topic: f"summary of {topic}"
    )

    result = orchestrator.run(client, "What is X and Y?")

    assert result == "Combined answer."
    second_call_kwargs = client.messages.create.call_args_list[1].kwargs
    tool_results = second_call_kwargs["messages"][-1]["content"]
    assert len(tool_results) == 2
    assert tool_results[0]["tool_use_id"] == "tool_1"
    assert tool_results[1]["tool_use_id"] == "tool_2"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_orchestrator.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'orchestrator'`

- [ ] **Step 3: Write minimal implementation**

Create `orchestrator.py`:

```python
import config
import worker

RESEARCH_TOOL = {
    "name": "research",
    "description": "Research a single sub-topic and return a summary of findings.",
    "input_schema": {
        "type": "object",
        "properties": {"topic": {"type": "string"}},
        "required": ["topic"],
        "additionalProperties": False,
    },
}

SYSTEM_PROMPT = (
    "You are a research orchestrator. Break the user's question into "
    "sub-topics, call the research tool once per sub-topic (you may call "
    "it multiple times in one turn), then synthesize the results into a "
    "single clear answer."
)


def run(client, question: str) -> str:
    """Run the orchestrator agentic loop until Claude returns a final answer."""
    messages = [{"role": "user", "content": question}]

    while True:
        response = client.messages.create(
            model=config.ORCHESTRATOR_MODEL,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=[RESEARCH_TOOL],
            messages=messages,
        )

        if response.stop_reason != "tool_use":
            return next(
                block.text for block in response.content if block.type == "text"
            )

        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            summary = worker.research(client, block.input["topic"])
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": summary,
            })

        messages.append({"role": "user", "content": tool_results})
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_orchestrator.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add orchestrator.py tests/test_orchestrator.py
git commit -m "feat: add orchestrator agentic loop"
```

---

### Task 4: CLI entrypoint

**Files:**
- Create: `main.py`
- Create: `README.md`
- Test: `tests/test_main.py`

**Interfaces:**
- Consumes: `config.get_client()` (Task 1), `orchestrator.run(client, question)` (Task 3)
- Produces: `main.main() -> None` (CLI entrypoint, also runnable as `python main.py`)

- [ ] **Step 1: Write the failing test**

Create `tests/test_main.py`:

```python
import pytest

import main


def test_main_prints_error_and_exits_on_missing_api_key(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["main.py", "What is the capital of France?"])
    monkeypatch.setattr(
        "config.get_client",
        lambda: (_ for _ in ()).throw(RuntimeError("ANTHROPIC_API_KEY is not set.")),
    )

    with pytest.raises(SystemExit) as exc_info:
        main.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "ANTHROPIC_API_KEY is not set." in captured.out


def test_main_prints_orchestrator_result(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["main.py", "What is the capital of France?"])
    monkeypatch.setattr("config.get_client", lambda: object())
    monkeypatch.setattr("orchestrator.run", lambda client, question: "Paris.")

    main.main()

    captured = capsys.readouterr()
    assert "Paris." in captured.out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_main.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'main'`

- [ ] **Step 3: Write minimal implementation**

Create `main.py`:

```python
import sys

import config
import orchestrator


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else input("Question: ")

    try:
        client = config.get_client()
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)

    try:
        answer = orchestrator.run(client, question)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(answer)


if __name__ == "__main__":
    main()
```

Create `README.md`:

```markdown
# Multi-Agent Research Assistant

Practice project: an orchestrator agent decomposes a question into
sub-topics and dispatches worker agents (with web search) to research
each one, then synthesizes a final answer. No agent framework — the
orchestration loop is hand-written against the Anthropic Messages API.

## Setup

    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=sk-...   # console.anthropic.com

## Run

    python main.py "What caused the fall of the Roman Empire?"

## Test (no API calls, no cost)

    pytest -v
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_main.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Run the full test suite**

Run: `pytest -v`
Expected: PASS (all 10 tests across the 4 test files), zero network calls.

- [ ] **Step 6: Commit**

```bash
git add main.py README.md tests/test_main.py
git commit -m "feat: add CLI entrypoint and README"
```
