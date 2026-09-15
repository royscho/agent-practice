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


def test_run_raises_after_max_turns_when_always_tool_use(monkeypatch):
    tool_use_response = SimpleNamespace(
        content=[SimpleNamespace(
            type="tool_use", id="tool_1", name="research", input={"topic": "topic A"},
        )],
        stop_reason="tool_use",
    )
    client = Mock()
    client.messages.create.return_value = tool_use_response

    monkeypatch.setattr(
        orchestrator.worker, "research", lambda client, topic: f"summary of {topic}"
    )

    try:
        orchestrator.run(client, "What is X?", max_turns=2)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass

    assert client.messages.create.call_count == 2


def test_run_uses_fallback_summary_for_empty_worker_result(monkeypatch):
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

    monkeypatch.setattr(orchestrator.worker, "research", lambda client, topic: "")

    orchestrator.run(client, "What is X?")

    second_call_kwargs = client.messages.create.call_args_list[1].kwargs
    tool_results = second_call_kwargs["messages"][-1]["content"]
    assert tool_results[0]["content"] == "(no results returned)"


def test_run_returns_fallback_text_when_no_text_block():
    final_response = SimpleNamespace(
        content=[SimpleNamespace(type="thinking", text=None)],
        stop_reason="max_tokens",
    )
    client = Mock()
    client.messages.create.return_value = final_response

    result = orchestrator.run(client, "What is X?")

    assert result == "(no text in final response; stop_reason=max_tokens)"
