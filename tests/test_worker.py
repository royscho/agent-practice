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
