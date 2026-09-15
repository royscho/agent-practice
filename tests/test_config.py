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
