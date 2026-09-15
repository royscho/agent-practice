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
