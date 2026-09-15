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
