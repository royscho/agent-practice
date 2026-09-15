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
