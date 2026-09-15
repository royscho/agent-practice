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

MAX_TURNS = 10


def run(client, question: str, max_turns: int = MAX_TURNS) -> str:
    """Run the orchestrator agentic loop until Claude returns a final answer."""
    messages = [{"role": "user", "content": question}]

    for _ in range(max_turns):
        response = client.messages.create(
            model=config.ORCHESTRATOR_MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=[RESEARCH_TOOL],
            messages=messages,
        )

        if response.stop_reason != "tool_use":
            return next(
                (b.text for b in response.content if b.type == "text"),
                f"(no text in final response; stop_reason={response.stop_reason})",
            )

        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            summary = worker.research(client, block.input["topic"]) or "(no results returned)"
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": summary,
            })

        messages.append({"role": "user", "content": tool_results})

    raise RuntimeError(f"Orchestrator did not finish within {max_turns} turns")
