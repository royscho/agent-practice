import config

WEB_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search"}


def research(client, topic: str) -> str:
    """Research a single sub-topic with a worker agent and return a summary."""
    messages = [{
        "role": "user",
        "content": f"Research this topic and give a concise summary: {topic}",
    }]

    for _ in range(3):
        response = client.messages.create(
            model=config.WORKER_MODEL,
            max_tokens=4096,
            tools=[WEB_SEARCH_TOOL],
            messages=messages,
        )
        if response.stop_reason != "pause_turn":
            break
        messages.append({"role": "assistant", "content": response.content})

    text_blocks = [block.text for block in response.content if block.type == "text"]
    return "".join(text_blocks)
