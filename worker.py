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
