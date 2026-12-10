"""Single place that builds the chat model, so model name, timeouts and
retries are configured once (see config.py)."""
from langchain_google_genai import ChatGoogleGenerativeAI

import config


def get_llm(temperature: float = 0) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        temperature=temperature,
        timeout=config.LLM_TIMEOUT_SECONDS,
        max_retries=config.LLM_MAX_RETRIES,
    )


def content_to_text(content) -> str:
    """Normalize a LangChain message's .content (str or list-of-blocks) to plain text."""
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)
