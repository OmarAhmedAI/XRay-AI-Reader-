import logging
import os

log = logging.getLogger("xray_agent")


def get_llm(settings):
    """Return a chat model or None (the Explainer then uses its deterministic template)."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=settings.llm_model, temperature=0, max_tokens=700)
    except Exception as exc:  # noqa: BLE001
        log.warning("LLM unavailable (%s); using template explainer", type(exc).__name__)
        return None


def text_of(msg) -> str:
    c = msg.content
    return c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict))
