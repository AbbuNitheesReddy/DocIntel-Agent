import logging
from functools import lru_cache

from langchain_openai import ChatOpenAI

from src.config.settings import get_settings
from src.core.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


@lru_cache
def load_llm() -> ChatOpenAI:
    """Primary LLM for synthesis. Works with Ollama, vLLM, llama.cpp, or OpenAI."""
    settings = get_settings()
    logger.info(
        "Loading LLM: model=%s base_url=%s",
        settings.llm_model,
        settings.llm_base_url,
    )
    return ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_request_timeout,
    )


@lru_cache
def load_planner_llm() -> ChatOpenAI:
    """Smaller LLM for the planning/routing step. Falls back to primary if not configured."""
    settings = get_settings()
    model = settings.planner_model or settings.llm_model
    logger.info("Loading planner LLM: model=%s", model)
    return ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=model,
        temperature=0.0,
        max_tokens=512,
        timeout=settings.llm_request_timeout,
    )
