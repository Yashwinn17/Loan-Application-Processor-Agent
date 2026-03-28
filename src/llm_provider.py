"""LLM Provider Factory — Day 1 pattern, consistent across all 84 days.

Primary: Ollama (llama3.1:8b) — free, local, 12GB VRAM
Fallback: Google Gemini free tier
"""

from __future__ import annotations
import os
import logging
from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv()
logger = logging.getLogger(__name__)


def _try_ollama() -> BaseChatModel | None:
    """Attempt to connect to local Ollama instance."""
    try:
        from langchain_ollama import ChatOllama
        import httpx

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

        resp = httpx.get(f"{base_url}/api/tags", timeout=3.0)
        resp.raise_for_status()

        available = [m["name"] for m in resp.json().get("models", [])]
        matched = any(model in m or m.startswith(model.split(":")[0]) for m in available)

        if not matched:
            logger.warning(f"Ollama running but '{model}' not found. Available: {available}")
            if available:
                model = available[0]
                logger.info(f"Using available Ollama model: {model}")
            else:
                return None

        llm = ChatOllama(model=model, base_url=base_url, temperature=0.2, num_ctx=4096)
        logger.info(f"Ollama provider ready: {model}")
        return llm
    except Exception as e:
        logger.warning(f"Ollama unavailable: {e}")
        return None


def _try_gemini() -> BaseChatModel | None:
    """Attempt to use Google Gemini free tier."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY", "")
        if not api_key or api_key == "your_gemini_api_key_here":
            return None

        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0.2,
            convert_system_message_to_human=True,
        )
        logger.info(f"Gemini provider ready: {model}")
        return llm
    except Exception as e:
        logger.warning(f"Gemini unavailable: {e}")
        return None


def get_llm(preferred_provider: str | None = None, allow_fallback: bool = True) -> BaseChatModel:
    """Get the configured LLM provider.

    If a provider is explicitly requested and fallback is disabled, only that
    provider will be attempted.
    """
    preferred = (preferred_provider or os.getenv("LLM_PROVIDER", "ollama")).lower()
    providers = {"ollama": _try_ollama, "gemini": _try_gemini}

    if preferred in providers:
        llm = providers[preferred]()
        if llm:
            return llm
        if not allow_fallback:
            raise RuntimeError(f"Selected LLM provider '{preferred}' is not available.")

    for name, factory in providers.items():
        if name != preferred:
            llm = factory()
            if llm:
                return llm

    raise RuntimeError(
        "No LLM provider available.\n"
        "Start Ollama: `ollama serve` then `ollama pull llama3.1:8b`\n"
        "Or set GOOGLE_API_KEY in .env for Gemini fallback"
    )
