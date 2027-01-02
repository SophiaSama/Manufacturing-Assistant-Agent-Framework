"""Resolve chat + embedding providers from the execution environment."""

from __future__ import annotations

import os
import threading
import weakref
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from enterprise_agent.tracing import traceable_if_enabled

_active_chat_models: weakref.WeakSet[BaseChatModel] = weakref.WeakSet()
_active_chat_models_lock = threading.Lock()


def register_chat_model(model: BaseChatModel) -> BaseChatModel:
    """Track instantiated chat models to facilitate session teardown."""
    try:
        with _active_chat_models_lock:
            _active_chat_models.add(model)
    except Exception:
        pass
    return model


def get_active_chat_models() -> list[BaseChatModel]:
    with _active_chat_models_lock:
        return list(_active_chat_models)


async def aclose_chat_model(model: BaseChatModel) -> None:
    """Safely close underlying async HTTP clients on a chat model."""
    import inspect

    try:
        candidates = []
        for attr in ("root_async_client", "_async_client", "async_client"):
            candidate = getattr(model, attr, None)
            if candidate is not None:
                candidates.append(candidate)

        for candidate in candidates:
            try:
                if hasattr(candidate, "close"):
                    res = candidate.close()
                    if inspect.isawaitable(res):
                        await res
                elif hasattr(candidate, "aclose"):
                    res = candidate.aclose()
                    if inspect.isawaitable(res):
                        await res
            except Exception:
                pass

            targets = [candidate]
            raw_client = getattr(candidate, "_client", None)
            if raw_client is not None and raw_client is not candidate:
                targets.append(raw_client)

            for target in targets:
                if hasattr(target, "_state"):
                    try:
                        from httpx._client import ClientState

                        target._state = ClientState.CLOSED
                    except Exception:
                        pass
                try:
                    setattr(target, "is_closed", True)
                except Exception:
                    pass
    except Exception:
        pass


async def aclose_active_chat_models() -> None:
    """Asynchronously close any active async clients across all registered models."""
    with _active_chat_models_lock:
        models = list(_active_chat_models)
        _active_chat_models.clear()

    for model in models:
        await aclose_chat_model(model)


def close_active_chat_models() -> None:
    """Synchronously close any active async clients across all registered models."""
    import asyncio
    import concurrent.futures

    with _active_chat_models_lock:
        models = list(_active_chat_models)
        _active_chat_models.clear()

    if not models:
        return

    async def _close_all_coro() -> None:
        for model in models:
            await aclose_chat_model(model)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is None:
        try:
            asyncio.run(_close_all_coro())
        except Exception:
            pass
    else:
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(asyncio.run, _close_all_coro())
                fut.result(timeout=5.0)
        except Exception:
            pass


@traceable_if_enabled(run_type="chain", name="providers.make_embeddings")
def make_embeddings(settings: Any) -> Embeddings:
    if getattr(settings, "provider", None) == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            model=settings.ollama_embedding_model,
            base_url=settings.ollama_base_url,
        )

    from enterprise_agent.providers.openrouter_embeddings import (
        BatchOpenRouterEmbeddings,
        OpenRouterEmbeddings,
    )

    if getattr(settings, "embedding_strategy", None) == "batch":
        return BatchOpenRouterEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            poll_interval=settings.embedding_poll_interval,
            max_wait=settings.embedding_max_wait,
        )

    # "sequential" — one synchronous request per text
    return OpenRouterEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )


@traceable_if_enabled(run_type="chain", name="providers.make_chat_model")
def make_chat_model(settings: Any, model_override: str | None = None) -> BaseChatModel:
    """Create a chat model, optionally overriding the model slug (for tier routing)."""
    raw_max_tokens = getattr(settings, "llm_max_tokens", None)
    if raw_max_tokens is None:
        raw_max_tokens = (os.getenv("LLM_MAX_TOKENS") or "2048").strip()
    max_tokens = int(raw_max_tokens)
    if max_tokens <= 0:
        raise ValueError(f"LLM_MAX_TOKENS must be a positive integer, got: {max_tokens}")

    if getattr(settings, "provider", None) == "ollama":
        from langchain_ollama import ChatOllama
        model = ChatOllama(
            model=model_override or settings.ollama_chat_model,
            base_url=settings.ollama_base_url,
            num_predict=max_tokens,
        )
        return register_chat_model(model)

    from langchain_openai import ChatOpenAI
    model = ChatOpenAI(
        model=model_override or settings.openrouter_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        # Cap output tokens to prevent OpenRouter 64k window credit reservations
        # on low-credit keys (configurable via LLM_MAX_TOKENS / Settings.llm_max_tokens).
        max_tokens=max_tokens,
        # Bound request time so a single stalled upstream call cannot freeze
        # the eval/agent loop (the OpenAI SDK default is 600s).
        timeout=60.0,
        max_retries=2,
    )
    return register_chat_model(model)

