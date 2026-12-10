"""Route tasks to the configured LLM with optional fallback."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Optional

from config.settings import Settings
from services.llm.providers import (
    AnthropicLLMProvider,
    DeepSeekLLMProvider,
    LLMCompletionResult,
    LLMProvider,
)

logger = logging.getLogger(__name__)


class TaskComplexity(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    REALTIME = "realtime"


class LLMRouter:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._providers: dict[str, LLMProvider] = {}

    def _provider(self, name: str) -> LLMProvider:
        if name not in self._providers:
            if name == "deepseek":
                self._providers[name] = DeepSeekLLMProvider(self._settings)
            elif name == "anthropic":
                self._providers[name] = AnthropicLLMProvider(self._settings)
            else:
                raise ValueError(f"unknown provider: {name}")
        return self._providers[name]

    def select_provider_name(
        self,
        task_type: str,
        complexity: TaskComplexity = TaskComplexity.MODERATE,
    ) -> str:
        if not self._settings.llm_routing_enabled:
            return self._settings.llm_provider

        if task_type == "voice" or complexity == TaskComplexity.REALTIME:
            return "anthropic" if self._settings.anthropic_api_key else self._settings.llm_provider

        if self._settings.llm_provider == "deepseek":
            if complexity == TaskComplexity.COMPLEX and self._settings.anthropic_api_key:
                return "anthropic"
            return "deepseek"

        return self._settings.llm_provider

    def select_provider(
        self,
        task_type: str,
        complexity: TaskComplexity = TaskComplexity.MODERATE,
    ) -> LLMProvider:
        return self._provider(self.select_provider_name(task_type, complexity))

    def fallback_chain(
        self,
        task_type: str,
        complexity: TaskComplexity = TaskComplexity.MODERATE,
    ) -> list[str]:
        primary = self.select_provider_name(task_type, complexity)
        chain: list[str] = [primary]
        if primary != "deepseek" and self._settings.deepseek_api_key:
            chain.append("deepseek")
        if primary != "anthropic" and self._settings.anthropic_api_key:
            chain.append("anthropic")
        return chain

    async def call_with_fallback(
        self,
        messages: list[dict[str, str]],
        task_type: str = "chat",
        complexity: TaskComplexity = TaskComplexity.MODERATE,
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMCompletionResult:
        last_error: Optional[Exception] = None
        for name in self.fallback_chain(task_type, complexity):
            try:
                provider = self._provider(name)
                return await provider.chat_completion(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception as exc:  # noqa: BLE001 — fallback boundary
                last_error = exc
                logger.warning("LLM provider %s failed: %s", name, exc)
        raise RuntimeError("All LLM providers failed") from last_error