"""LLM provider adapters (DeepSeek, Anthropic)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

from config.settings import Settings


@dataclass
class LLMCompletionResult:
    content: str
    model: str
    provider: str
    total_tokens: Optional[int] = None


class LLMProvider(ABC):
    name: str

    @abstractmethod
    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMCompletionResult:
        pass


class DeepSeekLLMProvider(LLMProvider):
    name = "deepseek"

    def __init__(self, settings: Settings):
        self._settings = settings
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            if not self._settings.deepseek_api_key:
                raise RuntimeError("DEEPSEEK_API_KEY is not set")
            self._client = AsyncOpenAI(
                api_key=self._settings.deepseek_api_key,
                base_url=self._settings.deepseek_base_url,
            )
        return self._client

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMCompletionResult:
        client = self._get_client()
        response = await client.chat.completions.create(
            model=self._settings.deepseek_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        total = usage.total_tokens if usage else None
        return LLMCompletionResult(
            content=choice.message.content or "",
            model=self._settings.deepseek_model,
            provider=self.name,
            total_tokens=total,
        )


class AnthropicLLMProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, settings: Settings):
        self._settings = settings
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            import anthropic

            if not self._settings.anthropic_api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            self._client = anthropic.AsyncAnthropic(api_key=self._settings.anthropic_api_key)
        return self._client

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMCompletionResult:
        client = self._get_client()
        system_parts: list[str] = []
        chat_messages: list[dict[str, str]] = []
        for msg in messages:
            if msg.get("role") == "system":
                system_parts.append(msg.get("content", ""))
            else:
                chat_messages.append(
                    {"role": msg["role"], "content": msg.get("content", "")}
                )
        kwargs: dict[str, Any] = {
            "model": self._settings.anthropic_model,
            "messages": chat_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system_parts:
            kwargs["system"] = "\n".join(system_parts)
        response = await client.messages.create(**kwargs)
        text = ""
        for block in response.content:
            if getattr(block, "type", None) == "text":
                text += block.text
        usage = getattr(response, "usage", None)
        total = usage.input_tokens + usage.output_tokens if usage else None
        return LLMCompletionResult(
            content=text,
            model=self._settings.anthropic_model,
            provider=self.name,
            total_tokens=total,
        )