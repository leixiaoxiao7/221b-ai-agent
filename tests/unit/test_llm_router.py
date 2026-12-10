import pytest

from services.llm.providers import LLMCompletionResult
from services.llm.router import LLMRouter, TaskComplexity


@pytest.mark.asyncio
async def test_router_selects_deepseek_by_default(mock_settings):
    router = LLMRouter(mock_settings)
    assert router.select_provider_name("chat", TaskComplexity.MODERATE) == "deepseek"


@pytest.mark.asyncio
async def test_router_complex_prefers_anthropic_when_key_set(mock_settings, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    mock_settings.anthropic_api_key = "test-anthropic"
    router = LLMRouter(mock_settings)
    assert router.select_provider_name("chat", TaskComplexity.COMPLEX) == "anthropic"


@pytest.mark.asyncio
async def test_call_with_fallback_uses_deepseek(mock_settings, monkeypatch):
    router = LLMRouter(mock_settings)

    async def fake_chat(self, messages, *, temperature=0.7, max_tokens=1024):
        return LLMCompletionResult(
            content="ok",
            model="deepseek-chat",
            provider="deepseek",
            total_tokens=3,
        )

    monkeypatch.setattr(
        "services.llm.providers.DeepSeekLLMProvider.chat_completion",
        fake_chat,
    )
    result = await router.call_with_fallback(
        [{"role": "user", "content": "hi"}],
        task_type="chat",
    )
    assert result.content == "ok"
    assert result.provider == "deepseek"


@pytest.mark.asyncio
async def test_call_with_fallback_tries_next_provider(mock_settings, monkeypatch):
    router = LLMRouter(mock_settings)

    async def fail_deepseek(self, messages, *, temperature=0.7, max_tokens=1024):
        raise RuntimeError("deepseek down")

    async def ok_anthropic(self, messages, *, temperature=0.7, max_tokens=1024):
        return LLMCompletionResult(
            content="fallback",
            model="claude",
            provider="anthropic",
        )

    mock_settings.anthropic_api_key = "k"
    monkeypatch.setattr(
        "services.llm.providers.DeepSeekLLMProvider.chat_completion",
        fail_deepseek,
    )
    monkeypatch.setattr(
        "services.llm.providers.AnthropicLLMProvider.chat_completion",
        ok_anthropic,
    )
    result = await router.call_with_fallback([{"role": "user", "content": "hi"}])
    assert result.content == "fallback"
    assert result.provider == "anthropic"