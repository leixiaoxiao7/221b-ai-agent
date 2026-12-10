import os
import socket
from typing import AsyncGenerator

import pytest

from config.settings import Settings, clear_settings_cache


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "asyncio: async test")
    config.addinivalue_line("markers", "integration: needs Postgres/Redis or MCP :8100")
    config.addinivalue_line("markers", "e2e: full stack")
    config.addinivalue_line("markers", "slow: slow test")


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def agent_db_available() -> bool:
    """Agent PostgreSQL only. M3 checkpointer/session tests do not use Redis."""
    return _port_open("localhost", 5433)


@pytest.fixture(scope="session")
def integration_services_available() -> bool:
    pg = _port_open("localhost", 5433)
    redis = _port_open("localhost", 6379)
    return pg and redis


@pytest.fixture
def mock_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings without reading the developer .env file (M0 contract)."""
    monkeypatch.chdir(os.path.dirname(os.path.dirname(__file__)))
    monkeypatch.setenv("PROVIDER_MODE", "mock")
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    monkeypatch.setenv("ENABLE_MEMORY", "false")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    clear_settings_cache()
    return Settings(_env_file=None)


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        debug=True,
        agent_db_host="localhost",
        agent_db_port=5433,
        agent_db_name="221b_agent",
        agent_db_user="b221",
        agent_db_password="dev-password-change-me",
        redis_host="localhost",
        redis_port=6379,
        redis_db=15,
        enable_memory=False,
        enable_voice=False,
        provider_mode="mock",
        llm_provider="deepseek",
        deepseek_api_key="test-key",
        log_level="DEBUG",
    )


@pytest.fixture
def test_app():
    from agent import app

    return app


@pytest.fixture
def client(test_app):
    from fastapi.testclient import TestClient

    return TestClient(test_app)


@pytest.fixture
async def async_client(test_app):
    from httpx import ASGITransport, AsyncClient

    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
async def integration_redis(test_settings: Settings) -> AsyncGenerator:
    import redis.asyncio as redis

    if not _port_open(test_settings.redis_host, test_settings.redis_port):
        pytest.skip("Redis not reachable on localhost:6379")

    client = redis.from_url(
        test_settings.redis_url,
        encoding="utf-8",
        decode_responses=True,
    )
    try:
        await client.ping()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Redis ping failed: {exc}")
    yield client
    await client.flushdb()
    await client.aclose()