import pytest

from config.settings import Settings, validate_settings


def test_agent_db_urls():
    cfg = Settings(
        _env_file=None,
        agent_db_user="b221",
        agent_db_password="secret",
        agent_db_host="localhost",
        agent_db_port=5433,
        agent_db_name="221b_agent",
    )
    assert "postgresql+asyncpg://b221:secret@localhost:5433/221b_agent" == cfg.agent_db_url
    assert "postgresql+psycopg2://b221:secret@localhost:5433/221b_agent" == cfg.agent_db_url_sync


def test_redis_url_without_password():
    cfg = Settings(_env_file=None, redis_host="localhost", redis_port=6379, redis_db=0)
    assert cfg.redis_url == "redis://localhost:6379/0"


def test_redis_url_with_password():
    cfg = Settings(
        _env_file=None,
        redis_host="localhost",
        redis_port=6379,
        redis_db=0,
        redis_password="pw",
    )
    assert cfg.redis_url == "redis://:pw@localhost:6379/0"


def test_validate_settings_skips_openai_when_memory_disabled():
    cfg = Settings(
        _env_file=None,
        enable_memory=False,
        llm_provider="deepseek",
        deepseek_api_key="k",
        openai_api_key=None,
    )
    assert validate_settings(cfg=cfg) is True


def test_validate_settings_requires_openai_when_memory_enabled():
    cfg = Settings(
        _env_file=None,
        enable_memory=True,
        llm_provider="deepseek",
        deepseek_api_key="k",
        openai_api_key=None,
    )
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        validate_settings(cfg=cfg)


def test_mcp_gateway_defaults():
    cfg = Settings(_env_file=None)
    assert cfg.mcp_gateway_url == "http://localhost:8100"
    assert cfg.mcp_timeout == 30