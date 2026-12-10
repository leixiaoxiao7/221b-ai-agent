"""Application settings loaded from environment variables."""

from functools import lru_cache
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- M0: app ---
    backend_url: str = "http://localhost:8000"
    log_level: str = "INFO"

    # --- M0: LLM ---
    llm_provider: Literal["deepseek", "anthropic"] = "deepseek"
    anthropic_api_key: Optional[str] = None
    anthropic_model: str = "claude-3-5-haiku-20241022"
    deepseek_api_key: Optional[str] = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    llm_routing_enabled: bool = True

    # --- M0: voice / speech providers ---
    provider_mode: Literal["mock", "real"] = "mock"
    asr_provider: Literal["azure", "whisper", "mock"] = "azure"
    tts_provider: Literal["azure", "elevenlabs", "mock"] = "azure"
    azure_speech_key: Optional[str] = None
    azure_speech_region: str = "eastasia"
    azure_speech_endpoint: Optional[str] = None
    tts_voice_yue: str = "zh-HK-HiuMaanNeural"
    tts_voice_en: str = "en-HK-YanNeural"
    tts_voice_zh: str = "zh-CN-XiaoxiaoNeural"

    # --- M1: application ---
    app_name: str = "221b-ai-agent"
    app_version: str = "1.0.0"
    debug: bool = False
    environment: Literal["dev", "staging", "prod", "test"] = "dev"
    host: str = "0.0.0.0"
    port: int = 7000
    workers: int = 4

    # --- M1: Agent PostgreSQL (port 5433) ---
    agent_db_host: str = "localhost"
    agent_db_port: int = 5433
    agent_db_name: str = "221b_agent"
    agent_db_user: str = "b221"
    agent_db_password: str = "dev-password-change-me"
    agent_db_pool_size: int = 10
    agent_db_max_overflow: int = 20

    # --- M1: Redis ---
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None
    redis_max_connections: int = 50

    # --- M1: MCP gateway ---
    mcp_gateway_url: str = "http://localhost:8100"
    mcp_timeout: int = 30
    mcp_max_retries: int = 3
    mcp_delegation_token_secret: str = "change-me-in-production-use-32-chars"

    # --- M1: Anthropic (extended) ---
    anthropic_model_fast: str = "claude-3-5-haiku-20241022"
    anthropic_model_main: str = "claude-3-5-sonnet-20241022"
    anthropic_model_deep: str = "claude-opus-4-20250514"
    anthropic_max_tokens: int = 4096
    anthropic_temperature: float = 0.7

    # --- M1: embeddings (M7) ---
    openai_api_key: Optional[str] = None
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # --- M1: voice feature flags (later milestones) ---
    enable_voice: bool = False
    whisper_model: Literal["tiny", "base", "small", "medium", "large"] = "base"
    whisper_device: Literal["cpu", "cuda"] = "cpu"
    elevenlabs_api_key: Optional[str] = None
    elevenlabs_model: str = "eleven_multilingual_v2"
    voice_sample_rate: int = 16000
    voice_max_record_seconds: int = 30
    voice_asr_timeout: float = 10.0
    voice_tts_sentence_timeout: float = 8.0
    voice_tool_timeout: float = 5.0
    voice_enable_filler: bool = True
    voice_enable_barge_in_vad: bool = False
    voice_session_resume_s: int = 600
    voice_jwt_secret: str = "dev"

    # --- M1: feature flags ---
    # Memory embeddings land in M7; keep off until OPENAI_API_KEY is set.
    enable_memory: bool = False
    enable_caching: bool = True
    enable_chatbot: bool = False
    enable_metrics: bool = True

    # --- M1: cache TTLs (seconds) ---
    cache_ttl_mcp_case_brief: int = 1800
    cache_ttl_mcp_expand_neighborhood: int = 3600
    cache_ttl_mcp_trace_funds: int = 1800
    cache_ttl_mcp_radix_search: int = 86400
    cache_ttl_llm_preprocess: int = 7200

    # --- M1: memory ---
    memory_importance_threshold: float = 0.1
    memory_decay_rate: float = 0.95
    memory_prune_interval_days: int = 90

    # --- M1: logging / metrics ---
    log_format: Literal["json", "text"] = "json"
    enable_prometheus: bool = True
    prometheus_port: int = 9090

    @property
    def agent_db_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.agent_db_user}:{self.agent_db_password}"
            f"@{self.agent_db_host}:{self.agent_db_port}/{self.agent_db_name}"
        )

    @property
    def agent_db_url_sync(self) -> str:
        return (
            f"postgresql+psycopg2://{self.agent_db_user}:{self.agent_db_password}"
            f"@{self.agent_db_host}:{self.agent_db_port}/{self.agent_db_name}"
        )

    @property
    def redis_url(self) -> str:
        if self.redis_password:
            return (
                f"redis://:{self.redis_password}@{self.redis_host}:"
                f"{self.redis_port}/{self.redis_db}"
            )
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    def tts_voice_for_lang(self, lang: str) -> str:
        if lang in ("yue", "zh-HK", "hk"):
            return self.tts_voice_yue
        if lang in ("en", "en-US", "en-HK"):
            return self.tts_voice_en
        return self.tts_voice_zh


@lru_cache
def get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()


def validate_settings(*, cfg: Optional[Settings] = None) -> bool:
    """Validate required configuration at startup."""
    s = cfg or get_settings()
    errors: list[str] = []

    if s.llm_provider == "anthropic" and not s.anthropic_api_key:
        errors.append("LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY")
    if s.llm_provider == "deepseek" and not s.deepseek_api_key:
        errors.append("LLM_PROVIDER=deepseek requires DEEPSEEK_API_KEY")

    if s.enable_memory and not s.openai_api_key:
        errors.append("ENABLE_MEMORY=true requires OPENAI_API_KEY (embeddings)")

    if s.enable_voice and s.provider_mode == "real" and not s.elevenlabs_api_key:
        errors.append("ENABLE_VOICE with real providers requires ELEVENLABS_API_KEY")

    if errors:
        raise ValueError("Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors))
    return True