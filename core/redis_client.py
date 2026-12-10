"""Redis async client factory."""

from typing import Optional

import redis.asyncio as redis
from redis.asyncio import Redis

from config.settings import get_settings

_client: Optional[Redis] = None


def get_redis_client() -> Redis:
    global _client
    if _client is None:
        settings = get_settings()
        _client = redis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            max_connections=settings.redis_max_connections,
        )
    return _client


async def check_redis_connection() -> bool:
    client = get_redis_client()
    return bool(await client.ping())


async def close_redis_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None