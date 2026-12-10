import pytest


@pytest.mark.integration
@pytest.mark.asyncio
async def test_redis_ping(integration_redis):
    assert await integration_redis.ping() is True

    await integration_redis.set("221b:test:key", "ok", ex=30)
    assert await integration_redis.get("221b:test:key") == "ok"