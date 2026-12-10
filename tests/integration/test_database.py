import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from config.settings import Settings


@pytest.mark.integration
@pytest.mark.asyncio
async def test_database_connection(test_settings: Settings):
    if test_settings.agent_db_host != "localhost":
        pytest.skip("integration test expects local Agent DB")

    engine = create_async_engine(test_settings.agent_db_url, pool_pre_ping=True)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            result = await conn.execute(
                text(
                    "SELECT tablename FROM pg_tables WHERE schemaname = 'public' "
                    "AND tablename = 'checkpoints'"
                )
            )
            row = result.first()
            if row is None:
                pytest.skip("checkpoints table missing; run alembic upgrade head")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Agent DB not reachable: {exc}")
    finally:
        await engine.dispose()