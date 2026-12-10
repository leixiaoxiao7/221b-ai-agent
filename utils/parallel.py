"""Parallel async helpers."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


async def parallel_mcp_calls(
    calls: list[tuple[Callable[..., Any], dict[str, Any]]],
    *,
    return_exceptions: bool = True,
) -> list[Any]:
    """Run multiple MCP coroutine calls concurrently."""

    if not calls:
        return []

    tasks = [func(**kwargs) for func, kwargs in calls]
    results = await asyncio.gather(*tasks, return_exceptions=return_exceptions)

    for idx, item in enumerate(results):
        if isinstance(item, BaseException):
            logger.warning("parallel_mcp_calls task %s failed: %s", idx, item)

    return list(results)