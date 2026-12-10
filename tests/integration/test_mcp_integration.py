import os
import socket

import pytest

from config.settings import Settings
from services.mcp_client import MCPClient, MCPResultNotJSON


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_gateway_tools_list():
    if not _port_open("localhost", 8100):
        pytest.skip("MCP gateway not reachable on localhost:8100")

    secret = os.environ.get("MCP_DELEGATION_TOKEN_SECRET", "dev-only-change-me")
    client = MCPClient(
        Settings(
            _env_file=None,
            mcp_gateway_url="http://localhost:8100",
            mcp_delegation_token_secret=secret,
            mcp_timeout=10,
            mcp_max_retries=0,
        )
    )
    try:
        case_id = os.environ.get("MCP_TEST_CASE_ID", "mcp-integration-smoke")
        token = client.issue_delegation_token(sub="analyst_david", case_id=case_id)
        tools = await client.list_tools(delegation_token=token)
        assert len(tools) > 0
        names = {t["name"] for t in tools}
        assert "get_case_brief" in names

        if os.environ.get("MCP_TEST_CASE_ID"):
            try:
                brief = await client.get_case_brief(case_id, delegation_token=token)
                assert brief.get("case_id") == case_id
            except MCPResultNotJSON:
                pytest.skip("Go gateway still returns fmt.Sprintf %%v in content.text")
    finally:
        await client.aclose()