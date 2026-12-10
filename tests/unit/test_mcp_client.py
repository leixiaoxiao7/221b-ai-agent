import json

import jwt
import pytest

from services.mcp_client import (
    AGENT_AUDIENCE,
    DEFAULT_ACT,
    MCPClient,
    MCPError,
    MCPResultNotJSON,
    MCPToolError,
    MCPToolNotFound,
)


@pytest.fixture
def mcp_settings(mock_settings):
    mock_settings.mcp_gateway_url = "http://localhost:8100"
    mock_settings.mcp_timeout = 5
    mock_settings.mcp_max_retries = 2
    mock_settings.mcp_delegation_token_secret = "test-secret"
    return mock_settings


def _rpc_ok_result(text: str) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": text}]},
    }


@pytest.mark.asyncio
async def test_call_tool_request_jsonrpc_and_auth(httpx_mock, mcp_settings):
    payload = {
        "case_id": "case-1",
        "state": "OPEN",
        "evidence": [],
        "members": [],
    }
    httpx_mock.add_response(json=_rpc_ok_result(json.dumps(payload)))

    client = MCPClient(mcp_settings)
    result = await client.get_case_brief("case-1", sub="analyst_david", tenant="bank-hk-01")

    assert result["case_id"] == "case-1"
    request = httpx_mock.get_request()
    assert request.url.path == "/mcp"
    assert request.headers["Authorization"].startswith("Bearer ")
    body = json.loads(request.content)
    assert body["jsonrpc"] == "2.0"
    assert body["method"] == "tools/call"
    assert body["params"]["name"] == "get_case_brief"
    assert body["params"]["arguments"] == {"case_id": "case-1"}


def test_issue_delegation_token_claims(mcp_settings):
    client = MCPClient(mcp_settings)
    token = client.issue_delegation_token(
        sub="analyst_david",
        case_id="case-1",
        tenant="bank-hk-01",
        run_id="run-fixed",
    )
    claims = jwt.decode(
        token,
        mcp_settings.mcp_delegation_token_secret,
        algorithms=["HS256"],
        audience=AGENT_AUDIENCE,
    )
    assert claims["aud"] == AGENT_AUDIENCE
    assert claims["act"] == DEFAULT_ACT
    assert claims["case_id"] == "case-1"
    assert claims["tenant"] == "bank-hk-01"
    assert claims["run_id"] == "run-fixed"
    assert claims["exp"] - claims["iat"] == 600


@pytest.mark.asyncio
async def test_json_rpc_error_raises_mcp_error(httpx_mock, mcp_settings):
    httpx_mock.add_response(
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "error": {"code": -32601, "message": "Tool not found"},
        }
    )
    client = MCPClient(mcp_settings)
    with pytest.raises(MCPToolNotFound) as exc_info:
        await client.call_tool("nope", {"case_id": "c1"})
    assert exc_info.value.rpc_error
    assert exc_info.value.code == -32601
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.asyncio
async def test_tool_error_no_retry(httpx_mock, mcp_settings):
    httpx_mock.add_response(
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "error": {"code": -32603, "message": "case missing"},
        }
    )
    client = MCPClient(mcp_settings)
    with pytest.raises(MCPToolError):
        await client.call_tool("get_case_brief", {"case_id": "c1"})
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.asyncio
async def test_retries_on_503_then_succeeds(httpx_mock, mcp_settings):
    mcp_settings.mcp_max_retries = 1
    brief = {"case_id": "c1", "state": "OPEN", "evidence": [], "members": []}
    httpx_mock.add_response(status_code=503)
    httpx_mock.add_response(json=_rpc_ok_result(json.dumps(brief)))

    client = MCPClient(mcp_settings)
    result = await client.get_case_brief("c1")
    assert result["state"] == "OPEN"
    assert len(httpx_mock.get_requests()) == 2


@pytest.mark.asyncio
async def test_go_percent_v_raises_result_not_json(httpx_mock, mcp_settings):
    httpx_mock.add_response(
        json=_rpc_ok_result("&{case-1 OPEN [] []}"),
    )
    client = MCPClient(mcp_settings)
    with pytest.raises(MCPResultNotJSON):
        await client.get_case_brief("case-1")


@pytest.mark.asyncio
async def test_trace_funds_arguments_match_go_demo(httpx_mock, mcp_settings):
    httpx_mock.add_response(
        json=_rpc_ok_result(json.dumps({"paths": [], "truncated": False})),
    )
    client = MCPClient(mcp_settings)
    await client.trace_funds(
        "case-x",
        "HK001",
        "2026-03-15T00:00:00+08:00",
        "2026-03-15T23:59:59+08:00",
        to_account="TH004",
    )
    body = json.loads(httpx_mock.get_request().content)
    assert body["params"]["arguments"] == {
        "case_id": "case-x",
        "from_account": "HK001",
        "to_account": "TH004",
        "since": "2026-03-15T00:00:00+08:00",
        "until": "2026-03-15T23:59:59+08:00",
    }


@pytest.mark.asyncio
async def test_list_tools(httpx_mock, mcp_settings):
    httpx_mock.add_response(
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"tools": [{"name": "get_case_brief"}]},
        }
    )
    client = MCPClient(mcp_settings)
    token = client.issue_delegation_token(sub="u", case_id="c")
    tools = await client.list_tools(delegation_token=token)
    assert tools[0]["name"] == "get_case_brief"
    body = json.loads(httpx_mock.get_request().content)
    assert body["method"] == "tools/list"


@pytest.mark.asyncio
async def test_auth_401_is_mcp_auth_error(httpx_mock, mcp_settings):
    httpx_mock.add_response(status_code=401, json={"error": "unauthenticated"})
    client = MCPClient(mcp_settings)
    with pytest.raises(MCPError) as exc_info:
        await client.list_tools(delegation_token="bad")
    assert exc_info.value.auth_error