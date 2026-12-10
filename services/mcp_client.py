"""HTTP JSON-RPC client for the Go MCP gateway (agent door :8100)."""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Optional

import httpx
import jwt
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)

AGENT_AUDIENCE = "b221-agent"
DEFAULT_ACT = "agent-sim"
DEFAULT_TENANT = "bank-hk-01"
DEFAULT_ROLES = ["analyst"]
DEFAULT_DELEGATION_TTL_S = 600

_RETRYABLE_STATUS = {500, 502, 503, 504}


class MCPError(Exception):
    """Base MCP client error."""

    rpc_error: bool = False
    http_error: bool = False
    auth_error: bool = False
    transport_error: bool = False

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class MCPAuthError(MCPError):
    auth_error = True


class MCPHTTPError(MCPError):
    http_error = True

    def __init__(self, message: str, *, status_code: int, code: int | None = None) -> None:
        super().__init__(message, code=code)
        self.status_code = status_code


class MCPTransportError(MCPError):
    transport_error = True


class MCPRPCError(MCPError):
    rpc_error = True


class MCPToolNotFound(MCPRPCError):
    pass


class MCPToolError(MCPRPCError):
    pass


class MCPProtocolError(MCPError):
    pass


class MCPResultNotJSON(MCPError):
    pass


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, MCPTransportError):
        return True
    if isinstance(exc, MCPHTTPError):
        return exc.status_code in _RETRYABLE_STATUS
    return False


class MCPClient:
    """Call Go MCP tools via POST /mcp JSON-RPC 2.0."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._owns_client = client is None
        base = self._settings.mcp_gateway_url.rstrip("/")
        self._client = client or httpx.AsyncClient(
            base_url=base,
            timeout=float(self._settings.mcp_timeout),
            headers={"User-Agent": "221b-ai-agent/1.0"},
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def issue_delegation_token(
        self,
        *,
        sub: str,
        case_id: str,
        run_id: str | None = None,
        tenant: str = DEFAULT_TENANT,
        roles: list[str] | None = None,
        act: str = DEFAULT_ACT,
        ttl_seconds: int = DEFAULT_DELEGATION_TTL_S,
    ) -> str:
        now = int(time.time())
        payload = {
            "sub": sub,
            "aud": AGENT_AUDIENCE,
            "exp": now + ttl_seconds,
            "iat": now,
            "jti": str(uuid.uuid4()),
            "tenant": tenant,
            "roles": list(roles if roles is not None else DEFAULT_ROLES),
            "act": act,
            "case_id": case_id,
            "run_id": run_id or str(uuid.uuid4()),
        }
        return jwt.encode(
            payload,
            self._settings.mcp_delegation_token_secret,
            algorithm="HS256",
        )

    async def list_tools(self, *, delegation_token: str) -> list[dict[str, Any]]:
        result = await self._json_rpc(
            method="tools/list",
            params=None,
            delegation_token=delegation_token,
            tool_name="tools/list",
            case_id=None,
        )
        tools = result.get("tools")
        if not isinstance(tools, list):
            raise MCPProtocolError("tools/list result missing 'tools' array")
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        delegation_token: str | None = None,
        sub: str = "analyst_david",
        case_id: str | None = None,
        run_id: str | None = None,
        tenant: str = DEFAULT_TENANT,
        roles: list[str] | None = None,
        act: str = DEFAULT_ACT,
    ) -> dict[str, Any]:
        token = delegation_token
        bound_case = case_id or arguments.get("case_id")
        if token is None:
            if not bound_case:
                raise ValueError("case_id required to issue delegation token")
            token = self.issue_delegation_token(
                sub=sub,
                case_id=str(bound_case),
                run_id=run_id,
                tenant=tenant,
                roles=roles,
                act=act,
            )

        result = await self._json_rpc(
            method="tools/call",
            params={"name": name, "arguments": arguments},
            delegation_token=token,
            tool_name=name,
            case_id=str(bound_case) if bound_case else None,
        )
        return self._parse_tool_result(result, name)

    async def get_case_brief(self, case_id: str, **ctx: Any) -> dict[str, Any]:
        return await self.call_tool(
            "get_case_brief",
            {"case_id": case_id},
            case_id=case_id,
            **ctx,
        )

    async def expand_neighborhood(
        self,
        case_id: str,
        *,
        node_id: str | None = None,
        max_hops: int | None = None,
        **ctx: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"case_id": case_id}
        if node_id is not None:
            args["node_id"] = node_id
        if max_hops is not None:
            args["max_hops"] = max_hops
        return await self.call_tool("expand_neighborhood", args, case_id=case_id, **ctx)

    async def trace_funds(
        self,
        case_id: str,
        from_account: str,
        since: str,
        until: str,
        *,
        to_account: str | None = None,
        min_amount_minor: int | None = None,
        max_hops: int | None = None,
        max_paths: int | None = None,
        **ctx: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "case_id": case_id,
            "from_account": from_account,
            "since": since,
            "until": until,
        }
        if to_account is not None:
            args["to_account"] = to_account
        if min_amount_minor is not None:
            args["min_amount_minor"] = min_amount_minor
        if max_hops is not None:
            args["max_hops"] = max_hops
        if max_paths is not None:
            args["max_paths"] = max_paths
        return await self.call_tool("trace_funds", args, case_id=case_id, **ctx)

    async def radix_search(
        self,
        case_id: str,
        name: str,
        kinds: list[str],
        *,
        name_lang: str | None = None,
        **ctx: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"case_id": case_id, "name": name, "kinds": kinds}
        if name_lang is not None:
            args["name_lang"] = name_lang
        return await self.call_tool("radix_search", args, case_id=case_id, **ctx)

    async def propose_finding(
        self,
        case_id: str,
        typology: str,
        claims: list[dict[str, Any]],
        *,
        report_draft_md: str | None = None,
        **ctx: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "case_id": case_id,
            "typology": typology,
            "claims": claims,
        }
        if report_draft_md is not None:
            args["report_draft_md"] = report_draft_md
        return await self.call_tool("propose_finding", args, case_id=case_id, **ctx)

    async def _json_rpc(
        self,
        *,
        method: str,
        params: dict[str, Any] | None,
        delegation_token: str,
        tool_name: str,
        case_id: str | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "id": 1}
        if params is not None:
            body["params"] = params

        max_attempts = 1 + self._settings.mcp_max_retries
        started = time.perf_counter()

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=0.2, max=2),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        ):
            with attempt:
                try:
                    response = await self._client.post(
                        "/mcp",
                        json=body,
                        headers={
                            "Authorization": f"Bearer {delegation_token}",
                            "Content-Type": "application/json",
                        },
                    )
                except httpx.TimeoutException as exc:
                    raise MCPTransportError(f"MCP request timed out: {exc}") from exc
                except httpx.RequestError as exc:
                    raise MCPTransportError(f"MCP transport error: {exc}") from exc

                if response.status_code == 401:
                    raise MCPAuthError("invalid delegation token")
                if response.status_code != 200:
                    raise MCPHTTPError(
                        f"MCP HTTP {response.status_code}",
                        status_code=response.status_code,
                    )

                try:
                    payload = response.json()
                except json.JSONDecodeError as exc:
                    raise MCPProtocolError("MCP response is not JSON") from exc

                if err := payload.get("error"):
                    code = int(err.get("code", 0))
                    message = str(err.get("message", "unknown error"))
                    if code == -32601 and message == "Tool not found":
                        raise MCPToolNotFound(message, code=code)
                    if code == -32603:
                        raise MCPToolError(message, code=code)
                    raise MCPRPCError(message, code=code)

                result = payload.get("result")
                if not isinstance(result, dict):
                    raise MCPProtocolError("MCP result is not an object")

                elapsed_ms = (time.perf_counter() - started) * 1000
                logger.info(
                    "mcp call ok",
                    extra={
                        "tool": tool_name,
                        "case_id": case_id,
                        "elapsed_ms": round(elapsed_ms, 2),
                    },
                )
                return result

        raise MCPTransportError("MCP request failed after retries")

    @staticmethod
    def _parse_tool_result(result: dict[str, Any], tool_name: str) -> dict[str, Any]:
        content = result.get("content")
        if not isinstance(content, list) or not content:
            raise MCPProtocolError(f"{tool_name}: missing content array")

        first = content[0]
        if not isinstance(first, dict) or first.get("type") != "text":
            raise MCPProtocolError(f"{tool_name}: expected content[0].type=text")

        text = first.get("text")
        if not isinstance(text, str):
            raise MCPProtocolError(f"{tool_name}: content[0].text must be string")

        if text == "<nil>":
            raise MCPResultNotJSON(f"{tool_name}: tool returned nil")
        if text.startswith("&{"):
            raise MCPResultNotJSON(f"{tool_name}: Go %v formatting, not JSON: {text[:120]}")

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MCPResultNotJSON(
                f"{tool_name}: content is not JSON: {text[:120]}"
            ) from exc

        if not isinstance(parsed, dict):
            raise MCPResultNotJSON(f"{tool_name}: parsed tool result is not an object")
        return parsed