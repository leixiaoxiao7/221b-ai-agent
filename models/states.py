"""LangGraph state type definitions (M3, spec §5).

Every state carries ``thread_id`` (== ``case_id``) so M4 graphs resume from
checkpoints, plus a ``metadata`` bag for non-core data. ``total=False``
allows LangGraph's partial/incremental state updates.
"""

from typing import Any, Literal, Optional, TypedDict

QuickQueryType = Literal["case_brief", "evidence_list", "account_info"]


class QuickQueryState(TypedDict, total=False):
    """State for the M4.1 QuickQueryGraph."""

    # Input
    query: str
    case_id: str
    thread_id: str
    query_type: QuickQueryType

    # Identity for MCP delegation (``sub`` == API ``user_id``)
    sub: str
    tenant: str
    run_id: str

    # Intermediate
    parsed_intent: Optional[str]
    mcp_tool: Optional[str]
    mcp_params: Optional[dict]

    # Output
    result: Optional[Any]
    error: Optional[str]

    # Metadata
    metadata: dict[str, Any]


class ReportGenerationState(TypedDict, total=False):
    """Report generation graph state (M4.3 placeholder)."""

    case_id: str
    thread_id: str
    report_type: str  # "analysis" | "fund_trace"
    sections: list[dict]
    final_report: Optional[str]
    metadata: dict[str, Any]


class ChatbotState(TypedDict, total=False):
    """Chatbot graph state (M4.4 placeholder)."""

    thread_id: str
    messages: list[dict]
    current_query: str
    current_response: Optional[str]
    tools_used: list[str]
    metadata: dict[str, Any]


class SOPExecutionState(TypedDict, total=False):
    """SOP execution graph state (M4.5 placeholder)."""

    thread_id: str
    sop_id: str
    current_step: int
    step_results: list[dict]
    final_output: Optional[Any]
    metadata: dict[str, Any]