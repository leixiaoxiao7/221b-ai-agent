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


class GraphGenState(TypedDict, total=False):
    """State for GraphGenerationGraph (M5.1). thread_id == case_id."""

    case_id: str
    thread_id: str
    sub: str
    tenant: str
    run_id: str

    # Input (API: optional node_id, depth → max_hops)
    node_id: Optional[str]
    node_ids: list[str]
    max_hops: int

    # Intermediate
    seeds: list[str]
    neighborhoods: list[Any]
    graph_raw: Optional[Any]
    aggregates: Optional[dict[str, Any]]

    # Output
    render_spec: Optional[Any]
    error: Optional[str]

    metadata: dict[str, Any]


class ReportGenerationState(TypedDict, total=False):
    """ReportGenerationGraph state. report_type stays ``analysis``."""

    case_id: str
    thread_id: str
    report_type: str
    sections: list[dict]
    final_report: Optional[str]

    sub: str
    tenant: str
    run_id: str
    output_language: str
    node_id: Optional[str]
    max_hops: int
    from_account: Optional[str]
    since: Optional[str]
    until: Optional[str]
    to_account: Optional[str]
    min_amount_minor: Optional[int]
    trace_max_hops: Optional[int]
    trace_max_paths: Optional[int]

    case_brief: Optional[dict[str, Any]]
    graph_data: Optional[dict[str, Any]]
    fund_trace: Optional[dict[str, Any]]
    mcp_errors: list[str]
    retrieved_memory: list[Any]
    report_markdown: str
    evidence_citations: list[str]
    invalid_citations: list[str]
    llm_provider: Optional[str]
    llm_model: Optional[str]
    error: Optional[str]
    metadata: dict[str, Any]


ReportGenState = ReportGenerationState


class ChatbotState(TypedDict, total=False):
    """Chatbot graph state (M4.4 placeholder)."""

    thread_id: str
    messages: list[dict]
    current_query: str
    current_response: Optional[str]
    tools_used: list[str]
    metadata: dict[str, Any]


class SOPExecutionState(TypedDict, total=False):
    """SOPExecutionGraph state (M6). thread_id == case_id."""

    case_id: str
    thread_id: str
    sop_id: str
    params: dict[str, Any]

    sub: str
    tenant: str
    run_id: str

    domain_id: Optional[str]
    sop_name: Optional[str]
    version: Optional[int]
    sop_steps: Optional[list[dict]]

    current_step: int
    total_steps: int
    step_results: list[dict]
    completed_steps: int
    final_output: Optional[Any]

    status: str
    error: Optional[str]
    error_type: Optional[str]
    metadata: dict[str, Any]