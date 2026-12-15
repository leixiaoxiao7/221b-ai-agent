"""Report prompt builders (M5). Citation brackets contain evidence[].id verbatim."""

from __future__ import annotations

import json
from typing import Any

from models.states import ReportGenState

TRACE_DISCLAIMER = "trace_funds 是带跳数上限的时间单调游走，不能写成同一笔资金的证明。"

REPORT_SYSTEM_PROMPT = f"""你是香港反洗錢調查專員，只根據輸入 JSON 撰寫草稿，不聲稱已向監管機構提交。

報告必須使用以下標題：
## 案件概述
## 關鍵發現
## 資金流向
## 風險評估
## 建議

引用格式：方括號內只能是 evidence[].id 的原文，例如 [ev-case-hk-001-001]。不得編造證據 id、金額、PEP、離岸實體。
retrieved_memory 只是提示，引用仍然只能是 evidence[].id，不得把记忆当成证据。
金額保持 amount_minor 與 currency，不在正文裡改單位含義。
{TRACE_DISCLAIMER}
trace 結果是 HKD 過濾後的路徑；無路徑不等於沒有其他幣種交易。
fund_trace 為 null 時，資金流向一節必須寫明未調用 trace_funds。
"""


def project_report_context(state: ReportGenState) -> dict[str, Any]:
    """Shrink oversized brief/graph payloads before they enter the prompt."""
    brief = state.get("case_brief")
    if isinstance(brief, dict):
        evidence = brief.get("evidence")
        if isinstance(evidence, list) and len(evidence) > 50:
            brief = {
                **brief,
                "evidence": [
                    {
                        "id": item.get("id"),
                        "kind": item.get("kind"),
                        "status": item.get("status"),
                    }
                    for item in evidence
                    if isinstance(item, dict)
                ],
            }

    graph = state.get("graph_data")
    if isinstance(graph, dict):
        edges = graph.get("edges") or []
        nodes = graph.get("nodes") or []
        if isinstance(edges, list) and len(edges) > 100:
            graph = {
                "truncated": graph.get("truncated"),
                "nodes": [
                    {
                        "id": node.get("id"),
                        "kind": node.get("kind"),
                        "label": node.get("label"),
                    }
                    for node in nodes
                    if isinstance(node, dict)
                ],
                "stats": {
                    "node_count": len(nodes) if isinstance(nodes, list) else 0,
                    "edge_count": len(edges),
                },
            }

    memories = state.get("retrieved_memory")
    if not isinstance(memories, list):
        memories = []

    return {
        "case_brief": brief,
        "graph_data": graph,
        "fund_trace": state.get("fund_trace"),
        "retrieved_memory": list(memories),
        "output_language": state.get("output_language") or "zh-HK",
    }


def build_report_messages(state: ReportGenState) -> list[dict[str, str]]:
    context = project_report_context(state)
    language = context["output_language"]
    trace_note = ""
    if context["fund_trace"] is None:
        trace_note = "\nfund_trace 為 null：資金流向一節寫明未調用 trace_funds。\n"
    user = (
        f"output_language={language}\n"
        f"{TRACE_DISCLAIMER}\n"
        f"{trace_note}"
        "請依案件概述、關鍵發現、資金流向、風險評估、建議撰寫 Markdown。\n"
        "引用只能使用 evidence[].id，例如 [ev-case-hk-001-001]。不得編造證據 id、金額、PEP、離岸實體。\n"
        "金額保持 amount_minor 與 currency。\n"
        f"{json.dumps(context, ensure_ascii=False, default=str)}"
    )
    return [
        {"role": "system", "content": REPORT_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
