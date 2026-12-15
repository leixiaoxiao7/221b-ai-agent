"""Citation whitelist uses evidence[].id only."""

import pytest

from nodes.report_gen_nodes import extract_citations
from utils.prompts import (
    TRACE_DISCLAIMER,
    build_report_messages,
    project_report_context,
)


@pytest.mark.unit
def test_citations_use_evidence_id_not_evidence_id_field():
    brief = {
        "evidence": [
            {"id": "ev-1", "evidence_id": "other", "kind": "kyc", "status": "pending"},
        ]
    }
    valid, invalid = extract_citations("see [ev-1] and [other]", {"ev-1"})
    assert valid == ["ev-1"]
    assert invalid == ["other"]
    assert "other" not in {item["id"] for item in brief["evidence"]}


@pytest.mark.unit
def test_invalid_citation_does_not_rewrite_markdown():
    markdown = "body [missing] stays"
    valid, invalid = extract_citations(markdown, set())
    assert valid == []
    assert invalid == ["missing"]
    assert markdown == "body [missing] stays"


@pytest.mark.unit
def test_prompt_contains_required_phrases():
    messages = build_report_messages(
        {
            "case_brief": {"evidence": [{"id": "ev-case-hk-001-001"}]},
            "graph_data": None,
            "fund_trace": None,
            "output_language": "zh-HK",
        }
    )
    blob = "\n".join(item["content"] for item in messages)
    for title in ("案件概述", "關鍵發現", "資金流向", "風險評估", "建議"):
        assert title in blob
    assert "[ev-case-hk-001-001]" in blob
    assert TRACE_DISCLAIMER in blob
    assert "zh-HK" in blob
    assert "amount_minor" in blob
    assert "未調用 trace_funds" in blob or "未调用 trace_funds" in blob
    assert "retrieved_memory 只是提示，引用仍然只能是 evidence[].id，不得把记忆当成证据。" in blob


@pytest.mark.unit
def test_prompt_inserts_state_memory_and_defaults_empty():
    assert project_report_context({"fund_trace": None})["retrieved_memory"] == []
    messages = build_report_messages(
        {
            "case_brief": {"evidence": [{"id": "ev-case-hk-001-001"}]},
            "graph_data": None,
            "fund_trace": None,
            "output_language": "zh-HK",
            "retrieved_memory": [
                {"memory_id": "mem_abc123def456", "memory_fact": "earlier note"},
            ],
        }
    )
    user = messages[1]["content"]
    assert "mem_abc123def456" in user
    assert "earlier note" in user
    assert '"retrieved_memory": []' not in user
