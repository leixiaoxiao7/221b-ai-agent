"""Unit tests: graph_rules thresholds (M5.1)."""

import pytest

from services.graph_rules import (
    aggregate_edges,
    build_render_spec,
    classify_tier,
    merge_neighborhoods,
    score_account,
)


@pytest.mark.unit
def test_classify_hub_when_in2_out0():
    assert classify_tier(2, 0) == "hub"
    assert classify_tier(1, 0) == "exit"


@pytest.mark.unit
def test_aggregate_ignores_owns_counts_transacted():
    graph = {
        "nodes": [],
        "edges": [
            {"id": "o1", "kind": "owns", "from": "s1", "to": "a1"},
            {
                "id": "t1",
                "kind": "transacted",
                "from": "a1",
                "to": "a2",
                "amount_minor": 100,
                "currency": "HKD",
            },
        ],
        "truncated": False,
    }
    agg = aggregate_edges(graph)
    assert agg["a1"]["out_degree"] == 1
    assert agg["a2"]["in_degree"] == 1
    assert "s1" not in agg


@pytest.mark.unit
def test_score_high_at_55_from_hub_and_in_degree():
    score, level, reasons = score_account(3, 0, "hub")
    assert score == 55
    assert level == "high"
    assert any("入账笔数 3" in r for r in reasons)
    assert any("归集结构" in r for r in reasons)


@pytest.mark.unit
def test_score_medium_at_25_out_degree_only():
    score, level, _ = score_account(0, 3, "isolated")
    assert score == 25
    assert level == "medium"


@pytest.mark.unit
def test_score_exit_no_bonus():
    score, level, reasons = score_account(1, 0, "exit")
    assert score == 0
    assert level == "low"
    assert reasons == ["无足够的 transacted 聚合信号"]


@pytest.mark.unit
def test_merge_uses_from_to_and_dedupes_edges():
    a = {
        "nodes": [{"id": "n1", "kind": "account", "label": "A"}],
        "edges": [{"id": "e1", "kind": "transacted", "from": "n1", "to": "n2"}],
        "truncated": False,
    }
    b = {
        "nodes": [{"id": "n2", "kind": "account", "label": "B"}],
        "edges": [{"id": "e1", "kind": "transacted", "from": "n1", "to": "n2"}],
        "truncated": True,
    }
    merged, conflicts = merge_neighborhoods([a, b])
    assert len(merged["edges"]) == 1
    assert merged["edges"][0]["from"] == "n1"
    assert merged["truncated"] is True
    assert conflicts == []


@pytest.mark.unit
def test_build_render_spec_no_inferred_entities():
    graph = {
        "nodes": [{"id": "a1", "kind": "account", "label": "622"}],
        "edges": [],
        "truncated": False,
    }
    spec = build_render_spec(graph, aggregate_edges(graph), now="2026-01-01T00:00:00Z", case_id="c1")
    assert spec["stats"]["inferred_entity_count"] == 0
    assert spec["stats"]["inferred_edge_count"] == 0
    assert spec["analysis_id"] == "graph-c1"