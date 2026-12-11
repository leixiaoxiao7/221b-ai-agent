"""HTTP contract for GraphGen and ReportGen without a live MCP gateway."""

import pytest
from langgraph.checkpoint.memory import MemorySaver

from core.checkpointer import get_checkpoint_config
from graphs.graph_generation_graph import compile_graph_generation_graph_for_tests
from graphs.report_generation_graph import compile_report_generation_graph_for_tests


class _FakeGraph:
    def __init__(self, payload):
        self.payload = payload
        self.config = None
        self.state = None

    async def ainvoke(self, state, config):
        self.state = state
        self.config = config
        return self.payload


@pytest.fixture
def fake_graphs(monkeypatch):
    graph = _FakeGraph({"render_spec": {"analysis_id": "graph-case-1"}, "error": None})
    report = _FakeGraph(
        {
            "report_markdown": "draft",
            "evidence_citations": ["ev-1"],
            "invalid_citations": [],
            "retrieved_memory": [],
            "llm_provider": "deepseek",
            "llm_model": "deepseek-chat",
            "mcp_errors": [],
            "error": None,
        }
    )

    async def graph_getter():
        return graph

    async def report_getter():
        return report

    monkeypatch.setattr("api.graph.get_compiled_graph_generation_graph", graph_getter)
    monkeypatch.setattr(
        "api.report.get_compiled_report_generation_graph",
        report_getter,
    )
    return graph, report


@pytest.mark.unit
def test_query_echo_unchanged(client):
    response = client.post("/query", json={"text": "hello"})
    assert response.status_code == 200
    assert response.json() == {"result": "Received: hello"}


@pytest.mark.unit
def test_graph_response_thread_matches_case(client, fake_graphs):
    graph, _report = fake_graphs
    response = client.post(
        "/graph/generate",
        json={"case_id": "case-1", "node_ids": ["acct:1"], "max_hops": 2},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["thread_id"] == body["case_id"] == "case-1"
    assert graph.config["configurable"]["thread_id"] == "case-1"
    assert graph.config["configurable"]["checkpoint_ns"] == "graph_gen"


@pytest.mark.unit
def test_report_response_thread_and_namespace(client, fake_graphs):
    _graph, report = fake_graphs
    response = client.post(
        "/report/analysis",
        json={"case_id": "case-1", "output_language": "zh-HK"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["thread_id"] == "case-1"
    assert body["report_type"] == "analysis"
    assert body["retrieved_memory"] == []
    assert report.config["configurable"]["checkpoint_ns"] == "report_gen"
    assert report.config["configurable"]["thread_id"] == "case-1"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "payload", "detail"),
    [
        (
            "/graph/generate",
            {"case_id": "case-1", "max_hops": 0},
            "max_hops must be between 1 and 3",
        ),
        (
            "/graph/generate",
            {"case_id": "case-1", "node_ids": [f"n{i}" for i in range(9)]},
            "node_ids exceeds 8",
        ),
        (
            "/report/analysis",
            {"case_id": "case-1", "output_language": "ja"},
            "output_language must be zh-HK, zh-CN, or en",
        ),
        (
            "/report/analysis",
            {"case_id": "case-1", "trace": {"from_account": "1"}},
            "trace requires from_account, since, and until",
        ),
        (
            "/report/analysis",
            {
                "case_id": "case-1",
                "trace": {
                    "from_account": "1",
                    "since": "not-a-date",
                    "until": "also-bad",
                },
            },
            "since and until must be RFC3339",
        ),
        (
            "/report/analysis",
            {
                "case_id": "case-1",
                "trace": {
                    "from_account": "1",
                    "since": "2024-06-01T00:00:00Z",
                    "until": "2024-08-01T00:00:00Z",
                },
            },
            "trace window exceeds 31 days",
        ),
    ],
)
def test_validation_details(client, path, payload, detail):
    response = client.post(path, json=payload)
    assert response.status_code == 400
    assert response.json()["detail"] == detail


@pytest.mark.unit
def test_compiled_graphs_accept_distinct_namespaces():
    saver = MemorySaver()
    compile_graph_generation_graph_for_tests(saver)
    compile_report_generation_graph_for_tests(saver)
    graph_cfg = get_checkpoint_config("case-1")
    graph_cfg["configurable"]["checkpoint_ns"] = "graph_gen"
    report_cfg = get_checkpoint_config("case-1")
    report_cfg["configurable"]["checkpoint_ns"] = "report_gen"
    assert graph_cfg["configurable"]["thread_id"] == report_cfg["configurable"]["thread_id"]
    assert graph_cfg["configurable"]["checkpoint_ns"] == "graph_gen"
    assert report_cfg["configurable"]["checkpoint_ns"] == "report_gen"
