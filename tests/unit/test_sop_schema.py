"""Unit tests for services/sop_schema.py (M6 spec §11.1)."""

from __future__ import annotations

import pytest

from services.sop_schema import (
    merge_and_project_step_params,
    normalize_sop_steps,
    validate_request_params,
)
def _two_step_raw() -> list[dict]:
    return [
        {"skill": "get_case_brief", "params": {}, "stop_on_error": True},
        {
            "skill": "trace_funds",
            "params": {
                "from_account": "{{params.from_account}}",
                "since": "{{params.since}}",
                "until": "{{params.until}}",
                "max_hops": 4,
            },
            "stop_on_error": True,
            "depends_on": [0],
        },
    ]


@pytest.mark.unit
def test_normalize_rejects_propose_finding():
    steps, err = normalize_sop_steps([{"skill": "propose_finding", "params": {}}])
    assert steps is None
    assert err == "skill not allowed: propose_finding"


@pytest.mark.unit
def test_normalize_aliases_brief_to_get_case_brief():
    steps, err = normalize_sop_steps([{"skill": "brief", "params": {}}])
    assert err is None
    assert steps[0]["skill"] == "get_case_brief"


@pytest.mark.unit
def test_normalize_rejects_empty_steps():
    steps, err = normalize_sop_steps([])
    assert steps is None
    assert "non-empty" in (err or "")


@pytest.mark.unit
def test_normalize_rejects_forbidden_step_params():
    steps, err = normalize_sop_steps(
        [{"skill": "expand_neighborhood", "params": {"account_ids": ["a"]}}]
    )
    assert steps is None
    assert "account_ids" in (err or "")


@pytest.mark.unit
def test_normalize_rejects_source_account_on_trace():
    steps, err = normalize_sop_steps(
        [{"skill": "trace_funds", "params": {"source_account": "x"}}]
    )
    assert steps is None
    assert "source_account" in (err or "")


@pytest.mark.unit
def test_normalize_rejects_currency_param():
    steps, err = normalize_sop_steps(
        [{"skill": "radix_search", "params": {"name": "n", "kinds": ["person"], "currency": "HKD"}}]
    )
    assert steps is None
    assert "currency" in (err or "")


@pytest.mark.unit
def test_normalize_rejects_self_referential_depends_on():
    steps, err = normalize_sop_steps(
        [{"skill": "get_case_brief", "params": {}, "depends_on": [0]}]
    )
    assert steps is None
    assert "earlier step" in (err or "")


@pytest.mark.unit
def test_normalize_rejects_forward_depends_on():
    raw = [
        {"skill": "get_case_brief", "params": {}, "depends_on": [1]},
        {"skill": "trace_funds", "params": {}},
    ]
    steps, err = normalize_sop_steps(raw)
    assert steps is None
    assert "earlier step" in (err or "")


@pytest.mark.unit
def test_merge_rejects_bool_max_hops():
    projected, err = merge_and_project_step_params(
        skill="expand_neighborhood",
        step_params={"max_hops": True},
        request_params={},
        case_id="c1",
    )
    assert projected is None
    assert err == "max_hops must be between 1 and 3"


@pytest.mark.unit
def test_merge_order_step_then_request_then_case_id():
    steps, _ = normalize_sop_steps(_two_step_raw())
    projected, err = merge_and_project_step_params(
        skill="trace_funds",
        step_params=steps[1]["params"],
        request_params={
            "from_account": "req-acct",
            "since": "2024-06-01T00:00:00Z",
            "until": "2024-06-15T00:00:00Z",
            "max_hops": 2,
            "case_id": "should-not-win",
        },
        case_id="case-final",
    )
    assert err is None
    assert projected["case_id"] == "case-final"
    assert projected["from_account"] == "req-acct"
    assert projected["max_hops"] == 2


@pytest.mark.unit
def test_merge_null_request_value_does_not_erase_step_default():
    steps, _ = normalize_sop_steps(_two_step_raw())
    projected, err = merge_and_project_step_params(
        skill="trace_funds",
        step_params=steps[1]["params"],
        request_params={
            "from_account": "6220001",
            "since": "2024-06-01T00:00:00Z",
            "until": "2024-06-15T00:00:00Z",
            "max_hops": None,
        },
        case_id="c1",
    )
    assert err is None
    assert projected["max_hops"] == 4


@pytest.mark.unit
def test_normalize_from_account_strips_single_acct_prefix():
    steps, _ = normalize_sop_steps(_two_step_raw())
    projected, err = merge_and_project_step_params(
        skill="trace_funds",
        step_params=steps[1]["params"],
        request_params={
            "from_account": "acct:6220001",
            "since": "2024-06-01T00:00:00Z",
            "until": "2024-06-15T00:00:00Z",
        },
        case_id="c1",
    )
    assert err is None
    assert projected["from_account"] == "6220001"


@pytest.mark.unit
def test_trace_window_boundary_31_days_ok():
    since = "2024-06-01T00:00:00Z"
    until = "2024-07-02T00:00:00Z"  # exactly 31 days later
    projected, err = merge_and_project_step_params(
        skill="trace_funds",
        step_params={},
        request_params={
            "from_account": "6220001",
            "since": since,
            "until": until,
        },
        case_id="c1",
    )
    assert err is None


@pytest.mark.unit
def test_trace_window_exceeds_31_days():
    projected, err = merge_and_project_step_params(
        skill="trace_funds",
        step_params={},
        request_params={
            "from_account": "6220001",
            "since": "2024-06-01T00:00:00Z",
            "until": "2024-07-03T00:00:00Z",
        },
        case_id="c1",
    )
    assert projected is None
    assert err == "trace window exceeds 31 days"


@pytest.mark.unit
def test_validate_request_params_unknown_key():
    steps, _ = normalize_sop_steps(_two_step_raw())
    err = validate_request_params({"node_id": "n1"}, steps)
    assert err == "unknown param: node_id"


@pytest.mark.unit
def test_validate_request_params_allows_trace_keys_only():
    steps, _ = normalize_sop_steps(_two_step_raw())
    assert (
        validate_request_params(
            {
                "from_account": "6220001",
                "since": "2024-06-01T00:00:00Z",
                "until": "2024-06-15T00:00:00Z",
            },
            steps,
        )
        is None
    )


@pytest.mark.unit
def test_expand_projection_only_allowed_keys():
    projected, err = merge_and_project_step_params(
        skill="expand_neighborhood",
        step_params={"node_id": "node-1", "max_hops": 2, "currency": "HKD"},
        request_params={},
        case_id="c1",
    )
    assert err is None
    assert set(projected.keys()) == {"case_id", "node_id", "max_hops"}
    assert "currency" not in projected