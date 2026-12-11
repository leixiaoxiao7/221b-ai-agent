"""SOP template validation, param merge, and projection (M6, spec §4–§5)."""

from __future__ import annotations

import copy
import re
from typing import Any, Optional

from utils.trace_window import (
    validate_expand_max_hops,
    validate_min_amount_minor,
    validate_trace_max_hops,
    validate_trace_max_paths,
    validate_trace_times,
)

SOPNotFoundError = "SOPNotFoundError"
SOPSchemaError = "SOPSchemaError"
SOPParamError = "SOPParamError"

TRACE_FUNDS_DISCLAIMER = (
    "trace_funds 是带跳数上限的时间单调游走，不能写成同一笔资金的证明。"
)

_CANONICAL_SKILLS = frozenset(
    {"get_case_brief", "expand_neighborhood", "trace_funds", "radix_search"}
)
_SKILL_ALIASES = {"brief": "get_case_brief"}

_FORBIDDEN_PARAM_KEYS = frozenset(
    {
        "sub",
        "tenant",
        "run_id",
        "roles",
        "act",
        "delegation_token",
        "account_ids",
        "source_account",
        "currency",
    }
)

_SKILL_PARAM_KEYS: dict[str, frozenset[str]] = {
    "get_case_brief": frozenset(),
    "expand_neighborhood": frozenset({"node_id", "max_hops"}),
    "trace_funds": frozenset(
        {"from_account", "since", "until", "to_account", "min_amount_minor", "max_hops", "max_paths"}
    ),
    "radix_search": frozenset({"name", "kinds", "name_lang"}),
}

_ALLOWED_STEP_FIELDS = frozenset({"skill", "params", "stop_on_error", "depends_on"})
_PLACEHOLDER_RE = re.compile(r"^\{\{params\.([a-zA-Z0-9_]+)\}\}$")


def normalize_from_account(value: str) -> str:
    if value.startswith("acct:"):
        return value[len("acct:") :]
    return value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _canonical_skill(raw: str) -> Optional[str]:
    if raw in _SKILL_ALIASES:
        return _SKILL_ALIASES[raw]
    if raw in _CANONICAL_SKILLS:
        return raw
    if raw == "propose_finding":
        return None
    return None


def _resolve_placeholders(value: Any, request_params: dict[str, Any]) -> Any:
    if isinstance(value, str):
        match = _PLACEHOLDER_RE.match(value)
        if match:
            return request_params.get(match.group(1))
        return value
    if isinstance(value, dict):
        return {k: _resolve_placeholders(v, request_params) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_placeholders(v, request_params) for v in value]
    return value


def allowed_request_keys(normalized_steps: list[dict[str, Any]]) -> set[str]:
    keys: set[str] = {"case_id"}
    for step in normalized_steps:
        keys |= _SKILL_PARAM_KEYS[step["skill"]]
    return keys


def validate_request_params(
    request_params: dict[str, Any],
    normalized_steps: list[dict[str, Any]],
) -> Optional[str]:
    if not isinstance(request_params, dict):
        return "request params must be an object"
    allowed = allowed_request_keys(normalized_steps)
    for key in request_params:
        if key not in allowed:
            return f"unknown param: {key}"
        if key in _FORBIDDEN_PARAM_KEYS:
            return f"unknown param: {key}"
    return None


def normalize_sop_steps(raw_steps: Any) -> tuple[Optional[list[dict[str, Any]]], Optional[str]]:
    """Validate template shape; return normalized steps or a schema error message."""
    if not isinstance(raw_steps, list) or not raw_steps:
        return None, "sop_steps must be a non-empty array"

    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_steps):
        if not isinstance(raw, dict):
            return None, "sop_steps must be a non-empty array"
        unknown_fields = set(raw) - _ALLOWED_STEP_FIELDS
        if unknown_fields:
            name = sorted(unknown_fields)[0]
            return None, f"unknown step field: {name}"

        skill_raw = raw.get("skill")
        if not isinstance(skill_raw, str) or not skill_raw:
            return None, f"unknown skill: {skill_raw!r}"
        skill = _canonical_skill(skill_raw)
        if skill is None:
            if skill_raw == "propose_finding":
                return None, "skill not allowed: propose_finding"
            return None, f"skill not allowed: {skill_raw}"

        params = raw.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return None, "step params must be an object"

        for key in params:
            if key in _FORBIDDEN_PARAM_KEYS:
                return None, f"unknown param for {skill}: {key}"
            if key not in _SKILL_PARAM_KEYS[skill] and key != "case_id":
                return None, f"unknown param for {skill}: {key}"

        stop_on_error = raw.get("stop_on_error", False)
        if not isinstance(stop_on_error, bool):
            return None, "stop_on_error must be a boolean"

        depends_on = raw.get("depends_on", [])
        if depends_on is None:
            depends_on = []
        if not isinstance(depends_on, list):
            return None, "depends_on must be an array"
        seen: set[int] = set()
        for dep in depends_on:
            if not isinstance(dep, int) or isinstance(dep, bool):
                return None, "depends_on must reference an earlier step"
            if dep in seen:
                return None, "depends_on must reference an earlier step"
            seen.add(dep)
            if dep < 0 or dep >= len(raw_steps) or dep >= index:
                return None, "depends_on must reference an earlier step"

        normalized.append(
            {
                "skill": skill,
                "params": copy.deepcopy(params),
                "stop_on_error": stop_on_error,
                **({"depends_on": depends_on} if depends_on else {}),
            }
        )

    return normalized, None


def merge_and_project_step_params(
    *,
    skill: str,
    step_params: dict[str, Any],
    request_params: dict[str, Any],
    case_id: str,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Merge §5.2 and return MCP-ready kwargs or a param error message."""
    merged = copy.deepcopy(step_params or {})
    merged = _resolve_placeholders(merged, request_params)

    for key, value in (request_params or {}).items():
        if value is not None:
            merged[key] = value

    merged["case_id"] = case_id

    cleaned: dict[str, Any] = {}
    for key, value in merged.items():
        if value is None:
            continue
        cleaned[key] = value

    allowed = _SKILL_PARAM_KEYS[skill] | {"case_id"}
    projected: dict[str, Any] = {"case_id": case_id}
    for key, value in cleaned.items():
        if key not in allowed:
            continue
        projected[key] = value

    err = _validate_projected(skill, projected)
    if err:
        return None, err
    return projected, None


def _validate_projected(skill: str, projected: dict[str, Any]) -> Optional[str]:
    if skill == "get_case_brief":
        return None

    if skill == "expand_neighborhood":
        if "max_hops" in projected:
            value = projected["max_hops"]
            if not _is_int(value):
                return "max_hops must be between 1 and 3"
            err = validate_expand_max_hops(value)
            if err:
                return err
        return None

    if skill == "trace_funds":
        if not projected.get("from_account") or not projected.get("since") or not projected.get("until"):
            return "trace requires from_account, since, and until"
        time_err = validate_trace_times(str(projected["since"]), str(projected["until"]))
        if time_err:
            return time_err
        if "from_account" in projected:
            projected["from_account"] = normalize_from_account(str(projected["from_account"]))
        if "to_account" in projected:
            projected["to_account"] = normalize_from_account(str(projected["to_account"]))
        if "max_hops" in projected:
            value = projected["max_hops"]
            if not _is_int(value):
                return "trace.max_hops must be between 1 and 6"
            err = validate_trace_max_hops(value)
            if err:
                return err
        if "max_paths" in projected:
            value = projected["max_paths"]
            if not _is_int(value):
                return "trace.max_paths must be between 1 and 20"
            err = validate_trace_max_paths(value)
            if err:
                return err
        if "min_amount_minor" in projected:
            value = projected["min_amount_minor"]
            if not _is_int(value):
                return "min_amount_minor must be >= 0"
            err = validate_min_amount_minor(value)
            if err:
                return err
        return None

    if skill == "radix_search":
        name = projected.get("name")
        kinds = projected.get("kinds")
        if not isinstance(name, str) or not name.strip():
            return "radix_search requires a non-empty name"
        if not isinstance(kinds, list) or not kinds or not all(
            isinstance(k, str) and k for k in kinds
        ):
            return "radix_search requires a non-empty kinds array"
        return None

    return f"skill not allowed: {skill}"


def steps_include_trace_funds(steps: list[dict[str, Any]]) -> bool:
    return any(step.get("skill") == "trace_funds" for step in steps)


def summarize_execution(
    step_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute top-level status fields from step_results (spec §8)."""
    successes = [s for s in step_results if s.get("status") == "success"]
    failures = [s for s in step_results if s.get("status") == "failed"]
    completed_steps = len(successes)
    current_step = len(step_results)
    final_output = successes[-1]["result"] if successes else None

    if completed_steps == len(step_results) and step_results:
        status = "completed"
        error = None
        error_type = None
    elif successes and (failures or any(s.get("status") == "skipped" for s in step_results)):
        status = "partial"
        error = None
        error_type = None
    else:
        status = "failed"
        first_failed = failures[0] if failures else None
        error = first_failed.get("error") if first_failed else "SOP execution failed"
        error_type = first_failed.get("error_type") if first_failed else "SOPParamError"

    return {
        "status": status,
        "completed_steps": completed_steps,
        "current_step": current_step,
        "final_output": final_output,
        "error": error,
        "error_type": error_type,
    }