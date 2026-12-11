"""Rule-based graph processing for GraphGen (M5.1). No LLM; MCP fields only."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

TIER_LABELS = {
    "source": "源头层",
    "relay": "中转层",
    "hub": "归集层",
    "exit": "出口层",
}

TIER_COLORS = {
    "source": "#b45309",
    "relay": "#0f766e",
    "hub": "#6d28d9",
    "exit": "#dc2626",
}


def merge_neighborhoods(
    payloads: list[dict[str, Any] | None],
) -> tuple[dict[str, Any], list[str]]:
    """Merge expand_neighborhood results; skip None slots."""
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[str, dict[str, Any]] = {}
    truncated = False
    conflicts: list[str] = []

    for payload in payloads:
        if not payload:
            continue
        if payload.get("truncated") is True:
            truncated = True
        for node in payload.get("nodes") or []:
            if not isinstance(node, dict):
                continue
            nid = node.get("id")
            if not nid:
                continue
            nid = str(nid)
            if nid not in nodes:
                nodes[nid] = node
            else:
                prev = nodes[nid]
                if prev.get("kind") != node.get("kind") or prev.get("label") != node.get("label"):
                    conflicts.append(nid)
        for edge in payload.get("edges") or []:
            if not isinstance(edge, dict):
                continue
            eid = edge.get("id")
            if not eid:
                continue
            eid = str(eid)
            if eid not in edges:
                edges[eid] = edge

    return (
        {
            "nodes": sorted(nodes.values(), key=lambda n: str(n.get("id", ""))),
            "edges": sorted(edges.values(), key=lambda e: str(e.get("id", ""))),
            "truncated": truncated,
        },
        conflicts,
    )


def aggregate_edges(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-node in/out degrees and per-currency amounts (transacted only)."""
    in_degree: dict[str, int] = defaultdict(int)
    out_degree: dict[str, int] = defaultdict(int)
    in_amt: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    out_amt: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for edge in graph.get("edges") or []:
        if not isinstance(edge, dict) or edge.get("kind") != "transacted":
            continue
        src = edge.get("from")
        dst = edge.get("to")
        if not src or not dst:
            continue
        src, dst = str(src), str(dst)
        out_degree[src] += 1
        in_degree[dst] += 1
        amount = edge.get("amount_minor")
        currency = edge.get("currency")
        if isinstance(amount, int) and not isinstance(amount, bool) and isinstance(currency, str) and currency:
            in_amt[dst][currency] += amount
            out_amt[src][currency] += amount

    all_ids = set(in_degree) | set(out_degree) | set(in_amt) | set(out_amt)
    result: dict[str, dict[str, Any]] = {}
    for nid in all_ids:
        result[nid] = {
            "in_degree": in_degree.get(nid, 0),
            "out_degree": out_degree.get(nid, 0),
            "in_amount_minor_by_currency": dict(in_amt.get(nid, {})),
            "out_amount_minor_by_currency": dict(out_amt.get(nid, {})),
        }
    return result


def classify_tier(in_degree: int, out_degree: int) -> str:
    if in_degree == 0 and out_degree > 0:
        return "source"
    if in_degree >= 2 and out_degree <= 1:
        return "hub"
    if in_degree > 0 and out_degree == 0:
        return "exit"
    if in_degree > 0 and out_degree > 0:
        return "relay"
    return "isolated"


def score_account(
    in_degree: int,
    out_degree: int,
    tier: str,
) -> tuple[int, str, list[str]]:
    score = 0
    reasons: list[str] = []
    if in_degree >= 3:
        score += 25
        reasons.append(f"入账笔数 {in_degree}（仅 kind=transacted）")
    if out_degree >= 3:
        score += 25
        reasons.append(f"出账笔数 {out_degree}（仅 kind=transacted）")
    if tier == "hub":
        score += 30
        reasons.append(f"归集结构：入度 {in_degree}，出度 {out_degree}")
    if tier == "source" and out_degree >= 2:
        score += 15
        reasons.append(f"源头结构：出度 {out_degree}，入度 0")
    if tier == "relay":
        score += 10
        reasons.append(f"中转结构：入度 {in_degree}，出度 {out_degree}")
    if not reasons:
        reasons.append("无足够的 transacted 聚合信号")
    score = min(score, 100)
    if score >= 55:
        level = "high"
    elif score >= 25:
        level = "medium"
    else:
        level = "low"
    return score, level, reasons


def _suggested_action(tier: str) -> str:
    if tier in ("source", "relay", "isolated"):
        return "expand_neighborhood"
    if tier in ("hub", "exit"):
        return "trace_funds"
    if tier == "owner":
        return "get_case_brief"
    return "expand_neighborhood"


def _format_money(amount_minor: int, currency: str) -> str:
    major = amount_minor / 100
    return f"{currency} {major:,.2f}"


def longest_transacted_path(
    graph: dict[str, Any],
    *,
    max_edges: int = 3,
) -> dict[str, Any] | None:
    edges = [
        e
        for e in (graph.get("edges") or [])
        if isinstance(e, dict) and e.get("kind") == "transacted" and e.get("from") and e.get("to")
    ]
    if not edges:
        return None

    adj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in edges:
        adj[str(e["from"])].append(e)

    best_nodes: list[str] = []
    best_edges: list[dict[str, Any]] = []

    starts = sorted(adj.keys())
    for start in starts:
        stack: list[tuple[str, list[str], list[dict[str, Any]]]] = [(start, [start], [])]
        while stack:
            node, path_nodes, path_edges = stack.pop()
            if len(path_edges) > len(best_edges):
                best_nodes = path_nodes
                best_edges = path_edges
            elif len(path_edges) == len(best_edges) and path_edges and path_nodes < best_nodes:
                best_nodes = path_nodes
                best_edges = path_edges
            if len(path_edges) >= max_edges:
                continue
            for e in adj.get(node, []):
                nxt = str(e["to"])
                if nxt in path_nodes:
                    continue
                stack.append((nxt, path_nodes + [nxt], path_edges + [e]))

    if not best_edges:
        return None

    currencies: list[str] = []
    total: int | None = 0
    for e in best_edges:
        amt = e.get("amount_minor")
        cur = e.get("currency")
        if isinstance(amt, int) and not isinstance(amt, bool) and isinstance(cur, str) and cur:
            currencies.append(cur)
            total = (total or 0) + amt
        else:
            total = None
            break
    if total is not None and currencies and len(set(currencies)) == 1:
        currency = currencies[0]
        total_amount = _format_money(total, currency)
        risk_reason = f"简单路径，边数 {len(best_edges)}，币种 {currency}"
    else:
        currency = currencies[0] if len(set(currencies)) == 1 else ""
        total = None
        total_amount = ""
        risk_reason = f"简单路径，边数 {len(best_edges)}，币种不一致或金额缺失，未加总"

    return {
        "path_id": "path-1",
        "label": "最长 transacted 路径",
        "node_ids": best_nodes,
        "edge_ids": [str(e.get("id", "")) for e in best_edges],
        "hops": len(best_edges),
        "total_amount_minor": total,
        "currency": currency if total is not None else (currency or ""),
        "total_amount": total_amount,
        "risk_reason": risk_reason,
    }


def build_render_spec(
    graph: dict[str, Any],
    aggregates: dict[str, dict[str, Any]],
    *,
    now: str,
    case_id: str,
) -> dict[str, Any]:
    nodes_in = graph.get("nodes") or []
    edges_in = graph.get("edges") or []
    node_by_id = {str(n["id"]): n for n in nodes_in if isinstance(n, dict) and n.get("id")}

    view_nodes: list[dict[str, Any]] = []
    risk_nodes: list[dict[str, Any]] = []
    high_count = 0
    medium_count = 0

    for node in nodes_in:
        if not isinstance(node, dict):
            continue
        nid = str(node.get("id", ""))
        kind = node.get("kind") or ""
        label = node.get("label") or nid
        if kind == "account":
            agg = aggregates.get(nid, {"in_degree": 0, "out_degree": 0})
            in_d = int(agg.get("in_degree", 0))
            out_d = int(agg.get("out_degree", 0))
            tier = classify_tier(in_d, out_d)
            score, level, reasons = score_account(in_d, out_d, tier)
            conf = 1 if score > 0 else 0
            if level == "high":
                high_count += 1
            elif level == "medium":
                medium_count += 1
            vn = {
                "id": nid,
                "kind": "account",
                "label": label,
                "tier": tier,
                "origin": "db",
                "risk_score": score,
                "risk_level": level,
                "risk_reasons": reasons,
                "ai_confidence": conf,
                "suggested_action": _suggested_action(tier),
            }
            view_nodes.append(vn)
            risk_nodes.append(
                {
                    "node_id": nid,
                    "node_label": label,
                    "tier": tier,
                    "risk_score": score,
                    "risk_level": level,
                    "risk_reasons": reasons,
                    "ai_confidence": conf,
                    "suggested_action": _suggested_action(tier),
                }
            )
        elif kind == "subject":
            vn = {
                "id": nid,
                "kind": "subject",
                "label": label,
                "tier": "owner",
                "origin": "db",
                "risk_score": 0,
                "risk_level": "low",
                "risk_reasons": ["主体节点，不参与 transacted 聚合"],
                "ai_confidence": 0,
                "suggested_action": _suggested_action("owner"),
            }
            view_nodes.append(vn)
            risk_nodes.append(
                {
                    "node_id": nid,
                    "node_label": label,
                    "tier": "owner",
                    "risk_score": 0,
                    "risk_level": "low",
                    "risk_reasons": ["主体节点，不参与 transacted 聚合"],
                    "ai_confidence": 0,
                    "suggested_action": _suggested_action("owner"),
                }
            )
        else:
            view_nodes.append(
                {
                    "id": nid,
                    "kind": kind,
                    "label": label,
                    "tier": "other",
                    "origin": "db",
                    "risk_score": None,
                }
            )

    view_edges: list[dict[str, Any]] = []
    transacted_count = 0
    for edge in edges_in:
        if not isinstance(edge, dict):
            continue
        if edge.get("kind") == "transacted":
            transacted_count += 1
        view_edges.append(
            {
                "id": edge.get("id"),
                "from": edge.get("from"),
                "to": edge.get("to"),
                "kind": edge.get("kind"),
                "origin": "db",
                "amount_minor": edge.get("amount_minor") if "amount_minor" in edge else None,
                "currency": edge.get("currency") if edge.get("currency") else None,
                "txn_id": edge.get("txn_id") if edge.get("txn_id") else None,
                "booked_at": edge.get("booked_at") if edge.get("booked_at") else None,
            }
        )

    account_tiers: dict[str, list[str]] = defaultdict(list)
    for vn in view_nodes:
        if vn.get("kind") == "account":
            account_tiers[str(vn.get("tier", ""))].append(str(vn["id"]))

    groups: list[dict[str, Any]] = []
    for tier in ("source", "relay", "hub", "exit"):
        ids = sorted(account_tiers.get(tier, []))
        if len(ids) < 2:
            continue
        groups.append(
            {
                "group_id": f"tier:{tier}",
                "label": TIER_LABELS[tier],
                "pattern": tier,
                "color": TIER_COLORS[tier],
                "node_ids": ids,
                "description": f"kind=account 且 tier={tier} 的节点，共 {len(ids)} 个",
            }
        )

    patterns: list[dict[str, Any]] = []
    for nid, agg in aggregates.items():
        if node_by_id.get(nid, {}).get("kind") != "account":
            continue
        in_d = agg["in_degree"]
        out_d = agg["out_degree"]
        if in_d >= 2:
            patterns.append(
                {
                    "pattern_type": "fan_in",
                    "confidence": 1,
                    "severity": "high" if in_d >= 3 else "medium",
                    "description": "至少 1 个账户的 transacted 入度 ≥ 2",
                }
            )
            break
    for nid, agg in aggregates.items():
        if node_by_id.get(nid, {}).get("kind") != "account":
            continue
        in_d, out_d = agg["in_degree"], agg["out_degree"]
        if out_d >= 2 and in_d <= 1:
            patterns.append(
                {
                    "pattern_type": "fan_out",
                    "confidence": 1,
                    "severity": "high" if out_d >= 3 else "medium",
                    "description": "至少 1 个账户的 transacted 出度 ≥ 2 且入度 ≤ 1",
                }
            )
            break
    key_path = longest_transacted_path(graph)
    key_paths = [key_path] if key_path else []
    if key_path and key_path["hops"] >= 2:
        patterns.append(
            {
                "pattern_type": "multi_hop",
                "confidence": 1,
                "severity": "high",
                "description": "存在长度 ≥ 2 的 transacted 简单路径",
            }
        )

    next_steps: list[dict[str, Any]] = []
    hubs = [
        (nid, aggregates[nid]["in_degree"], node_by_id[nid].get("label", nid))
        for nid in account_tiers.get("hub", [])
        if nid in aggregates and nid in node_by_id
    ]
    if hubs:
        hubs.sort(key=lambda x: (-x[1], x[0]))
        target_id, _, lbl = hubs[0]
        next_steps.append(
            {
                "id": "step-trace",
                "tool": "trace_funds",
                "target": target_id,
                "text": (
                    f"对「{lbl}」调用 trace_funds 需要 from_account、since、until。"
                    "from_account 是账户号；节点 id 以 acct: 开头时去掉前缀。"
                ),
            }
        )
    src_rel = sorted(account_tiers.get("source", []) + account_tiers.get("relay", []))
    if src_rel and len(next_steps) < 2:
        tid = src_rel[0]
        lbl = node_by_id.get(tid, {}).get("label", tid)
        next_steps.append(
            {
                "id": "step-expand",
                "tool": "expand_neighborhood",
                "target": tid,
                "text": f"对「{lbl}」再调用 expand_neighborhood。",
            }
        )

    node_count = len(view_nodes)
    edge_count = len(view_edges)
    summary = (
        f"节点 {node_count}，边 {edge_count}，其中 transacted {transacted_count}。"
        f"高风险 {high_count}，中风险 {medium_count}。分数只来自入度、出度和层级规则。"
    )
    if graph.get("truncated"):
        summary += "子图已截断。"

    risk_nodes.sort(key=lambda x: (-int(x["risk_score"]), str(x["node_id"])))

    return {
        "analysis_id": f"graph-{case_id}",
        "timestamp": now,
        "summary": summary,
        "stats": {
            "node_count": node_count,
            "entity_count": node_count,
            "edge_count": edge_count,
            "transacted_edge_count": transacted_count,
            "high_risk_count": high_count,
            "medium_risk_count": medium_count,
            "pattern_count": len(patterns),
            "truncated": bool(graph.get("truncated")),
            "inferred_entity_count": 0,
            "inferred_edge_count": 0,
        },
        "view": {"nodes": view_nodes, "edges": view_edges},
        "risk_nodes": risk_nodes,
        "groups": groups,
        "key_paths": key_paths,
        "patterns": patterns,
        "next_steps": next_steps[:2],
    }