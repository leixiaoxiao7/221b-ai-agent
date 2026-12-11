"""RFC3339 trace time window validation (shared by report API and SOP schema)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

TRACE_WINDOW = timedelta(days=31)


def parse_rfc3339(value: str) -> datetime:
    text = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def validate_trace_times(since: str, until: str) -> str | None:
    """Return an error detail string, or None when valid."""
    try:
        since_dt = parse_rfc3339(since)
        until_dt = parse_rfc3339(until)
    except ValueError:
        return "since and until must be RFC3339"
    if until_dt <= since_dt:
        return "until must be after since"
    if until_dt - since_dt > TRACE_WINDOW:
        return "trace window exceeds 31 days"
    return None


def validate_trace_max_hops(value: int) -> str | None:
    if value < 1 or value > 6:
        return "trace.max_hops must be between 1 and 6"
    return None


def validate_trace_max_paths(value: int) -> str | None:
    if value < 1 or value > 20:
        return "trace.max_paths must be between 1 and 20"
    return None


def validate_min_amount_minor(value: int) -> str | None:
    if value < 0:
        return "min_amount_minor must be >= 0"
    return None


def validate_expand_max_hops(value: int) -> str | None:
    if value < 1 or value > 3:
        return "max_hops must be between 1 and 3"
    return None