"""Unit tests for services/sop_service.py with a mocked AsyncSession."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
import pytest

from models.sop import SOPTemplate
from services.sop_service import SOPService, _coerce_sop_steps


def _make_db() -> MagicMock:
    db = MagicMock(name="AsyncSession")
    db.add = MagicMock(name="add")
    db.flush = AsyncMock(name="flush")
    db.refresh = AsyncMock(name="refresh")
    db.execute = AsyncMock(name="execute")
    return db


def _select_result(value) -> MagicMock:
    result = MagicMock(name="Result")
    result.scalar_one_or_none.return_value = value
    return result


def _list_result(rows) -> MagicMock:
    result = MagicMock(name="Result")
    result.all.return_value = rows
    return result


def _template(**overrides) -> SOPTemplate:
    values = {
        "sop_id": "sop-fund-trace-basic",
        "domain_id": "aml-hk",
        "sop_name": "HK fund trace",
        "sop_steps": [{"skill": "get_case_brief", "params": {}}],
        "version": 1,
        "is_active": True,
    }
    values.update(overrides)
    return SOPTemplate(**values)


@pytest.mark.unit
def test_coerce_sop_steps_parses_json_string():
    assert _coerce_sop_steps('[{"skill": "brief"}]') == [{"skill": "brief"}]


@pytest.mark.unit
def test_sop_model_maps_sop_templates_table():
    assert SOPTemplate.__table__.name == "sop_templates"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_sop_template_returns_active_row():
    db = _make_db()
    expected = _template(sop_steps='[{"skill": "get_case_brief"}]')
    db.execute.return_value = _select_result(expected)
    service = SOPService(db)

    row = await service.get_sop_template("sop-fund-trace-basic")

    assert row is expected
    assert row.sop_steps == [{"skill": "get_case_brief"}]
    where = str(db.execute.await_args.args[0].whereclause)
    assert "sop_id" in where
    assert "is_active" in where


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_sop_template_returns_none_when_missing():
    db = _make_db()
    db.execute.return_value = _select_result(None)
    service = SOPService(db)
    assert await service.get_sop_template("nope") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_sops_by_domain_maps_rows_without_steps():
    db = _make_db()
    created = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
    db.execute.return_value = _list_result(
        [("sop-a", "Name A", 2, created), ("sop-b", "Name B", 1, created)]
    )
    service = SOPService(db)

    rows = await service.list_sops_by_domain("aml-hk")

    assert rows == [
        {
            "sop_id": "sop-a",
            "sop_name": "Name A",
            "version": 2,
            "created_at": created.isoformat(),
        },
        {
            "sop_id": "sop-b",
            "sop_name": "Name B",
            "version": 1,
            "created_at": created.isoformat(),
        },
    ]
    order = str(db.execute.await_args.args[0]._order_by_clauses[0])
    assert "created_at" in order


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_sop_template_generates_id_and_flushes():
    db = _make_db()
    service = SOPService(db)
    steps = [{"skill": "get_case_brief", "params": {}}]

    sop_id = await service.create_sop_template(
        domain_id="aml-hk",
        sop_name="Demo",
        sop_steps=steps,
    )

    assert sop_id.startswith("sop_")
    hex_part = sop_id.removeprefix("sop_")
    assert len(hex_part) == 12
    int(hex_part, 16)
    added: SOPTemplate = db.add.call_args.args[0]
    assert added.domain_id == "aml-hk"
    assert added.sop_name == "Demo"
    assert added.sop_steps == steps
    assert added.version == 1
    assert added.is_active is True
    db.flush.assert_awaited_once()
    db.refresh.assert_awaited_once_with(added)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_sop_template_respects_explicit_sop_id():
    db = _make_db()
    service = SOPService(db)

    sop_id = await service.create_sop_template(
        domain_id="aml-hk",
        sop_name="Demo",
        sop_steps=[],
        sop_id="sop-fund-trace-basic",
    )

    assert sop_id == "sop-fund-trace-basic"
    assert db.add.call_args.args[0].sop_id == "sop-fund-trace-basic"