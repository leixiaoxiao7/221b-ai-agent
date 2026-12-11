# 221b-ai-agent

Python AI Agent skeleton for the 221b AML investigation platform.

## What runs today

- `GET /health` → `{"status":"ok"}`
- `POST /query` echoes the text (`{"result":"Received: …"}`)
- `POST /query/quick` runs **QuickQueryGraph** (MCP only, no LLM): `case_brief`, `evidence_list`, `account_info`
- `POST /sop/execute` runs **SOPExecutionGraph** (MCP only, no LLM)

M0 adds `config/settings.py`, `services/llm/`, and `services/voice/` (mock/real providers).

M1 adds Agent DB (PostgreSQL + pgvector on **5433**), Redis (**6379**), Alembic migrations, and `core/database.py` / `core/redis_client.py`.

## Setup

Requires **Python 3.12+** (`mcp` and stack targets 3.12).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# Edit .env (at minimum DEEPSEEK_API_KEY for default LLM provider)
```

## Agent infrastructure (M1)

Start PostgreSQL (pgvector) and Redis:

```bash
docker compose -f deploy/docker-compose-agent.yaml up -d
```

Apply schema migrations (credentials match `docker-compose-agent.yaml` / `.env.example`):

```bash
chmod +x scripts/init_agent_db.sh
./scripts/init_agent_db.sh
# or manually:
.venv/bin/alembic upgrade head
```

Default DB: `localhost:5433`, database `221b_agent`, user `b221`, password `dev-password-change-me`.

## Run

```bash
.venv/bin/uvicorn agent:app --host 0.0.0.0 --port 7000 --reload
```

From repo root: `make agent` (uses `.venv`).

## M2 MCP (Go agent door)

The MCP client (`services/mcp_client.py`) talks to the Go **agent door** over **JSON-RPC 2.0** on `POST /mcp` (not `POST /mcp/call`).

| Env | Purpose |
|-----|---------|
| `MCP_GATEWAY_URL` | Default `http://localhost:8100` |
| `MCP_TIMEOUT` | Per-request timeout (seconds), default `30` |
| `MCP_MAX_RETRIES` | Retries after the first attempt for 5xx/transport, default `3` |
| `MCP_DELEGATION_TOKEN_SECRET` | HS256 secret; must match Go `auth.dev_secret` / `B221_DEV_JWT_SECRET` when the door is wired |
| `MCP_TEST_CASE_ID` | Optional real case id for integration `get_case_brief` |

Delegation JWT claims: `aud=b221-agent`, `act=agent-sim`, plus `sub`, `tenant`, `roles`, `case_id`, `run_id`, `exp`, `iat`, `jti`.

**Local integration tests** (`tests/integration/test_mcp_integration.py`) skip unless something listens on **localhost:8100**. Today `cmd/b221` may not start the MCP door yet; when it does, align the secret with Go (`configs/config.yaml` → `dev-only-change-me` unless overridden) before running:

```bash
.venv/bin/pytest -q -m integration tests/integration/test_mcp_integration.py
```

## M3: checkpointer & sessions

- `core/checkpointer.py` — `await get_checkpointer()` (`AsyncPostgresSaver` on a psycopg pool), `dispose_checkpointer()`, `get_checkpoint_config(thread_id)`.
- `services/session_service.py` + `models/session.py` — async CRUD over `sessions`; contract `thread_id == case_id`.
- `models/states.py` — `QuickQueryState` + placeholder states for M4 graphs.
- Alembic `002` adds `checkpoints.type`; apply with `.venv/bin/alembic upgrade head`.
- M4 usage: `await get_compiled_quick_query_graph()` then `ainvoke(..., get_checkpoint_config(case_id))`. The process closes the pool on shutdown.

## M4: QuickQueryGraph

- `graphs/quick_query_graph.py` — P0 graph `mcp_call → END`, lazy async compile with `AsyncPostgresSaver`.
- `nodes/quick_query_nodes.py` — maps `query_type` to `get_case_brief` / `expand_neighborhood` via `MCPClient`.
- `api/quick_query.py` — `POST /query/quick` body: `case_id`, `query_type`, optional `user_id` (delegation `sub`, default `analyst_david`), `tenant`.

Quick query needs **Go agent door** on **:8100** and **Agent PostgreSQL** on **:5433** (checkpointer). Set `MCP_DELEGATION_TOKEN_SECRET` to the same value as Go `auth.dev_secret` (local demo: `dev-only-change-me` in `221b-go/configs/config.yaml`). Suggested smoke case after rich seed: `case-hk-001`.

```bash
curl -s -X POST http://localhost:7000/query/quick \
  -H 'Content-Type: application/json' \
  -d '{"case_id":"case-hk-001","query_type":"case_brief","user_id":"analyst_david"}'
```

## M5: GraphGen and ReportGen

- `POST /graph/generate` — rule-only graph (`resolve_seeds → expand → aggregate → render_spec`). Body: `case_id`, optional `node_ids` or `node_id`, `max_hops` or `depth` (1–3, default 2). No LLM.
- `POST /report/analysis` — one `LLMRouter.call_with_fallback` (`task_type=report`). Optional `trace` needs `from_account`, `since`, `until` inside 31 days. Needs `DEEPSEEK_API_KEY` or `ANTHROPIC_API_KEY`.
- Both use `thread_id == case_id` and checkpoint namespaces `graph_gen` / `report_gen`.

`case-hk-001` in the rich seed has no graph members. A case with accounts, such as `case-hk-012` / `node-acct-case-hk-012-001`, returns nodes and edges.

```bash
curl -s -X POST http://127.0.0.1:7000/graph/generate \
  -H 'Content-Type: application/json' \
  -d '{"case_id":"case-hk-012","node_id":"node-acct-case-hk-012-001","depth":2}'

curl -s -X POST http://127.0.0.1:7000/report/analysis \
  -H 'Content-Type: application/json' \
  -d '{"case_id":"case-hk-001","output_language":"zh-HK"}'
```

## M6: SOP execution (zero LLM)

- `POST /sop/execute` — `load_sop → execute_steps` graph, checkpoint namespace `sop_exec`.
- Optional: `POST /sop/templates`, `GET /sop/templates?domain_id=`, `GET /sop/templates/{sop_id}`.
- Demo seed: `psql … -f deploy/db/sop-seed.sql` (same as `agent-sop-seed.sql`; `sop-fund-trace-basic` / `aml-hk`).

Needs **Go agent door** `:8100` and **Agent PG** `:5433`. Same delegation secret as QuickQuery.

```bash
curl -s -X POST http://127.0.0.1:7000/sop/execute \
  -H 'Content-Type: application/json' \
  -d '{
    "case_id":"case-hk-012",
    "sop_id":"sop-fund-trace-basic",
    "user_id":"analyst_david",
    "params":{
      "name":"张伟",
      "from_account":"6220001",
      "since":"2024-06-01T00:00:00Z",
      "until":"2024-06-15T00:00:00Z"
    }
  }'
```

## Test

```bash
.venv/bin/pytest -q
```

M3 checkpointer and session integration tests need Agent PostgreSQL on **5433** only. Other integration tests under `tests/integration/` also need Redis on **6379**. They skip when the required port is closed. MCP integration tests only need port **8100**.