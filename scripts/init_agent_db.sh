#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

COMPOSE_FILE="${COMPOSE_FILE:-deploy/docker-compose-agent.yaml}"
CONTAINER="${AGENT_PG_CONTAINER:-221b-agent-postgres}"

echo "Initializing Agent database..."

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

AGENT_DB_USER="${AGENT_DB_USER:-b221}"
AGENT_DB_NAME="${AGENT_DB_NAME:-221b_agent}"

if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  echo "Starting postgres-agent via compose..."
  docker compose -f "$COMPOSE_FILE" up -d postgres-agent
  echo "Waiting for PostgreSQL..."
  sleep 8
fi

echo "Ensuring pgvector extension..."
docker exec "$CONTAINER" psql -U "$AGENT_DB_USER" -d "$AGENT_DB_NAME" -c \
  "CREATE EXTENSION IF NOT EXISTS vector;" || true

echo "Running Alembic migrations..."
"${ROOT}/.venv/bin/alembic" upgrade head

echo "Public tables:"
docker exec "$CONTAINER" psql -U "$AGENT_DB_USER" -d "$AGENT_DB_NAME" -t -c \
  "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY 1;"

echo "Agent database ready (localhost:5433, db=${AGENT_DB_NAME}, user=${AGENT_DB_USER})."