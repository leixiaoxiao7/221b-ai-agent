# 221b-ai-agent

Python AI Agent skeleton for the 221b AML investigation platform.

## What runs today

- `GET /health`
- `POST /query` echoes the text

LangGraph, Claude, and MCP tools are listed as dependencies and are not wired up yet.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
cp .env.example .env

uvicorn agent:app --host 0.0.0.0 --port 7000 --reload
```

## Test

```bash
pytest
```
