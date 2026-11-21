"""221b AI Agent skeleton."""

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="221b-ai-agent")


class Query(BaseModel):
    text: str


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/query")
async def query(q: Query):
    # LangGraph orchestration is not implemented yet.
    return {"result": f"Received: {q.text}"}
