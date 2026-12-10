from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(tags=["query"])


class Query(BaseModel):
    text: str


@router.post("/query")
async def query(q: Query):
    # LangGraph orchestration is not implemented yet (M4+).
    return {"result": f"Received: {q.text}"}