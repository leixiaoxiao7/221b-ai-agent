"""221b AI Agent skeleton."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.graph import router as graph_router
from api.health import router as health_router
from api.memory import router as memory_router
from api.quick_query import router as quick_query_router
from api.query import router as query_router
from api.report import router as report_router
from api.sop import router as sop_router
from core.checkpointer import dispose_checkpointer
from core.database import dispose_engine
from graphs.graph_generation_graph import dispose_compiled_graph_generation_graph
from graphs.quick_query_graph import dispose_compiled_quick_query_graph
from graphs.report_generation_graph import dispose_compiled_report_generation_graph
from graphs.sop_execution_graph import dispose_compiled_sop_execution_graph


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Release DB pools on shutdown."""
    yield
    await dispose_compiled_report_generation_graph()
    await dispose_compiled_graph_generation_graph()
    await dispose_compiled_quick_query_graph()
    await dispose_compiled_sop_execution_graph()
    await dispose_checkpointer()
    await dispose_engine()


app = FastAPI(title="221b-ai-agent", lifespan=lifespan)
app.include_router(health_router)
app.include_router(memory_router)
app.include_router(query_router)
app.include_router(quick_query_router)
app.include_router(graph_router)
app.include_router(report_router)
app.include_router(sop_router)