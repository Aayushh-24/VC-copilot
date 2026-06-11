"""
VC Copilot – Deal Intelligence Platform
Main FastAPI Application Entry Point
"""

import logging
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes import upload, query, evaluate, graph, health
from backend.utils.logging_config import setup_logging
from backend.utils.config import settings

# Setup structured logging
setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    logger.info("🚀 VC Copilot starting up...")
    logger.info(f"Environment: {settings.ENVIRONMENT}")
    logger.info(f"Vector DB path: {settings.CHROMA_PERSIST_DIR}")
    yield
    logger.info("🛑 VC Copilot shutting down...")


app = FastAPI(
    title="VC Copilot – Deal Intelligence Platform",
    description="""
    A production-grade AI system for venture capital document analysis.
    
    ## Features
    - **Document Processing**: Upload PDFs (deal memos, P&L, investor reports)
    - **RAG Pipeline**: Semantic search + LLM-grounded answers with citations
    - **Knowledge Graph**: Entity extraction and relationship queries (Neo4j)
    - **Fine-tuned Models**: Financial Q&A with LoRA/QLoRA fine-tuning
    - **Evaluation Framework**: Semantic similarity, relevance, context precision
    - **Multi-Agent Workflow**: Retriever → Generator → Evaluator agents
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Track request processing time."""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(round(process_time, 4))
    logger.info(
        f"{request.method} {request.url.path} "
        f"- {response.status_code} "
        f"- {round(process_time * 1000, 2)}ms"
    )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(f"Unhandled exception on {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.DEBUG else "An unexpected error occurred",
            "path": str(request.url.path),
        },
    )


# Register routers
app.include_router(health.router, prefix="/health", tags=["Health"])
app.include_router(upload.router, prefix="/upload", tags=["Document Upload"])
app.include_router(query.router, prefix="/query", tags=["RAG Query"])
app.include_router(evaluate.router, prefix="/evaluate", tags=["Evaluation"])
app.include_router(graph.router, prefix="/graph-query", tags=["Knowledge Graph"])


@app.get("/", tags=["Root"])
async def root():
    return {
        "name": "VC Copilot – Deal Intelligence Platform",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs",
        "endpoints": {
            "upload": "POST /upload",
            "query": "POST /query",
            "evaluate": "POST /evaluate",
            "graph_query": "POST /graph-query",
            "health": "GET /health",
        },
    }
