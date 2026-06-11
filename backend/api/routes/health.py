"""
VC Copilot – Health Check Route
"""

import logging
from fastapi import APIRouter

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("")
async def health_check():
    """Basic health check."""
    return {"status": "healthy", "service": "VC Copilot"}


@router.get("/detailed")
async def detailed_health():
    """Detailed system health including all components."""
    health = {
        "status": "healthy",
        "components": {}
    }

    # Check ChromaDB
    try:
        from backend.pipeline.vector_store import VectorStore
        from backend.utils.config import settings
        vs = VectorStore(persist_dir=settings.CHROMA_PERSIST_DIR)
        stats = vs.get_stats()
        health["components"]["vector_store"] = {
            "status": "ok",
            "total_chunks": stats.get("total_chunks", 0),
            "documents": stats.get("documents", 0),
        }
    except Exception as e:
        health["components"]["vector_store"] = {"status": "error", "detail": str(e)}
        health["status"] = "degraded"

    # Check Knowledge Graph
    try:
        from backend.graph.knowledge_graph import KnowledgeGraphStore
        kg = KnowledgeGraphStore()
        kg_stats = kg.get_graph_stats()
        health["components"]["knowledge_graph"] = {
            "status": "ok",
            "storage": kg_stats.get("storage", "unknown"),
            "total_entities": kg_stats.get("total_entities", 0),
        }
    except Exception as e:
        health["components"]["knowledge_graph"] = {"status": "error", "detail": str(e)}

    # Check LLM Provider
    try:
        from backend.utils.config import settings
        has_key = bool(settings.ANTHROPIC_API_KEY or settings.OPENAI_API_KEY)
        health["components"]["llm"] = {
            "status": "ok" if has_key else "no_api_key",
            "provider": settings.LLM_PROVIDER,
            "model": settings.ANTHROPIC_MODEL,
            "note": "Template fallback active" if not has_key else "AI-powered responses active",
        }
    except Exception as e:
        health["components"]["llm"] = {"status": "error", "detail": str(e)}

    return health
