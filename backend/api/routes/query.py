"""
VC Copilot – Query API Route
POST /query – RAG pipeline query with LLM-grounded answers and citations.
"""

import logging
from typing import Optional, List
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
router = APIRouter()

_rag_pipeline = None


def get_pipeline():
    global _rag_pipeline
    if _rag_pipeline is None:
        from backend.pipeline.rag_pipeline import RAGPipeline
        from backend.pipeline.vector_store import VectorStore
        from backend.utils.config import settings

        vector_store = VectorStore(
            persist_dir=settings.CHROMA_PERSIST_DIR,
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_model=settings.EMBEDDING_MODEL,
        )
        _rag_pipeline = RAGPipeline(
            vector_store=vector_store,
            llm_provider=settings.LLM_PROVIDER,
            top_k=settings.TOP_K_CHUNKS,
        )
    return _rag_pipeline


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=5, max_length=2000, description="The question to ask")
    doc_id_filter: Optional[str] = Field(None, description="Limit search to a specific document")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Number of chunks to retrieve")
    evaluate: bool = Field(False, description="Run evaluation metrics on the response")
    ground_truth: Optional[str] = Field(None, description="Ground truth answer for evaluation")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is NovaPay's ARR growth rate and what are the main financial risks?",
                "top_k": 5,
                "evaluate": True,
            }
        }


class SourceCitation(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    content_preview: str
    relevance_score: float
    chunk_index: int


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[SourceCitation]
    model_used: str
    retrieval_count: int
    confidence: float
    processing_time_ms: float
    evaluation: Optional[dict] = None


@router.post("", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query indexed documents using the RAG pipeline.
    
    Returns an AI-generated answer grounded in your documents,
    with source citations and relevance scores.
    """
    try:
        pipeline = get_pipeline()

        # Override top_k if specified
        if request.top_k:
            pipeline.retriever.top_k = request.top_k

        rag_response = pipeline.query(
            query=request.query,
            doc_id_filter=request.doc_id_filter,
            evaluate=request.evaluate,
            ground_truth=request.ground_truth,
        )

        return QueryResponse(
            query=rag_response.query,
            answer=rag_response.answer,
            sources=[
                SourceCitation(
                    chunk_id=s.chunk_id,
                    doc_id=s.doc_id,
                    filename=s.filename,
                    content_preview=s.content_preview,
                    relevance_score=s.relevance_score,
                    chunk_index=s.chunk_index,
                )
                for s in rag_response.sources
            ],
            model_used=rag_response.model_used,
            retrieval_count=rag_response.retrieval_count,
            confidence=rag_response.confidence,
            processing_time_ms=rag_response.processing_time_ms,
            evaluation=rag_response.metadata.get("evaluation") if request.evaluate else None,
        )

    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch")
async def batch_query(queries: List[str], doc_id_filter: Optional[str] = None):
    """Run multiple queries in batch."""
    try:
        pipeline = get_pipeline()
        results = []

        for q in queries[:10]:  # Limit to 10 per batch
            try:
                response = pipeline.query(query=q, doc_id_filter=doc_id_filter)
                results.append({
                    "query": q,
                    "answer": response.answer,
                    "confidence": response.confidence,
                    "source_count": response.retrieval_count,
                })
            except Exception as e:
                results.append({"query": q, "error": str(e)})

        return {"results": results, "total": len(results)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/examples")
async def get_example_queries():
    """Return example queries for the VC Copilot."""
    return {
        "examples": [
            {
                "category": "Financial Performance",
                "queries": [
                    "What is NovaPay's ARR and YoY growth rate?",
                    "Which company has the highest gross margin?",
                    "Compare burn rates across the indexed companies",
                    "What is CortexMD's LTV/CAC ratio?",
                ]
            },
            {
                "category": "Risk Analysis",
                "queries": [
                    "What are the key regulatory risks for FinTech companies in the portfolio?",
                    "Which company has the shortest runway?",
                    "What competitive threats does StackFleet face?",
                    "Summarize the reimbursement risks in the HealthTech companies",
                ]
            },
            {
                "category": "Market & Strategy",
                "queries": [
                    "Which company is targeting the largest TAM?",
                    "What is GreenLedger's go-to-market strategy for the EU?",
                    "How does Silo Commerce differentiate from Commercetools?",
                    "What PLG companies are in the portfolio?",
                ]
            },
            {
                "category": "Investment Analysis",
                "queries": [
                    "Which company offers the best risk-adjusted return at current valuation?",
                    "Compare ARR multiples across Series B companies",
                    "Which investors appear most frequently across the deals?",
                    "What are the use of proceeds for each funding round?",
                ]
            }
        ]
    }
