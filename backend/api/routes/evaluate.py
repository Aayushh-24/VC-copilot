"""
VC Copilot – Evaluate API Route
POST /evaluate – Run evaluation benchmarks on the RAG pipeline.
"""

import logging
from typing import Optional, List
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter()

_evaluator = None
_pipeline = None


def get_evaluator_and_pipeline():
    global _evaluator, _pipeline
    if _evaluator is None:
        from backend.evaluation.evaluator import RAGEvaluationFramework
        from backend.pipeline.rag_pipeline import RAGPipeline
        from backend.pipeline.vector_store import VectorStore
        from backend.utils.config import settings

        vector_store = VectorStore(
            persist_dir=settings.CHROMA_PERSIST_DIR,
            collection_name=settings.CHROMA_COLLECTION_NAME,
        )
        _pipeline = RAGPipeline(vector_store=vector_store)
        _evaluator = RAGEvaluationFramework()
    return _evaluator, _pipeline


class EvalRequest(BaseModel):
    query: str
    answer: Optional[str] = None
    ground_truth: Optional[str] = None
    run_benchmark: bool = False
    threshold: float = 0.6


@router.post("")
async def evaluate_response(request: EvalRequest):
    """
    Evaluate a RAG response or run full benchmark suite.
    """
    try:
        evaluator, pipeline = get_evaluator_and_pipeline()

        if request.run_benchmark:
            # Run full benchmark from dataset
            test_cases = evaluator.load_test_cases_from_dataset("./data/raw/vc_dataset.json")
            if not test_cases:
                raise HTTPException(status_code=404, detail="No test cases found")

            result = evaluator.benchmark(
                test_cases=test_cases[:10],  # Limit for speed
                rag_pipeline=pipeline,
                threshold=request.threshold,
            )

            return {
                "benchmark": {
                    "total_queries": result.total_queries,
                    "avg_semantic_similarity": result.avg_semantic_similarity,
                    "avg_answer_relevance": result.avg_answer_relevance,
                    "avg_context_precision": result.avg_context_precision,
                    "avg_faithfulness": result.avg_faithfulness,
                    "avg_overall_score": result.avg_overall_score,
                    "pass_rate": result.pass_rate,
                    "threshold": result.threshold,
                    "individual_results": [
                        {
                            "query": r.query[:100],
                            "overall_score": r.overall_score,
                            "answer_relevance": r.answer_relevance,
                            "faithfulness": r.faithfulness,
                        }
                        for r in result.individual_results
                    ],
                }
            }

        # Single query evaluation
        if not request.answer:
            rag_response = pipeline.query(query=request.query)
            answer = rag_response.answer
            sources = rag_response.sources
        else:
            answer = request.answer
            sources = []

        # Get retrieved chunks for evaluation
        from backend.pipeline.rag_pipeline import RetrieverAgent
        retrieved = pipeline.retriever.retrieve(request.query)

        result = evaluator.evaluate_single(
            query=request.query,
            answer=answer,
            retrieved_chunks=retrieved,
            ground_truth=request.ground_truth,
        )

        return {
            "evaluation": {
                "query": result.query,
                "answer_preview": answer[:300] + "...",
                "semantic_similarity": result.semantic_similarity,
                "answer_relevance": result.answer_relevance,
                "context_precision": result.context_precision,
                "context_recall": result.context_recall,
                "faithfulness": result.faithfulness,
                "overall_score": result.overall_score,
                "has_ground_truth": result.ground_truth is not None,
                "details": result.details,
            }
        }

    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
