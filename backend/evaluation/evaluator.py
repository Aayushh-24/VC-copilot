"""
VC Copilot – Evaluation Framework
Evaluates RAG pipeline quality: semantic similarity, relevance, context precision.
"""

import json
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """Complete evaluation result for a single query."""
    query: str
    answer: str
    ground_truth: Optional[str]
    semantic_similarity: float
    answer_relevance: float
    context_precision: float
    context_recall: float
    faithfulness: float
    overall_score: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    """Aggregate benchmark result across multiple queries."""
    total_queries: int
    avg_semantic_similarity: float
    avg_answer_relevance: float
    avg_context_precision: float
    avg_faithfulness: float
    avg_overall_score: float
    pass_rate: float
    threshold: float
    individual_results: List[EvalResult] = field(default_factory=list)


class SemanticSimilarityEvaluator:
    """Evaluates semantic similarity between answer and ground truth."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                raise RuntimeError("sentence-transformers not installed")

    def score(self, text_a: str, text_b: str) -> float:
        """Compute cosine similarity between two texts."""
        self._load_model()
        from sentence_transformers import util
        emb_a = self._model.encode(text_a, normalize_embeddings=True)
        emb_b = self._model.encode(text_b, normalize_embeddings=True)
        return float(util.cos_sim(emb_a, emb_b))

    def batch_score(self, pairs: List[tuple]) -> List[float]:
        """Score multiple text pairs."""
        return [self.score(a, b) for a, b in pairs]


class AnswerRelevanceEvaluator:
    """
    Evaluates whether the answer is relevant to the question.
    Uses keyword overlap + semantic similarity heuristics.
    """

    def score(self, question: str, answer: str) -> float:
        q_words = set(question.lower().split()) - self._stopwords()
        a_words = set(answer.lower().split()) - self._stopwords()

        if not q_words:
            return 0.5

        # Keyword coverage
        covered = len(q_words.intersection(a_words))
        keyword_score = min(covered / len(q_words), 1.0)

        # Length heuristic (too short = low relevance)
        expected_length = max(30, len(question.split()) * 4)
        length_score = min(len(answer.split()) / expected_length, 1.0)

        # Financial specificity (does answer contain numbers?)
        import re
        has_numbers = bool(re.search(r'\d+(?:\.\d+)?[%$MBK]?', answer))
        specificity_bonus = 0.1 if has_numbers else 0.0

        return min(keyword_score * 0.5 + length_score * 0.4 + specificity_bonus + 0.1, 1.0)

    def _stopwords(self):
        return {
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "must", "shall", "to", "of", "in", "for",
            "on", "with", "at", "by", "from", "as", "into", "through", "and", "or",
            "but", "not", "what", "how", "why", "when", "where", "which", "who",
        }


class ContextPrecisionEvaluator:
    """
    Evaluates whether retrieved context chunks are relevant to the query.
    Higher precision = more retrieved chunks are actually useful.
    """

    def score(self, query: str, retrieved_chunks: List[Any]) -> float:
        if not retrieved_chunks:
            return 0.0

        q_words = set(query.lower().split())
        relevant_chunks = 0

        for chunk in retrieved_chunks:
            content = chunk.content if hasattr(chunk, "content") else str(chunk)
            c_words = set(content.lower().split())
            overlap = len(q_words.intersection(c_words)) / max(len(q_words), 1)
            if overlap > 0.1 or (hasattr(chunk, "score") and chunk.score > 0.5):
                relevant_chunks += 1

        return relevant_chunks / len(retrieved_chunks)


class FaithfulnessEvaluator:
    """
    Evaluates whether the answer is faithful to the retrieved context.
    Checks if answer claims are supported by context.
    """

    def score(self, answer: str, retrieved_chunks: List[Any]) -> float:
        if not retrieved_chunks or not answer:
            return 0.0

        # Build context corpus
        context_text = " ".join(
            chunk.content if hasattr(chunk, "content") else str(chunk)
            for chunk in retrieved_chunks
        ).lower()

        # Extract claims from answer (sentences)
        import re
        sentences = re.split(r'[.!?]+', answer)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

        if not sentences:
            return 0.5

        supported = 0
        for sentence in sentences:
            words = set(sentence.lower().split())
            # Check if key content words appear in context
            content_words = words - AnswerRelevanceEvaluator()._stopwords()
            if not content_words:
                supported += 1
                continue
            overlap = sum(1 for w in content_words if w in context_text)
            if overlap / max(len(content_words), 1) > 0.3:
                supported += 1

        return supported / len(sentences)


class RAGEvaluationFramework:
    """
    Complete evaluation framework for the VC Copilot RAG pipeline.
    """

    def __init__(self):
        self.semantic_eval = SemanticSimilarityEvaluator()
        self.relevance_eval = AnswerRelevanceEvaluator()
        self.precision_eval = ContextPrecisionEvaluator()
        self.faithfulness_eval = FaithfulnessEvaluator()

    def evaluate_single(
        self,
        query: str,
        answer: str,
        retrieved_chunks: List[Any],
        ground_truth: Optional[str] = None,
    ) -> EvalResult:
        """Evaluate a single query-answer pair."""

        # Answer relevance
        answer_relevance = self.relevance_eval.score(query, answer)

        # Context precision
        context_precision = self.precision_eval.score(query, retrieved_chunks)

        # Faithfulness
        faithfulness = self.faithfulness_eval.score(answer, retrieved_chunks)

        # Context recall (proxy: avg retrieval score)
        if retrieved_chunks and hasattr(retrieved_chunks[0], "score"):
            context_recall = sum(c.score for c in retrieved_chunks) / len(retrieved_chunks)
        else:
            context_recall = 0.5

        # Semantic similarity with ground truth
        semantic_similarity = 0.0
        if ground_truth:
            try:
                semantic_similarity = self.semantic_eval.score(answer, ground_truth)
            except Exception:
                semantic_similarity = 0.0
        else:
            # Without ground truth, use answer self-coherence proxy
            semantic_similarity = min(answer_relevance * 0.9, 1.0)

        # Overall weighted score
        overall_score = (
            answer_relevance * 0.30
            + context_precision * 0.25
            + faithfulness * 0.25
            + context_recall * 0.10
            + (semantic_similarity * 0.10 if ground_truth else answer_relevance * 0.10)
        )

        return EvalResult(
            query=query,
            answer=answer,
            ground_truth=ground_truth,
            semantic_similarity=round(semantic_similarity, 4),
            answer_relevance=round(answer_relevance, 4),
            context_precision=round(context_precision, 4),
            context_recall=round(context_recall, 4),
            faithfulness=round(faithfulness, 4),
            overall_score=round(overall_score, 4),
            details={
                "retrieval_count": len(retrieved_chunks),
                "has_ground_truth": ground_truth is not None,
            },
        )

    def benchmark(
        self,
        test_cases: List[Dict[str, Any]],
        rag_pipeline: Any,
        threshold: float = 0.6,
    ) -> BenchmarkResult:
        """
        Run benchmark evaluation across multiple test cases.
        
        test_cases: List of {query, ground_truth (optional), doc_id_filter (optional)}
        """
        results = []

        for i, case in enumerate(test_cases):
            logger.info(f"Evaluating case {i+1}/{len(test_cases)}: {case['query'][:60]}...")

            try:
                rag_response = rag_pipeline.query(
                    query=case["query"],
                    doc_id_filter=case.get("doc_id_filter"),
                    evaluate=False,
                )

                result = self.evaluate_single(
                    query=case["query"],
                    answer=rag_response.answer,
                    retrieved_chunks=rag_response.sources,
                    ground_truth=case.get("ground_truth"),
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Evaluation failed for case {i}: {e}")

        if not results:
            return BenchmarkResult(
                total_queries=0,
                avg_semantic_similarity=0,
                avg_answer_relevance=0,
                avg_context_precision=0,
                avg_faithfulness=0,
                avg_overall_score=0,
                pass_rate=0,
                threshold=threshold,
            )

        n = len(results)
        passing = sum(1 for r in results if r.overall_score >= threshold)

        return BenchmarkResult(
            total_queries=n,
            avg_semantic_similarity=round(sum(r.semantic_similarity for r in results) / n, 4),
            avg_answer_relevance=round(sum(r.answer_relevance for r in results) / n, 4),
            avg_context_precision=round(sum(r.context_precision for r in results) / n, 4),
            avg_faithfulness=round(sum(r.faithfulness for r in results) / n, 4),
            avg_overall_score=round(sum(r.overall_score for r in results) / n, 4),
            pass_rate=round(passing / n, 4),
            threshold=threshold,
            individual_results=results,
        )

    def load_test_cases_from_dataset(self, dataset_path: str) -> List[Dict]:
        """Load test cases from VC dataset Q&A pairs."""
        with open(dataset_path) as f:
            dataset = json.load(f)

        test_cases = []
        for doc in dataset:
            company = doc.get("company", "")
            doc_id = company.lower().replace(" ", "_")

            for qa in doc.get("qa_pairs", [])[:3]:  # Use first 3 Q&As per company
                test_cases.append({
                    "query": qa.get("question", ""),
                    "ground_truth": qa.get("answer", ""),
                    "doc_id_filter": doc_id,
                    "company": company,
                    "type": qa.get("type", "general"),
                })

        return test_cases
