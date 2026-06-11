"""
VC Copilot – Test Suite
Run with: pytest tests/ -v
"""

import json
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─── Document Processor Tests ────────────────────────────────────────────────
class TestDocumentProcessor:
    def test_text_cleaner_basic(self):
        from backend.pipeline.document_processor import TextCleaner
        cleaner = TextCleaner()
        dirty = "Hello   world\n\n\n\nThis  is  a   test."
        cleaned = cleaner.clean(dirty)
        assert "  " not in cleaned
        assert cleaned.count("\n\n") <= 1

    def test_text_cleaner_financial_numbers(self):
        from backend.pipeline.document_processor import TextCleaner
        cleaner = TextCleaner()
        text = "Revenue of $ 18M and growth of 155 %"
        cleaned = cleaner.clean(text)
        assert "$18M" in cleaned or "$ 18M" not in cleaned
        assert "155%" in cleaned or "155 %" not in cleaned

    def test_semantic_chunker_basic(self):
        from backend.pipeline.document_processor import SemanticChunker
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=20)
        text = """Executive Summary
        This is the executive summary section.

        Business Model
        The company uses a SaaS model with $99/month pricing.

        Financial Performance
        ARR is $10M with 150% YoY growth.

        Market Opportunity
        TAM is $5B by 2027.
        """
        chunks = chunker.chunk("test_doc", text)
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.doc_id == "test_doc"
            assert len(chunk.content) > 10

    def test_process_text(self):
        from backend.pipeline.document_processor import DocumentProcessor
        processor = DocumentProcessor()
        text = """Company Overview
        TestCo is a SaaS company with $5M ARR.

        Financial Performance
        Revenue grew 120% YoY. Burn rate is $200K/month.

        Risks
        Competition from established players is a concern.
        """
        doc = processor.process_text(text, "TestCo Report")
        assert doc.doc_id is not None
        assert len(doc.chunks) >= 1
        assert doc.total_words > 0


# ─── Vector Store Tests ───────────────────────────────────────────────────────
class TestVectorStore:
    def test_embedding_engine(self):
        from backend.pipeline.vector_store import EmbeddingEngine
        engine = EmbeddingEngine()
        texts = ["Revenue is $10M ARR", "The company raised a Series A"]
        embeddings = engine.embed_texts(texts)
        assert len(embeddings) == 2
        assert len(embeddings[0]) == 384  # all-MiniLM-L6-v2 dimension

    def test_embedding_normalization(self):
        from backend.pipeline.vector_store import EmbeddingEngine
        import numpy as np
        engine = EmbeddingEngine()
        embedding = engine.embed_query("What is the ARR?")
        norm = np.linalg.norm(embedding)
        assert abs(norm - 1.0) < 0.01  # Should be normalized

    def test_vector_store_add_and_search(self, tmp_path):
        from backend.pipeline.vector_store import VectorStore
        from backend.pipeline.document_processor import DocumentChunk

        vs = VectorStore(persist_dir=str(tmp_path / "chroma"), collection_name="test")

        chunks = [
            DocumentChunk(
                chunk_id="chunk_001",
                doc_id="doc_test",
                content="NovaPay has $18.4M ARR with 155% YoY growth in the FinTech space.",
                metadata={"company": "NovaPay", "filename": "novapay.txt"},
                chunk_index=0,
            ),
            DocumentChunk(
                chunk_id="chunk_002",
                doc_id="doc_test",
                content="The company faces regulatory risk from CFPB oversight of BaaS providers.",
                metadata={"company": "NovaPay", "filename": "novapay.txt"},
                chunk_index=1,
            ),
        ]

        added = vs.add_chunks(chunks)
        assert added == 2

        results = vs.search("What is the ARR growth rate?", top_k=2)
        assert len(results) >= 1
        assert results[0].score > 0.3

    def test_search_returns_ranked_results(self, tmp_path):
        from backend.pipeline.vector_store import VectorStore
        from backend.pipeline.document_processor import DocumentChunk

        vs = VectorStore(persist_dir=str(tmp_path / "chroma2"), collection_name="test2")

        chunks = [
            DocumentChunk(
                chunk_id=f"chunk_{i}",
                doc_id="doc_x",
                content=f"Content chunk {i}: {'ARR revenue growth' if i == 2 else 'unrelated text about weather'}",
                metadata={},
                chunk_index=i,
            )
            for i in range(5)
        ]
        vs.add_chunks(chunks)

        results = vs.search("What is the ARR?", top_k=3)
        if len(results) > 1:
            # Verify results are sorted by score
            scores = [r.score for r in results]
            assert scores == sorted(scores, reverse=True)


# ─── Entity Extractor Tests ───────────────────────────────────────────────────
class TestEntityExtractor:
    def test_extract_revenue(self):
        from backend.graph.knowledge_graph import EntityExtractor
        extractor = EntityExtractor()
        text = "NovaPay reported $18.4M ARR in 2023."
        result = extractor.extract_from_text(text, "doc1", "NovaPay")
        assert result.company == "NovaPay"

    def test_extract_from_dataset_record(self):
        from backend.graph.knowledge_graph import EntityExtractor

        extractor = EntityExtractor()
        record = {
            "company": "TestCo",
            "industry": "SaaS",
            "document_text": "TestCo is a SaaS platform with $5M ARR.",
            "entities": {
                "revenue": "$5M ARR",
                "growth_rate": "120% YoY",
                "investors": ["Accel Partners", "Sequoia Capital"],
                "funding_round": "Series A – $10M",
                "risks": ["Competition risk", "Market risk"],
            }
        }
        result = extractor.extract_from_dataset(record)
        assert result.company == "TestCo"
        assert len(result.entities) >= 1
        assert any(e.entity_type == "Investor" for e in result.entities)

    def test_dataset_json_structure(self):
        """Validate the VC dataset JSON is well-formed."""
        dataset_path = "./data/raw/vc_dataset.json"
        if not os.path.exists(dataset_path):
            pytest.skip("Dataset file not found")

        with open(dataset_path) as f:
            dataset = json.load(f)

        assert len(dataset) >= 5, "Dataset should have at least 5 companies"

        required_fields = ["company", "industry", "document_text", "chunks", "qa_pairs", "entities"]
        for doc in dataset:
            for field in required_fields:
                assert field in doc, f"Missing field '{field}' in {doc.get('company', 'unknown')}"
            assert len(doc["chunks"]) >= 3, f"Too few chunks for {doc['company']}"
            assert len(doc["qa_pairs"]) >= 5, f"Too few Q&A pairs for {doc['company']}"


# ─── Evaluation Tests ─────────────────────────────────────────────────────────
class TestEvaluator:
    def test_answer_relevance(self):
        from backend.evaluation.evaluator import AnswerRelevanceEvaluator
        evaluator = AnswerRelevanceEvaluator()

        # Highly relevant answer
        score_high = evaluator.score(
            "What is the ARR growth rate?",
            "The ARR grew from $7.2M to $18.4M, representing 155% YoY growth in 2023."
        )
        # Irrelevant answer
        score_low = evaluator.score(
            "What is the ARR growth rate?",
            "The weather today is sunny with mild temperatures."
        )
        assert score_high > score_low

    def test_context_precision(self):
        from backend.evaluation.evaluator import ContextPrecisionEvaluator
        from backend.pipeline.vector_store import SearchResult

        evaluator = ContextPrecisionEvaluator()
        mock_chunks = [
            SearchResult(
                chunk_id="c1", doc_id="d1",
                content="ARR is $18.4M with 155% YoY growth",
                score=0.9, metadata={}, rank=0
            ),
            SearchResult(
                chunk_id="c2", doc_id="d1",
                content="unrelated content about food",
                score=0.3, metadata={}, rank=1
            ),
        ]

        score = evaluator.score("What is the ARR growth rate?", mock_chunks)
        assert 0 <= score <= 1

    def test_faithfulness(self):
        from backend.evaluation.evaluator import FaithfulnessEvaluator
        from backend.pipeline.vector_store import SearchResult

        evaluator = FaithfulnessEvaluator()
        mock_chunks = [
            SearchResult(
                chunk_id="c1", doc_id="d1",
                content="NovaPay has $18.4M ARR and 155% growth rate with 68% gross margin",
                score=0.9, metadata={}, rank=0
            ),
        ]

        # Faithful answer (uses context data)
        faithful_score = evaluator.score(
            "NovaPay's ARR is $18.4M with 155% growth and 68% gross margin.",
            mock_chunks
        )
        # Hallucinated answer (invents data not in context)
        hallucinated_score = evaluator.score(
            "NovaPay is headquartered on Mars and has 9000 employees.",
            mock_chunks
        )
        assert faithful_score >= hallucinated_score


# ─── API Tests ────────────────────────────────────────────────────────────────
class TestAPI:
    """Integration tests — requires running backend."""

    @pytest.fixture
    def client(self):
        try:
            from fastapi.testclient import TestClient
            from backend.main import app
            return TestClient(app)
        except Exception:
            pytest.skip("Could not initialize test client")

    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_root_endpoint(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "VC Copilot" in data["name"]
        assert "endpoints" in data

    def test_example_queries_endpoint(self, client):
        response = client.get("/query/examples")
        assert response.status_code == 200
        data = response.json()
        assert "examples" in data
        assert len(data["examples"]) >= 3

    def test_graph_schema_endpoint(self, client):
        response = client.get("/graph-query/schema")
        assert response.status_code == 200
        data = response.json()
        assert "entities" in data
        assert "relationships" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
