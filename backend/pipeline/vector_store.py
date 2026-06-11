"""
VC Copilot – Embedding Engine & Vector Database
Uses sentence-transformers + ChromaDB for semantic search.
"""

import logging
import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single semantic search result."""
    chunk_id: str
    doc_id: str
    content: str
    score: float
    metadata: Dict[str, Any]
    rank: int = 0


class EmbeddingEngine:
    """Wraps sentence-transformers for document and query embedding."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading embedding model: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
                logger.info("Embedding model loaded successfully")
            except ImportError:
                raise RuntimeError(
                    "sentence-transformers not installed. Run: pip install sentence-transformers"
                )

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts into vectors."""
        self._load_model()
        embeddings = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string."""
        self._load_model()
        embedding = self._model.encode(
            query,
            normalize_embeddings=True,
        )
        return embedding.tolist()


class VectorStore:
    """
    ChromaDB-backed vector store for document chunks.
    Provides persistent storage and similarity search.
    """

    def __init__(
        self,
        persist_dir: str = "./data/embeddings/chroma_db",
        collection_name: str = "vc_documents",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_engine = EmbeddingEngine(model_name=embedding_model)
        self._client = None
        self._collection = None

    def _init_client(self):
        """Lazy initialization of ChromaDB client."""
        if self._client is None:
            try:
                import chromadb
                from chromadb.config import Settings as ChromaSettings

                os.makedirs(self.persist_dir, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=self.persist_dir,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
                logger.info(
                    f"ChromaDB initialized: {self.persist_dir} | "
                    f"Collection: {self.collection_name} | "
                    f"Documents: {self._collection.count()}"
                )
            except ImportError:
                raise RuntimeError("chromadb not installed. Run: pip install chromadb")

    def add_chunks(self, chunks: List[Any]) -> int:
        """
        Add document chunks to the vector store.
        chunks: List of DocumentChunk objects.
        Returns number of chunks added.
        """
        self._init_client()

        if not chunks:
            return 0

        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding_engine.embed_texts(texts)

        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = []
        for chunk in chunks:
            meta = {
                "doc_id": chunk.doc_id,
                "chunk_index": chunk.chunk_index,
                "word_count": chunk.word_count,
                **{k: str(v) for k, v in (chunk.metadata or {}).items()},
            }
            metadatas.append(meta)

        # Upsert to avoid duplicates on re-processing
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        logger.info(f"Added/updated {len(chunks)} chunks in vector store")
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_id_filter: Optional[str] = None,
        min_score: float = 0.3,
    ) -> List[SearchResult]:
        """
        Semantic similarity search.
        Returns ranked list of SearchResult objects.
        """
        self._init_client()

        if self._collection.count() == 0:
            logger.warning("Vector store is empty — no documents indexed yet")
            return []

        query_embedding = self.embedding_engine.embed_query(query)

        where_filter = None
        if doc_id_filter:
            where_filter = {"doc_id": {"$eq": doc_id_filter}}

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k * 2, self._collection.count()),  # Over-fetch for filtering
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        for i, (doc, meta, dist, chunk_id) in enumerate(
            zip(documents, metadatas, distances, ids)
        ):
            # Convert cosine distance to similarity score
            score = 1 - dist
            if score < min_score:
                continue

            search_results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    doc_id=meta.get("doc_id", "unknown"),
                    content=doc,
                    score=round(score, 4),
                    metadata=meta,
                    rank=i,
                )
            )

        # Re-rank by score and limit to top_k
        search_results.sort(key=lambda x: x.score, reverse=True)
        return search_results[:top_k]

    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks for a given document."""
        self._init_client()

        results = self._collection.get(
            where={"doc_id": {"$eq": doc_id}},
            include=["documents"],
        )

        if not results["ids"]:
            return 0

        self._collection.delete(ids=results["ids"])
        logger.info(f"Deleted {len(results['ids'])} chunks for doc_id: {doc_id}")
        return len(results["ids"])

    def list_documents(self) -> List[Dict]:
        """List all unique documents in the vector store."""
        self._init_client()

        all_meta = self._collection.get(include=["metadatas"])
        seen_docs = {}

        for meta in all_meta.get("metadatas", []):
            doc_id = meta.get("doc_id")
            if doc_id and doc_id not in seen_docs:
                seen_docs[doc_id] = {
                    "doc_id": doc_id,
                    "filename": meta.get("filename", "unknown"),
                    "page_count": meta.get("page_count", 0),
                }

        return list(seen_docs.values())

    def get_stats(self) -> Dict:
        """Return vector store statistics."""
        self._init_client()
        return {
            "total_chunks": self._collection.count(),
            "collection_name": self.collection_name,
            "persist_dir": self.persist_dir,
            "embedding_model": self.embedding_engine.model_name,
            "documents": len(self.list_documents()),
        }

    def load_dataset(self, dataset_path: str) -> int:
        """
        Load the VC dataset JSON directly into the vector store.
        Used for initial seeding.
        """
        import json
        from backend.pipeline.document_processor import DocumentChunk

        with open(dataset_path, "r") as f:
            dataset = json.load(f)

        total_added = 0
        for doc in dataset:
            company = doc.get("company", "Unknown")
            doc_id = company.lower().replace(" ", "_")

            chunks = []
            for i, chunk_text in enumerate(doc.get("chunks", [])):
                import hashlib
                chunk_id = hashlib.md5(f"{doc_id}_{i}_{chunk_text[:30]}".encode()).hexdigest()[:16]
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        content=chunk_text,
                        metadata={
                            "company": company,
                            "industry": doc.get("industry", ""),
                            "filename": f"{company}_document.txt",
                            "source": "vc_dataset",
                        },
                        chunk_index=i,
                    )
                )

            added = self.add_chunks(chunks)
            total_added += added
            logger.info(f"Loaded {added} chunks for {company}")

        return total_added
