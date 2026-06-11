"""
VC Copilot – Upload API Route
POST /upload – Accepts PDF/text documents, processes and indexes them.
"""

import os
import logging
import tempfile
from typing import Optional
from fastapi import APIRouter, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter()

# Lazy-loaded singletons
_processor = None
_vector_store = None
_kg_store = None
_entity_extractor = None


def get_services():
    global _processor, _vector_store, _kg_store, _entity_extractor
    if _processor is None:
        from backend.pipeline.document_processor import DocumentProcessor
        from backend.pipeline.vector_store import VectorStore
        from backend.graph.knowledge_graph import KnowledgeGraphStore, EntityExtractor
        from backend.utils.config import settings

        _processor = DocumentProcessor(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        _vector_store = VectorStore(
            persist_dir=settings.CHROMA_PERSIST_DIR,
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_model=settings.EMBEDDING_MODEL,
        )
        _kg_store = KnowledgeGraphStore()
        _entity_extractor = EntityExtractor()

    return _processor, _vector_store, _kg_store, _entity_extractor


class UploadResponse(BaseModel):
    success: bool
    doc_id: str
    filename: str
    chunks_indexed: int
    total_words: int
    page_count: int
    entities_extracted: dict
    message: str


@router.post("", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    company_name: Optional[str] = Form(None),
    industry: Optional[str] = Form(None),
    extract_entities: bool = Form(True),
    background_tasks: BackgroundTasks = None,
):
    """
    Upload and index a financial document (PDF or text).
    
    - Extracts text using pdfplumber/PyMuPDF
    - Cleans and chunks the document semantically  
    - Embeds chunks and stores in ChromaDB
    - Optionally extracts entities to knowledge graph
    """
    from backend.utils.config import settings

    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {settings.ALLOWED_EXTENSIONS}"
        )

    # Check file size
    content = await file.read()
    if len(content) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE_MB}MB"
        )

    # Save temporarily
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    tmp_path = os.path.join(settings.UPLOAD_DIR, file.filename)

    try:
        with open(tmp_path, "wb") as f:
            f.write(content)

        processor, vector_store, kg_store, entity_extractor = get_services()

        # Build metadata
        metadata = {}
        if company_name:
            metadata["company"] = company_name
        if industry:
            metadata["industry"] = industry

        # Process document
        logger.info(f"Processing uploaded document: {file.filename}")

        if ext == ".pdf":
            processed_doc = processor.process_pdf(tmp_path, metadata=metadata)
        else:
            text = content.decode("utf-8", errors="replace")
            processed_doc = processor.process_text(text, doc_name=file.filename, metadata=metadata)

        # Index chunks
        chunks_indexed = vector_store.add_chunks(processed_doc.chunks)

        # Extract entities
        entities_result = {}
        if extract_entities:
            extraction = entity_extractor.extract_from_text(
                text=processed_doc.cleaned_text,
                doc_id=processed_doc.doc_id,
                company=company_name or file.filename,
            )
            kg_store.store_extraction(extraction)
            entities_result = extraction.raw_extractions

        logger.info(
            f"Successfully indexed {chunks_indexed} chunks from {file.filename} "
            f"(doc_id: {processed_doc.doc_id})"
        )

        return UploadResponse(
            success=True,
            doc_id=processed_doc.doc_id,
            filename=file.filename,
            chunks_indexed=chunks_indexed,
            total_words=processed_doc.total_words,
            page_count=processed_doc.page_count,
            entities_extracted=entities_result,
            message=f"Document '{file.filename}' successfully processed and indexed.",
        )

    except Exception as e:
        logger.error(f"Upload processing failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@router.get("/list")
async def list_documents():
    """List all indexed documents."""
    try:
        _, vector_store, _, _ = get_services()
        docs = vector_store.list_documents()
        stats = vector_store.get_stats()
        return {
            "documents": docs,
            "total_documents": len(docs),
            "total_chunks": stats.get("total_chunks", 0),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and all its chunks from the index."""
    try:
        _, vector_store, _, _ = get_services()
        deleted = vector_store.delete_document(doc_id)
        return {"success": True, "deleted_chunks": deleted, "doc_id": doc_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/seed-dataset")
async def seed_from_dataset():
    """Seed the vector store with the built-in VC dataset (for demo/testing)."""
    try:
        import json
        from backend.utils.config import settings

        dataset_path = "./data/raw/vc_dataset.json"
        if not os.path.exists(dataset_path):
            raise HTTPException(status_code=404, detail="Dataset file not found")

        _, vector_store, kg_store, entity_extractor = get_services()

        # Load into vector store
        chunks_added = vector_store.load_dataset(dataset_path)

        # Load into knowledge graph
        with open(dataset_path) as f:
            dataset = json.load(f)

        entities_total = 0
        for doc in dataset:
            extraction = entity_extractor.extract_from_dataset(doc)
            result = kg_store.store_extraction(extraction)
            entities_total += result.get("entities", 0)

        return {
            "success": True,
            "chunks_indexed": chunks_added,
            "entities_extracted": entities_total,
            "companies_loaded": len(dataset),
            "message": f"Seeded {len(dataset)} companies with {chunks_added} chunks",
        }
    except Exception as e:
        logger.error(f"Dataset seeding failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
