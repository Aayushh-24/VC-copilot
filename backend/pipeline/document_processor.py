"""
VC Copilot – Document Processing Pipeline
Handles PDF ingestion, text extraction, cleaning, and semantic chunking.
"""

import re
import logging
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Represents a semantic chunk of a document."""
    chunk_id: str
    doc_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunk_index: int = 0
    word_count: int = 0

    def __post_init__(self):
        self.word_count = len(self.content.split())


@dataclass
class ProcessedDocument:
    """Fully processed document ready for embedding."""
    doc_id: str
    filename: str
    raw_text: str
    cleaned_text: str
    chunks: List[DocumentChunk]
    metadata: Dict[str, Any] = field(default_factory=dict)
    page_count: int = 0
    total_words: int = 0


class PDFExtractor:
    """Extracts text from PDF files using pdfplumber with PyMuPDF fallback."""

    def extract(self, file_path: str) -> tuple[str, int]:
        """Extract raw text from PDF. Returns (text, page_count)."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        text = ""
        page_count = 0

        # Try pdfplumber first (better for text PDFs)
        try:
            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                page_count = len(pdf.pages)
                pages_text = []
                for i, page in enumerate(pdf.pages):
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        pages_text.append(f"[Page {i + 1}]\n{page_text}")
                text = "\n\n".join(pages_text)
                logger.info(f"pdfplumber extracted {page_count} pages from {path.name}")
        except Exception as e:
            logger.warning(f"pdfplumber failed ({e}), trying PyMuPDF...")

        # Fallback to PyMuPDF (better for scanned/complex PDFs)
        if not text.strip():
            try:
                import fitz  # PyMuPDF
                doc = fitz.open(file_path)
                page_count = len(doc)
                pages_text = []
                for i, page in enumerate(doc):
                    page_text = page.get_text("text")
                    if page_text.strip():
                        pages_text.append(f"[Page {i + 1}]\n{page_text}")
                text = "\n\n".join(pages_text)
                doc.close()
                logger.info(f"PyMuPDF extracted {page_count} pages from {path.name}")
            except Exception as e:
                logger.error(f"PyMuPDF also failed: {e}")
                raise RuntimeError(f"Could not extract text from {file_path}")

        return text, page_count


class TextCleaner:
    """Cleans and normalizes extracted document text."""

    FINANCIAL_ABBREVIATIONS = {
        r'\bARR\b': 'Annual Recurring Revenue (ARR)',
        r'\bMRR\b': 'Monthly Recurring Revenue (MRR)',
        r'\bGMV\b': 'Gross Merchandise Value (GMV)',
        r'\bGPV\b': 'Gross Payment Volume (GPV)',
        r'\bNRR\b': 'Net Revenue Retention (NRR)',
        r'\bCAC\b': 'Customer Acquisition Cost (CAC)',
        r'\bLTV\b': 'Lifetime Value (LTV)',
        r'\bTAM\b': 'Total Addressable Market (TAM)',
        r'\bSAM\b': 'Serviceable Addressable Market (SAM)',
        r'\bSOM\b': 'Serviceable Obtainable Market (SOM)',
    }

    def clean(self, text: str, expand_abbreviations: bool = False) -> str:
        """Clean and normalize document text."""
        if not text:
            return ""

        # Remove excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        text = re.sub(r'\t+', ' ', text)

        # Remove page markers inserted during extraction
        text = re.sub(r'\[Page \d+\]\n', '', text)

        # Fix common PDF extraction artifacts
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)  # Fix hyphenated line breaks
        text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)  # Fix missing spaces (camelCase artifacts)

        # Normalize financial number formats
        text = re.sub(r'\$\s+(\d)', r'$\1', text)  # Fix "$ 1M" → "$1M"
        text = re.sub(r'(\d)\s*%', r'\1%', text)  # Fix "10 %" → "10%"

        # Remove non-printable characters
        text = re.sub(r'[^\x20-\x7E\n\r]', '', text)

        # Strip leading/trailing whitespace per line
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(line for line in lines if line)

        # Optionally expand financial abbreviations for better embedding
        if expand_abbreviations:
            for pattern, replacement in self.FINANCIAL_ABBREVIATIONS.items():
                text = re.sub(pattern, replacement, text)

        return text.strip()


class SemanticChunker:
    """
    Splits documents into semantic chunks using financial document structure.
    Respects section boundaries and financial context windows.
    """

    SECTION_HEADERS = [
        r'executive summary',
        r'company overview',
        r'business model',
        r'financial performance',
        r'financial metrics',
        r'revenue',
        r'market opportunity',
        r'market size',
        r'funding',
        r'investment',
        r'risks?( and challenges)?',
        r'team',
        r'product',
        r'technology',
        r'traction',
        r'competitive',
        r'go.to.market',
        r'use of proceeds',
    ]

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._header_pattern = re.compile(
            r'(?i)(?:^|\n)(' + '|'.join(self.SECTION_HEADERS) + r')[:\s\n]',
            re.MULTILINE
        )

    def chunk(self, doc_id: str, text: str, metadata: Dict = None) -> List[DocumentChunk]:
        """Split text into semantic chunks."""
        metadata = metadata or {}
        chunks = []

        # First try section-based splitting
        sections = self._split_by_sections(text)

        if len(sections) >= 3:
            logger.debug(f"Using section-based chunking: {len(sections)} sections found")
            for i, (section_title, section_text) in enumerate(sections):
                # If section is too large, further split it
                if len(section_text.split()) > self.chunk_size * 1.5:
                    sub_chunks = self._sliding_window_split(section_text)
                    for j, sub_text in enumerate(sub_chunks):
                        chunk = self._create_chunk(
                            doc_id=doc_id,
                            content=sub_text,
                            index=len(chunks),
                            metadata={
                                **metadata,
                                "section": section_title,
                                "sub_chunk": j,
                            }
                        )
                        chunks.append(chunk)
                else:
                    if section_text.strip():
                        chunk = self._create_chunk(
                            doc_id=doc_id,
                            content=section_text,
                            index=len(chunks),
                            metadata={**metadata, "section": section_title}
                        )
                        chunks.append(chunk)
        else:
            # Fallback: paragraph-based then sliding window
            logger.debug("Using sliding window chunking (no sections detected)")
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
            current = ""

            for para in paragraphs:
                if len((current + " " + para).split()) <= self.chunk_size:
                    current = (current + " " + para).strip()
                else:
                    if current:
                        chunk = self._create_chunk(doc_id, current, len(chunks), metadata)
                        chunks.append(chunk)
                    current = para

            if current:
                chunk = self._create_chunk(doc_id, current, len(chunks), metadata)
                chunks.append(chunk)

        logger.info(f"Created {len(chunks)} chunks for document {doc_id}")
        return chunks

    def _split_by_sections(self, text: str) -> List[tuple]:
        """Split document by financial section headers."""
        sections = []
        matches = list(self._header_pattern.finditer(text))

        if not matches:
            return []

        for i, match in enumerate(matches):
            section_title = match.group(1).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            section_text = text[start:end].strip()
            if section_text:
                sections.append((section_title, section_text))

        # Prepend anything before the first section header
        if matches and matches[0].start() > 50:
            preamble = text[:matches[0].start()].strip()
            if preamble:
                sections.insert(0, ("introduction", preamble))

        return sections

    def _sliding_window_split(self, text: str) -> List[str]:
        """Split large sections using sliding window with overlap."""
        words = text.split()
        chunks = []
        start = 0

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            start += self.chunk_size - self.chunk_overlap

        return chunks

    def _create_chunk(
        self, doc_id: str, content: str, index: int, metadata: Dict
    ) -> DocumentChunk:
        chunk_id = hashlib.md5(f"{doc_id}_{index}_{content[:50]}".encode()).hexdigest()[:16]
        return DocumentChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            content=content,
            metadata=metadata,
            chunk_index=index,
        )


class DocumentProcessor:
    """
    Main document processing pipeline.
    Orchestrates: extraction → cleaning → chunking.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.extractor = PDFExtractor()
        self.cleaner = TextCleaner()
        self.chunker = SemanticChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def process_pdf(self, file_path: str, metadata: Dict = None) -> ProcessedDocument:
        """Full pipeline: PDF → ProcessedDocument with chunks."""
        path = Path(file_path)
        doc_id = hashlib.sha256(path.name.encode()).hexdigest()[:16]
        metadata = metadata or {}

        logger.info(f"Processing document: {path.name}")

        # Extract
        raw_text, page_count = self.extractor.extract(file_path)
        logger.info(f"Extracted {len(raw_text)} characters from {page_count} pages")

        # Clean
        cleaned_text = self.cleaner.clean(raw_text)

        # Chunk
        doc_metadata = {
            "filename": path.name,
            "doc_id": doc_id,
            "page_count": page_count,
            **metadata,
        }
        chunks = self.chunker.chunk(doc_id, cleaned_text, doc_metadata)

        return ProcessedDocument(
            doc_id=doc_id,
            filename=path.name,
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            chunks=chunks,
            metadata=doc_metadata,
            page_count=page_count,
            total_words=len(cleaned_text.split()),
        )

    def process_text(self, text: str, doc_name: str = "manual_input", metadata: Dict = None) -> ProcessedDocument:
        """Process raw text directly (for testing/API use)."""
        doc_id = hashlib.sha256(text[:200].encode()).hexdigest()[:16]
        metadata = metadata or {}

        cleaned_text = self.cleaner.clean(text)
        doc_metadata = {"filename": doc_name, "doc_id": doc_id, **metadata}
        chunks = self.chunker.chunk(doc_id, cleaned_text, doc_metadata)

        return ProcessedDocument(
            doc_id=doc_id,
            filename=doc_name,
            raw_text=text,
            cleaned_text=cleaned_text,
            chunks=chunks,
            metadata=doc_metadata,
            total_words=len(cleaned_text.split()),
        )
