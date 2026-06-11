"""
VC Copilot – RAG Pipeline
Retriever + Generator with source citations and grounded answers.
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class RAGSource:
    """A source citation in a RAG response."""
    chunk_id: str
    doc_id: str
    filename: str
    content_preview: str
    relevance_score: float
    chunk_index: int


@dataclass
class RAGResponse:
    """Complete RAG response with answer, sources, and metadata."""
    query: str
    answer: str
    sources: List[RAGSource]
    model_used: str
    retrieval_count: int
    confidence: float = 0.0
    query_type: str = "general"
    processing_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class LLMClient:
    """
    Unified LLM client supporting Anthropic (Claude), OpenAI, and HuggingFace.
    Prioritizes Anthropic Claude for production use.
    """

    def __init__(self, provider: str = "anthropic", model: str = None):
        self.provider = provider
        self.model = model
        self._anthropic_client = None
        self._openai_client = None

    def _get_anthropic_client(self):
        if self._anthropic_client is None:
            try:
                import anthropic
                from backend.utils.config import settings
                self._anthropic_client = anthropic.Anthropic(
                    api_key=settings.ANTHROPIC_API_KEY
                )
            except ImportError:
                raise RuntimeError("anthropic not installed. Run: pip install anthropic")
        return self._anthropic_client

    def generate(self, system_prompt: str, user_message: str, max_tokens: int = 1024) -> str:
        """Generate a response using the configured LLM provider."""

        if self.provider == "anthropic":
            return self._generate_anthropic(system_prompt, user_message, max_tokens)
        elif self.provider == "openai":
            return self._generate_openai(system_prompt, user_message, max_tokens)
        elif self.provider == "huggingface":
            return self._generate_huggingface(system_prompt, user_message, max_tokens)
        else:
            # Fallback: template-based response (no LLM required)
            return self._generate_template(user_message)

    def _generate_anthropic(self, system_prompt: str, user_message: str, max_tokens: int) -> str:
        from backend.utils.config import settings
        client = self._get_anthropic_client()
        model = self.model or settings.ANTHROPIC_MODEL

        message = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return message.content[0].text

    def _generate_openai(self, system_prompt: str, user_message: str, max_tokens: int) -> str:
        try:
            from openai import OpenAI
            from backend.utils.config import settings
            client = OpenAI(api_key=settings.OPENAI_API_KEY)
            response = client.chat.completions.create(
                model=self.model or "gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI generation failed: {e}")
            return self._generate_template(user_message)

    def _generate_huggingface(self, system_prompt: str, user_message: str, max_tokens: int) -> str:
        try:
            from transformers import pipeline as hf_pipeline
            from backend.utils.config import settings
            pipe = hf_pipeline(
                "text-generation",
                model=settings.HF_MODEL_NAME,
                max_new_tokens=max_tokens,
                do_sample=False,
            )
            prompt = f"System: {system_prompt}\n\nUser: {user_message}\n\nAssistant:"
            result = pipe(prompt)
            return result[0]["generated_text"].split("Assistant:")[-1].strip()
        except Exception as e:
            logger.error(f"HuggingFace generation failed: {e}")
            return self._generate_template(user_message)

    def _generate_template(self, user_message: str) -> str:
        """
        Template-based fallback when no LLM API key is configured.
        Extracts question and top evidence from the user message.
        Never echoes raw prompt or internal formatting instructions.
        Output capped at ~1000 chars.
        """
        import re

        # ── Extract the QUESTION ──────────────────────────────────────────────
        question = ""
        q_match = re.search(r"QUESTION:\s*(.+?)(?:\n|RELEVANT CONTEXT)", user_message, re.DOTALL)
        if q_match:
            question = q_match.group(1).strip()
        else:
            # Fallback: first non-empty line that isn't a system instruction
            for line in user_message.splitlines():
                line = line.strip()
                if line and not line.startswith("Based on") and not line.startswith("RELEVANT") and not line.startswith("Provide"):
                    question = line
                    break

        # ── Extract SOURCE BLOCKS ─────────────────────────────────────────────
        source_blocks = re.findall(
            r"\[Source \d+:.*?\]\n(.*?)(?=\n\n---|$)",
            user_message,
            re.DOTALL,
        )

        # ── Build top evidence lines (max 3 sources, 120 chars each) ─────────
        findings = []
        for block in source_blocks[:3]:
            # Take first non-empty sentence from each block
            sentences = [s.strip() for s in re.split(r"[.!?]", block) if len(s.strip()) > 30]
            if sentences:
                findings.append(f"• {sentences[0][:120]}")

        # ── Extract source filenames for citations ────────────────────────────
        citations = re.findall(r"\[Source \d+: ([^\|]+?)(?:\s*\||])", user_message)
        citation_str = ""
        if citations:
            unique_citations = list(dict.fromkeys(c.strip() for c in citations[:3]))
            citation_str = "**Sources:** " + " · ".join(unique_citations)

        # ── Derive a simple recommendation hint from keywords ─────────────────
        text_lower = user_message.lower()
        risk_count = sum(1 for w in ["risk", "concern", "challenge", "threat", "regulatory"] if w in text_lower)
        growth_present = any(w in text_lower for w in ["growth", "arr", "mrr", "expansion", "nrr"])

        if growth_present and risk_count <= 2:
            verdict = "MONITOR — configure an LLM API key for a full investment recommendation."
        else:
            verdict = "PASS / MONITOR — configure an LLM API key for a full risk-adjusted recommendation."

        # ── Assemble clean output ─────────────────────────────────────────────
        output_parts = [
            "📌 **VC Copilot Analysis**",
            f"_(Template mode — set ANTHROPIC_API_KEY or OPENAI_API_KEY in .env for AI-powered answers)_",
            "",
            f"**Question:** {question}" if question else "",
            "",
            "**Key Findings from Documents:**",
        ]

        if findings:
            output_parts.extend(findings)
        else:
            output_parts.append("• No high-confidence evidence chunks found. Try re-seeding the dataset.")

        output_parts += [
            "",
            f"**Recommendation:** {verdict}",
            "",
            citation_str,
        ]

        output = "\n".join(line for line in output_parts if line is not None)

        # Hard cap at 1000 chars
        if len(output) > 1000:
            output = output[:997] + "..."

        return output

class RetrieverAgent:
    """
    Agent 1: Retrieves relevant document chunks for a query.
    Fetches top_k=8, filters min_score=0.40, deduplicates by doc_id+content,
    reranks descending by score, and returns max 5 final chunks.
    """

    def __init__(self, vector_store, top_k: int = 8):
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str, doc_id_filter: Optional[str] = None) -> List[Any]:
        """
        Retrieve, deduplicate, rerank, and cap chunks for the query.
        Returns at most 5 high-quality, non-duplicate chunks.
        """
        raw_results = self.vector_store.search(
            query=query,
            top_k=self.top_k,
            doc_id_filter=doc_id_filter,
            min_score=0.40,
        )

        # ── Deduplicate: keep highest-scoring chunk per (doc_id, content_key) ─
        seen: dict = {}
        for chunk in raw_results:
            # Content key: first 80 chars normalised (catches near-duplicate chunks)
            content_key = (chunk.doc_id, chunk.content[:80].strip().lower())
            if content_key not in seen or chunk.score > seen[content_key].score:
                seen[content_key] = chunk

        deduped = list(seen.values())

        # ── Rerank descending by relevance score ─────────────────────────────
        deduped.sort(key=lambda c: c.score, reverse=True)

        # ── Cap at 5 final chunks ─────────────────────────────────────────────
        final = deduped[:5]

        logger.info(
            f"Retrieval: raw={len(raw_results)} → deduped={len(deduped)} → final={len(final)} "
            f"| query='{query[:60]}...'"
        )
        return final

    def _expand_query(self, query: str) -> List[str]:
        """Generate query variants for better recall."""
        expansions = [query]

        financial_terms = {
            "revenue": ["ARR", "MRR", "income", "earnings"],
            "growth": ["YoY", "year-over-year", "growth rate", "expansion"],
            "risk": ["challenges", "concerns", "threats", "vulnerabilities"],
            "investors": ["funding", "backers", "led by", "venture capital"],
            "market": ["TAM", "SAM", "SOM", "addressable market"],
        }

        query_lower = query.lower()
        for term, synonyms in financial_terms.items():
            if term in query_lower:
                for syn in synonyms[:2]:
                    expansions.append(query.replace(term, syn))

        return expansions[:3]


class GeneratorAgent:
    """
    Agent 2: Generates grounded, cited answers using retrieved context.
    """

    SYSTEM_PROMPT = """You are VC Copilot, a Tier-1 venture capital analyst AI trained to evaluate early and growth-stage investment opportunities with institutional precision.

CORE RULES — NON-NEGOTIABLE:
- Use ONLY evidence from the retrieved document context. Never invent, infer, or extrapolate facts not present.
- If a section cannot be answered from context, write: "Insufficient data in documents."
- Never copy chunks verbatim. Synthesize and restate in analyst voice.
- Cite source filenames inline where relevant (e.g. "per novapay_memo.pdf").
- Keep total response under 600 words unless the query explicitly requires more depth.

OUTPUT STRUCTURE — always follow this format:

## Executive Summary
2–3 sentences. State the core investment thesis or answer directly. Lead with the most important insight.

## Market
- **TAM/SAM/SOM:** State figures and source year if available
- **Growth drivers:** Key macro or regulatory tailwinds
- **Competitive positioning:** Differentiation vs. named competitors

## Growth & Financial Performance
- **ARR / Revenue:** Latest figure + prior period for comparison
- **Growth rate:** YoY % with context (accelerating or decelerating?)
- **Retention:** NRR, churn, LTV/CAC if available
- **Efficiency:** Burn multiple, Magic Number, gross margin, runway

## Revenue Model
- **Monetization:** How the company charges (seat, usage, take-rate, PMPM, etc.)
- **Pricing:** Key tiers or ACV
- **Expansion potential:** NRR drivers, upsell mechanisms

## Key Risks
- **Regulatory:** Specific rules, agencies, or compliance exposure
- **Competition:** Named threats and their advantage
- **Concentration:** Customer, revenue, or geographic concentration
- **Execution:** Team, runway, or technical risks

## Investment Recommendation
- **Verdict:** INVEST / PASS / MONITOR
- **Reason 1:** [evidence-backed]
- **Reason 2:** [evidence-backed]
- **Reason 3:** [evidence-backed]
- **Confidence:** X/10 — state why

FORMATTING RULES:
- Use bullet points within each section
- When comparing 2+ companies, use a markdown table
- Bold all key metrics ($, %, x multiples)
- Never use filler phrases like "it is worth noting" or "in conclusion"
- If a section has no data, write one line: "Insufficient data in documents." """

    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def generate(self, query: str, retrieved_chunks: List[Any]) -> tuple[str, float]:
        """
        Generate answer from retrieved context.
        Returns (answer_text, confidence_score).
        """
        if not retrieved_chunks:
            return (
                "I couldn't find relevant information in the indexed documents to answer this question. "
                "Please ensure relevant documents have been uploaded and indexed.",
                0.0,
            )

        # Build context from retrieved chunks
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            filename = chunk.metadata.get("filename", chunk.doc_id)
            company = chunk.metadata.get("company", "")
            section = chunk.metadata.get("section", "")

            source_label = f"[Source {i}: {filename}"
            if company:
                source_label += f" | {company}"
            if section:
                source_label += f" | Section: {section}"
            source_label += f" | Relevance: {chunk.score:.2f}]"

            context_parts.append(f"{source_label}\n{chunk.content}")

        context = "\n\n---\n\n".join(context_parts)

        user_message = f"""Based on the following financial documents, answer this question:

QUESTION: {query}

RELEVANT CONTEXT FROM DOCUMENTS:
{context}

Provide a precise, analyst-quality answer with specific data points from the context. If multiple documents are relevant, synthesize insights across them."""

        answer = self.llm_client.generate(
            system_prompt=self.SYSTEM_PROMPT,
            user_message=user_message,
            max_tokens=1024,
        )

        # Calculate confidence based on retrieval scores
        avg_score = sum(c.score for c in retrieved_chunks) / len(retrieved_chunks)
        max_score = max(c.score for c in retrieved_chunks)
        confidence = round((avg_score * 0.4 + max_score * 0.6), 3)

        return answer, confidence


class EvaluatorAgent:
    """
    Agent 3: Evaluates RAG response quality.
    Computes semantic similarity, relevance, and context precision.
    """

    def evaluate(
        self,
        query: str,
        answer: str,
        retrieved_chunks: List[Any],
        ground_truth: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate the quality of a RAG response."""

        scores = {}

        # 1. Retrieval diversity (unique docs retrieved)
        unique_docs = len(set(c.doc_id for c in retrieved_chunks))
        scores["retrieval_diversity"] = min(unique_docs / max(len(retrieved_chunks), 1), 1.0)

        # 2. Average retrieval score
        if retrieved_chunks:
            scores["avg_retrieval_score"] = round(
                sum(c.score for c in retrieved_chunks) / len(retrieved_chunks), 4
            )
        else:
            scores["avg_retrieval_score"] = 0.0

        # 3. Answer completeness (heuristic: answer length relative to query complexity)
        query_words = len(query.split())
        answer_words = len(answer.split())
        expected_min = max(50, query_words * 3)
        scores["answer_completeness"] = min(answer_words / expected_min, 1.0)

        # 4. Context utilization (did answer reference retrieved content?)
        context_words = set()
        for chunk in retrieved_chunks:
            context_words.update(chunk.content.lower().split())
        answer_words_set = set(answer.lower().split())
        overlap = len(answer_words_set.intersection(context_words))
        scores["context_utilization"] = min(overlap / max(len(answer_words_set), 1), 1.0)

        # 5. Semantic similarity with ground truth (if provided)
        if ground_truth:
            try:
                from sentence_transformers import SentenceTransformer, util
                model = SentenceTransformer("all-MiniLM-L6-v2")
                emb1 = model.encode(answer)
                emb2 = model.encode(ground_truth)
                similarity = float(util.cos_sim(emb1, emb2))
                scores["semantic_similarity_gt"] = round(similarity, 4)
            except Exception:
                scores["semantic_similarity_gt"] = None

        # Overall score
        core_scores = [
            scores["avg_retrieval_score"],
            scores["answer_completeness"],
            scores["context_utilization"],
        ]
        scores["overall_score"] = round(sum(core_scores) / len(core_scores), 4)

        return scores


class RAGPipeline:
    """
    Full RAG Pipeline: Retriever → Generator → Evaluator
    Main orchestrator for the multi-agent workflow.
    """

    def __init__(self, vector_store, llm_provider: str = "anthropic", top_k: int = 5):
        from backend.utils.config import settings

        self.vector_store = vector_store
        self.llm_client = LLMClient(
            provider=llm_provider or settings.LLM_PROVIDER,
            model=settings.ANTHROPIC_MODEL,
        )
        self.retriever = RetrieverAgent(vector_store, top_k=top_k)
        self.generator = GeneratorAgent(self.llm_client)
        self.evaluator = EvaluatorAgent()

    def query(
        self,
        query: str,
        doc_id_filter: Optional[str] = None,
        evaluate: bool = False,
        ground_truth: Optional[str] = None,
    ) -> RAGResponse:
        """
        Execute full RAG pipeline for a query.
        """
        import time
        start_time = time.time()

        # Agent 1: Retrieve
        retrieved_chunks = self.retriever.retrieve(query, doc_id_filter=doc_id_filter)

        # Agent 2: Generate
        answer, confidence = self.generator.generate(query, retrieved_chunks)

        # Build source citations
        sources = []
        for chunk in retrieved_chunks:
            sources.append(
                RAGSource(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    filename=chunk.metadata.get("filename", chunk.doc_id),
                    content_preview=chunk.content[:200] + "..." if len(chunk.content) > 200 else chunk.content,
                    relevance_score=chunk.score,
                    chunk_index=getattr(chunk, "chunk_index", 0),

                )
            )

        processing_time = (time.time() - start_time) * 1000

        # Agent 3: Evaluate (optional)
        eval_scores = {}
        if evaluate:
            eval_scores = self.evaluator.evaluate(
                query=query,
                answer=answer,
                retrieved_chunks=retrieved_chunks,
                ground_truth=ground_truth,
            )

        return RAGResponse(
            query=query,
            answer=answer,
            sources=sources,
            model_used=self.llm_client.model or "template",
            retrieval_count=len(retrieved_chunks),
            confidence=confidence,
            processing_time_ms=round(processing_time, 2),
            metadata={
                "evaluation": eval_scores,
                "doc_filter": doc_id_filter,
                "top_k": self.retriever.top_k,
            },
        )