# 📊 VC Copilot – Deal Intelligence Platform

> A production-grade AI system for venture capital document analysis using RAG pipelines, fine-tuned LLMs, and knowledge graph enrichment.

---

## 🏗️ Architecture Overview

```
vc_copilot/
├── backend/
│   ├── main.py                    # FastAPI application entry point
│   ├── api/routes/
│   │   ├── upload.py              # POST /upload — PDF ingestion & indexing
│   │   ├── query.py               # POST /query  — RAG pipeline Q&A
│   │   ├── evaluate.py            # POST /evaluate — benchmark metrics
│   │   ├── graph.py               # POST /graph-query — knowledge graph
│   │   └── health.py              # GET /health — system status
│   ├── pipeline/
│   │   ├── document_processor.py  # PDF extraction, cleaning, chunking
│   │   ├── vector_store.py        # ChromaDB embeddings + similarity search
│   │   └── rag_pipeline.py        # Retriever → Generator → Evaluator agents
│   ├── graph/
│   │   └── knowledge_graph.py     # Entity extraction + Neo4j/in-memory graph
│   ├── evaluation/
│   │   └── evaluator.py           # RAG quality metrics framework
│   └── utils/
│       ├── config.py              # Pydantic settings + env vars
│       └── logging_config.py      # Structured JSON logging
├── frontend/
│   └── app.py                     # Streamlit dashboard
├── models/
│   └── finetune.py                # LoRA/QLoRA fine-tuning pipeline
├── data/
│   └── raw/vc_dataset.json        # 7-company VC dataset with Q&A pairs
├── scripts/
│   └── manage.py                  # CLI: seed, finetune, benchmark
├── tests/
│   └── test_vc_copilot.py         # Pytest test suite
├── docker/
│   ├── Dockerfile.backend
│   └── Dockerfile.frontend
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start (Local — Recommended)

### 1. Clone and Set Up Environment

```bash
git clone <repo_url>
cd vc_copilot

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install core dependencies
pip install fastapi uvicorn[standard] pydantic pydantic-settings \
            pdfplumber PyMuPDF \
            sentence-transformers chromadb \
            anthropic openai \
            python-multipart aiofiles python-dotenv \
            neo4j numpy scikit-learn \
            streamlit plotly pandas requests \
            rich tqdm pytest pytest-asyncio
```

### 2. Configure API Keys

```bash
cp .env.example .env
```

Edit `.env` and set your LLM provider key:

```env
# Recommended: Anthropic Claude
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...

# OR: OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...

# OR: No LLM (uses template fallback — RAG retrieval still works)
LLM_PROVIDER=template
```

### 3. Seed the Demo Dataset

```bash
python scripts/manage.py seed
```

This loads 7 VC companies into ChromaDB and the knowledge graph.

### 4. Start the Backend API

```bash
uvicorn backend.main:app --reload --port 8000
```

API docs available at: **http://localhost:8000/docs**

### 5. Start the Frontend Dashboard

```bash
streamlit run frontend/app.py
```

Dashboard available at: **http://localhost:8501**

---

## 🐳 Docker Deployment

```bash
# Copy and configure environment
cp .env.example .env
# Edit .env with your API keys

# Build and start all services
docker compose up --build

# With Neo4j knowledge graph
docker compose --profile neo4j up --build
```

Services:
- **Backend API**: http://localhost:8000
- **Frontend Dashboard**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs
- **Neo4j Browser** (if enabled): http://localhost:7474

---

## 📡 API Reference

### POST /upload
Upload and index a financial document.

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@deal_memo.pdf" \
  -F "company_name=AcmeCo" \
  -F "industry=SaaS"
```

### POST /query
Query documents using the RAG pipeline.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is NovaPay'\''s ARR growth rate and burn multiple?",
    "top_k": 5,
    "evaluate": true
  }'
```

### POST /graph-query
Query the knowledge graph.

```bash
curl -X POST http://localhost:8000/graph-query \
  -H "Content-Type: application/json" \
  -d '{"query_type": "company", "entity_name": "NovaPay"}'
```

### POST /evaluate
Run evaluation benchmark.

```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"query": "benchmark", "run_benchmark": true, "threshold": 0.6}'
```

### POST /upload/seed-dataset
Seed the built-in VC dataset (demo mode).

```bash
curl -X POST http://localhost:8000/upload/seed-dataset
```

---

## 🧠 Fine-Tuning (LoRA/QLoRA)

Requires: CUDA GPU + `transformers peft bitsandbytes trl datasets`

```bash
# Step 1: Install fine-tuning dependencies
pip install transformers peft bitsandbytes trl datasets accelerate torch

# Step 2: Prepare training dataset from VC Q&A pairs
python scripts/manage.py prep-finetune

# Step 3: Run LoRA fine-tuning (Phi-2 by default)
python scripts/manage.py finetune --model microsoft/phi-2 --epochs 3

# Step 4: Fine-tuned model saved to ./models/finetuned/vc_copilot_lora
```

**Training Data**: 7 companies × ~7 Q&A pairs × 2 formats (Alpaca + ChatML) = ~100 training samples

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Answer Relevance** | Does the answer address the question? |
| **Context Precision** | Are retrieved chunks relevant to the query? |
| **Context Recall** | Did retrieval capture all relevant information? |
| **Faithfulness** | Is the answer grounded in retrieved context? |
| **Semantic Similarity** | How similar is answer to ground truth? |
| **Overall Score** | Weighted aggregate of all metrics |

Run benchmark:
```bash
python scripts/manage.py benchmark --limit 20 --threshold 0.6
```

---

## 🕸️ Knowledge Graph

The system builds a knowledge graph of:
- **Company** entities with financial properties
- **Investor** entities with portfolio relationships
- **Industry** categorization
- **Risk** entities linked to companies

**Default**: In-memory graph (no setup required)
**Production**: Neo4j (set `NEO4J_ENABLED=true`)

---

## 🧪 Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio

# Run all tests
pytest tests/ -v

# Run specific test class
pytest tests/test_vc_copilot.py::TestDocumentProcessor -v

# Run with coverage
pip install pytest-cov
pytest tests/ --cov=backend --cov-report=term-missing
```

---

## 📁 Dataset Structure

The included VC dataset (`data/raw/vc_dataset.json`) contains **7 realistic companies**:

| Company | Industry | ARR | Round |
|---------|----------|-----|-------|
| NovaPay | FinTech | $18.4M | Series B |
| CortexMD | HealthTech/AI | $28.7M | Series C |
| StackFleet | SaaS/DevOps | $9.8M | Series A |
| GreenLedger | Climate Tech | $22.1M | Series B |
| Cargowise AI | Logistics AI | $3.34M | Pre-Series A |
| Meld Health | Digital Health | $11.4M | Series A |
| Silo Commerce | E-commerce SaaS | $19.8M | Series B |

Each company includes:
- ✅ Full 400–800 word document
- ✅ Semantic chunks (6–7 per company)
- ✅ 5–8 VC analyst Q&A pairs with types
- ✅ Structured entity extractions

---

## ⚙️ Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `anthropic` | LLM backend: `anthropic`, `openai`, `huggingface`, `template` |
| `ANTHROPIC_API_KEY` | — | Claude API key |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `CHROMA_PERSIST_DIR` | `./data/embeddings/chroma_db` | ChromaDB storage path |
| `TOP_K_CHUNKS` | `5` | Number of chunks retrieved per query |
| `CHUNK_SIZE` | `512` | Max words per chunk |
| `NEO4J_ENABLED` | `false` | Enable Neo4j graph backend |
| `HF_MODEL_NAME` | `microsoft/phi-2` | HuggingFace model for fine-tuning |

---

## 🏛️ Multi-Agent Architecture

```
Query Input
    │
    ▼
[Agent 1: RetrieverAgent]
  └─ Semantic search in ChromaDB
  └─ Returns top-k ranked chunks
    │
    ▼
[Agent 2: GeneratorAgent]
  └─ Builds prompt with retrieved context
  └─ Calls LLM (Claude/GPT/Phi)
  └─ Returns grounded answer + confidence
    │
    ▼
[Agent 3: EvaluatorAgent]
  └─ Scores answer quality
  └─ Computes relevance, faithfulness, precision
  └─ Returns evaluation metrics
    │
    ▼
RAGResponse (answer + sources + scores)
```

---

## 🔒 Production Checklist

- [ ] Set `ENVIRONMENT=production` in `.env`
- [ ] Set `DEBUG=false`
- [ ] Use strong `NEO4J_PASSWORD`
- [ ] Configure proper `ALLOWED_ORIGINS` for CORS
- [ ] Mount persistent volume for ChromaDB
- [ ] Set up log rotation (configured automatically)
- [ ] Add API authentication (JWT/API key middleware)
- [ ] Enable Neo4j for production graph queries

---

## 📄 License

MIT License — Free to use, modify, and deploy.
