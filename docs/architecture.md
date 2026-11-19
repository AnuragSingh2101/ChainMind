# SupplyChain Copilot - System Architecture

## Overview

SupplyChain Copilot is a Retrieval-Augmented Generation (RAG) system designed for logistics and supply-chain knowledge management. It enables users to upload documents (PDF, DOCX, TXT, MD, CSV), index their content, and ask natural-language questions with grounded, cited answers.

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           SUPPLYCHAIN COPILOT                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐  │
│  │   Document   │───▶│   Document   │───▶│   Text       │───▶│  Chunk   │  │
│  │   Upload     │    │   Parsing    │    │   Cleaning   │    │  Creation│  │
│  └──────────────┘    └──────────────┘    └──────────────┘    └────┬─────┘  │
│                                                                    │        │
│                                                                    ▼        │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐  │
│  │  Generation  │◀───│   Context    │◀───│   Reranking  │◀───│ Retrieval│  │
│  │   (LLM)      │    │  Construction│    │  (Optional)  │    │ Pipeline │  │
│  └──────────────┘    └──────────────┘    └──────────────┘    └────┬─────┘  │
│                                                                    │        │
│                                                                    ▼        │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐  │
│  │  Citation    │◀───│   Answer     │◀───│   Embedding  │◀───│  Vector  │  │
│  │  Validation  │    │   Output     │    │   Generation │    │  Database│  │
│  └──────────────┘    └──────────────┘    └──────────────┘    └──────────┘  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Document Ingestion Layer (`src/ingestion/`)

**Responsibility**: Parse and extract text from various document formats.

**Components**:
- `PDFLoader`: Uses PyMuPDF (fitz) for PDF text extraction with page-level metadata
- `DocxLoader`: Uses python-docx for Word document parsing
- `TxtLoader`: Handles plain text and Markdown files
- `DocumentManager`: Orchestrates loading, validates files, manages document registry

**Key Features**:
- Page-level metadata preservation for citations
- File type validation and size limits
- Corrupted file handling
- Duplicate detection via content hashing
- Optional OCR support (future enhancement)

### 2. Text Processing Layer (`src/processing/`)

**Responsibility**: Clean extracted text and create semantic chunks.

**Components**:
- `TextCleaner`: Normalizes whitespace, removes headers/footers, fixes encoding
- `Chunker`: Implements multiple chunking strategies:
  - **Fixed-size**: Uniform character/token chunks with overlap
  - **Recursive**: Hierarchical splitting (paragraphs → sentences → tokens)
  - **Sentence-based**: Preserves sentence boundaries using NLTK/spaCy

**Chunk Metadata**:
- Document ID and filename
- Page number(s)
- Section/chapter headers (when detectable)
- Chunk index and character offsets
- Content hash for deduplication

### 3. Embedding Generation Layer (`src/embeddings/`)

**Responsibility**: Convert text chunks into dense vector representations.

**Model**: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, 22M params)

**Features**:
- Batch processing for efficiency
- L2 normalization for cosine similarity
- CPU/GPU device selection
- Embedding cache for repeated texts
- Dimension validation

**Why all-MiniLM-L6-v2?**:
- Small footprint (~90 MB)
- Fast inference on CPU
- Good semantic quality for general domains
- Well-tested in production RAG systems

### 4. Vector Database Layer (`src/vectorstore/`)

**Responsibility**: Store and retrieve vector embeddings with metadata.

**Backend**: ChromaDB (persistent, local, no external dependencies)

**Schema**:
```
Collection: supplychain_documents
├── Embeddings: float[384]
├── Metadata:
│   ├── document_id: str
│   ├── filename: str
│   ├── page_number: int
│   ├── chunk_index: int
│   ├── section: str (optional)
│   └── content_hash: str
└── Document: str (chunk text)
```

**Operations**:
- Upsert chunks (prevents duplicates)
- Semantic similarity search with metadata filtering
- Collection statistics and inspection
- Document deletion and re-indexing

### 5. Retrieval Layer (`src/retrieval/`)

**Responsibility**: Find relevant chunks for a user query.

**Three Retrieval Modes**:

#### Semantic Search
- Query → Embedding → Vector similarity (cosine)
- Captures conceptual similarity
- May miss exact keyword matches

#### BM25 Keyword Search
- Tokenizes query and documents
- Scores using BM25 (TF-IDF variant)
- Strong on exact terms, numbers, acronyms

#### Hybrid Search (RRF)
```
RRF(d) = Σ 1 / (k + rank_i(d))
```
Where `k=60` (standard), `rank_i(d)` is document rank in system i.

**Reranking** (Optional):
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Re-scores top-K candidates with query-chunk pair
- More accurate but slower (~10-50ms per query)

### 6. Context Construction (`src/generation/context_builder.py`)

**Responsibility**: Assemble retrieved chunks into LLM-ready context.

**Strategies**:
- Deduplication (cosine similarity > 0.9)
- Score-based prioritization
- Token budget enforcement (max 4096 tokens)
- Citation metadata injection

### 7. Generation Layer (`src/generation/`)

**Responsibility**: Produce grounded answers from context.

**Backends**:
1. **Gemini API** (default): `gemini-1.5-flash` - fast, free tier available
2. **Ollama** (local): `llama3.2:3b` - privacy, no API key
3. **Extractive** (fallback): Returns top passages directly

**Prompting Strategy**:
- System prompt enforces grounding and citation
- User template injects context + question
- Explicit "insufficient evidence" handling

### 8. Citation Validation (`src/generation/citation_validator.py`)

**Responsibility**: Verify answer citations trace to retrieved context.

**Checks**:
- Cited document exists in vector store
- Cited page number is valid
- Citation text matches retrieved chunk
- No hallucinated references

### 9. Evaluation Framework (`src/evaluation/`)

**Responsibility**: Measure RAG pipeline quality.

**Retrieval Metrics**:
- Precision@K, Recall@K
- Mean Reciprocal Rank (MRR)
- Hit Rate@K
- nDCG@K

**Generation Metrics**:
- Faithfulness (answer grounded in context)
- Answer Relevance
- Context Relevance
- Citation Correctness
- Answer Completeness

**Comparison Strategies**:
- Semantic only
- BM25 only
- Hybrid (RRF)
- Hybrid + Reranking

## Data Flow

```
User Question
     │
     ▼
┌──────────────────────────────────────────┐
│         Query Processing                  │
│  - Embedding generation                   │
│  - BM25 tokenization                      │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│         Hybrid Retrieval                  │
│  - Semantic search (top-10)               │
│  - BM25 search (top-10)                   │
│  - RRF fusion (top-10)                    │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│         Reranking (Optional)              │
│  - Cross-encoder scoring                  │
│  - Top-5 selection                        │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│         Context Construction              │
│  - Deduplication                          │
│  - Token budgeting                        │
│  - Citation formatting                    │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│         LLM Generation                    │
│  - Grounded prompting                     │
│  - Citation enforcement                   │
│  - Insufficient evidence handling         │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│         Citation Validation               │
│  - Source verification                    │
│  - Grounding check                        │
└──────────────────┬───────────────────────┘
                   │
                   ▼
            Final Answer
```

## Configuration Management

All settings in `config.yaml` with environment variable overrides (`.env`):

- **Hierarchical**: Nested config classes (App, Ingestion, Processing, etc.)
- **Type-safe**: Pydantic validation
- **Runtime reloadable**: `reload_settings()`
- **Testable**: `set_settings()` for test overrides

## Security Considerations

- **Input validation**: File type, size, MIME type checks
- **Path traversal prevention**: Sanitized filenames
- **Prompt injection defense**: User content never treated as instructions
- **No code execution**: Documents are data only
- **Secrets management**: API keys via environment variables only
- **Rate limiting**: Configurable request limits

## Deployment Options

### Development
```bash
python -m streamlit run app/Home.py
```

### Production (FastAPI + Streamlit)
```bash
# Terminal 1: API Server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Terminal 2: UI
streamlit run app/Home.py
```

### Docker (Future)
```dockerfile
FROM python:3.12-slim
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "app/Home.py"]
```

## Scalability Notes

| Component | Current Limit | Scaling Path |
|-----------|---------------|--------------|
| Document count | ~10,000 | ChromaDB → PGVector/Weaviate |
| Chunk count | ~100,000 | Sharding, distributed vector DB |
| Query latency | ~500ms | Caching, async retrieval, smaller models |
| Concurrent users | ~10 | API server + load balancer |

## Technology Decisions

| Decision | Rationale |
|----------|-----------|
| ChromaDB over FAISS | Built-in persistence, metadata filtering, easier ops |
| all-MiniLM-L6-v2 | Best size/quality/speed tradeoff for CPU |
| RRF over weighted fusion | Parameter-free, robust across domains |
| Cross-encoder reranker | Significant quality boost for small top-K |
| Gemini over OpenAI | Free tier, good quality, simple API |
| Streamlit for UI | Rapid prototyping, built-in components |
| Pydantic Settings | Type safety, env var support, validation |

## Future Enhancements

1. **Multi-modal**: Image/table extraction from PDFs
2. **Agentic RAG**: Query decomposition, multi-hop reasoning
3. **Fine-tuned embeddings**: Domain-specific supply-chain embeddings
4. **Streaming responses**: Token-by-token output
5. **Multi-tenancy**: Isolated collections per user/team
6. **Advanced evaluation**: A/B testing, human feedback loops