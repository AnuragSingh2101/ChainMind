# RAG Pipeline Deep Dive

This document provides a comprehensive explanation of the Retrieval-Augmented Generation (RAG) pipeline implemented in SupplyChain Copilot, suitable for understanding and defending in AI/ML engineering interviews.

## Overview

The RAG pipeline consists of the following stages:

```
Document Ingestion → Text Processing → Embedding → Vector Storage → 
Query Processing → Hybrid Retrieval → Reranking → Context Construction → 
LLM Generation → Citation Validation → Final Answer
```

Each stage is designed to be modular, testable, and replaceable.

---

## Stage 1: Document Ingestion

### Purpose
Extract text and metadata from various document formats while preserving structural information needed for citations.

### Implementation Details

**Supported Formats:**
- **PDF** (PyMuPDF): Page-level text extraction with page numbers, image detection, document metadata
- **DOCX** (python-docx): Heading-based sections, table extraction, core properties
- **TXT/MD/CSV**: Encoding detection, Markdown heading parsing, CSV structure preservation

**Key Features:**
- Content hashing (SHA256) for duplicate detection
- Document registry with JSON persistence
- Configurable size limits and file type validation
- Batch directory ingestion

**Citation-Relevant Metadata Preserved:**
- Document ID and filename
- Page numbers (for PDF)
- Section headings and levels
- Character offsets

---

## Stage 2: Text Processing & Chunking

### Purpose
Clean extracted text and split into semantically meaningful chunks suitable for embedding and retrieval.

### Text Cleaning Operations
1. **Encoding fixes**: Smart quotes, dashes, ellipsis, bullets, special characters
2. **Unicode normalization**: NFC form
3. **Header/footer removal**: Frequency-based detection across pages
4. **Page number removal**: Standalone numeric lines
5. **Whitespace normalization**: Tab→space, collapse multiple spaces
6. **Extra newline removal**: Max 2 consecutive newlines

### Chunking Strategies

#### Fixed-Size Chunking
- Uniform character windows with overlap
- Simple but may split sentences/concepts
- Good baseline, predictable chunk sizes

#### Recursive Chunking (Default)
```
Separators (in order): \n\n → \n → . → ? → ! → ; → , → space → char
```
- Respects document hierarchy
- Tries larger semantic units first
- Falls back to smaller units for long sections
- Better semantic coherence

#### Sentence-Based Chunking
- Regex-based sentence boundary detection
- Groups sentences into target-size chunks
- Preserves sentence boundaries
- Good for narrative text

### Chunk Metadata
Each chunk preserves:
- `chunk_id`: Unique identifier (doc_id + index + content hash)
- `document_id`, `filename`: Source tracking
- `page_number`, `section`, `section_level`: Citation info
- `char_start`, `char_end`, `chunk_index`: Position info
- `content_hash`: Deduplication
- `overlap_prev`, `overlap_next`: Overlap tracking

### Why Chunk Size & Overlap Matter

| Parameter | Small Value | Large Value |
|-----------|-------------|-------------|
| **Chunk Size** | More chunks, finer granularity, higher recall | Fewer chunks, more context, better precision |
| **Overlap** | Better continuity, more redundancy | Less redundancy, risk of context loss |

**Default: 512 chars, 50 overlap** - Balanced for supply-chain documents with technical terms.

---

## Stage 3: Embedding Generation

### Model: `sentence-transformers/all-MiniLM-L6-v2`

**Specifications:**
- Architecture: MiniLM (distilled BERT)
- Parameters: 22M
- Embedding dimension: 384
- Max sequence length: 512 tokens
- Training: 1B+ sentence pairs (paraphrase, STS, NLI)

### Why This Model?
| Criterion | Assessment |
|-----------|------------|
| Size | ~90 MB - fits in CPU memory |
| Speed | ~1000 sentences/sec on CPU |
| Quality | Strong on semantic similarity benchmarks |
| Domain | General purpose, works for technical docs |
| Licensing | Apache 2.0 - commercial friendly |

### Embedding Process
1. **Batch encoding**: Configurable batch size (default 32)
2. **L2 normalization**: For cosine similarity
3. **Caching**: In-memory + disk (SHA256 of model:text)
4. **Dimension validation**: Ensures 384-dim output

### Embedding Properties
- **Semantic similarity**: Cosine similarity ≈ semantic relatedness
- **Dense representation**: 384 floats capture meaning
- **Normalized**: Dot product = cosine similarity
- **Reproducible**: Fixed model, deterministic output

---

## Stage 4: Vector Database (ChromaDB)

### Why ChromaDB?
| Feature | Benefit |
|---------|---------|
| Persistent | No separate server needed |
| Metadata filtering | Filter by document, page, section |
| HNSW index | Fast approximate nearest neighbor |
| Python-native | Easy integration |
| No external deps | Simpler deployment |

### Schema
```
Collection: supplychain_documents
├── Embeddings: float[384] (HNSW, cosine)
├── Metadata:
│   ├── document_id: str
│   ├── filename: str
│   ├── page_number: str
│   ├── section: str
│   ├── chunk_index: str
│   └── content_hash: str
└── Document: str (chunk text)
```

### Operations
- **Upsert**: Prevents duplicates via chunk_id
- **Query**: Vector similarity + metadata filter
- **Delete**: By document_id or chunk_ids
- **Stats**: Count, unique documents, dimensions

---

## Stage 5: Hybrid Retrieval

### Three Retrieval Modes

#### 1. Semantic Search (Vector Similarity)
```
Query → Embedding → Cosine Similarity → Top-K
```
- Captures conceptual similarity
- Handles synonyms, paraphrases
- May miss exact keywords, numbers, acronyms

#### 2. BM25 Keyword Search
```
Query → Tokenization → BM25 Score → Top-K
```
- TF-IDF variant with length normalization
- Strong on exact terms, numbers, acronyms
- Formula: `IDF × (TF × (k1+1)) / (TF + k1×(1-b+b×|D|/avg|D|))`
- Default: `k1=1.2, b=0.75`

#### 3. Hybrid Search (RRF Fusion)
```
RRF(d) = Σ 1/(k + rank_i(d))  where k=60
```
**Why RRF?**
- Parameter-free (no weight tuning)
- Theoretically grounded
- Robust across query types
- Standard in IR literature (TREC, etc.)

**Alternative: Weighted Fusion**
```
Score = w_s × norm(semantic) + w_b × norm(bm25)
```
- Requires weight tuning
- Can outperform with optimal weights

### Retrieval Parameters
- **Top-K**: 10 (retrieve more for reranking)
- **Score threshold**: 0.2 (filter noise)
- **Metadata filter**: Document, page, section

---

## Stage 6: Reranking

### Cross-Encoder Model
- **Model**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Architecture**: BERT-style, takes [query, doc] pair
- **Output**: Relevance logit → sigmoid → probability

### Why Rerank?
| Metric | Without Rerank | With Rerank |
|--------|----------------|-------------|
| Precision@5 | ~0.65 | ~0.80 |
| MRR | ~0.70 | ~0.85 |
| Latency | ~50ms | ~150ms |

### Process
1. Retrieve top-30 candidates (hybrid)
2. Score each [query, chunk] pair with cross-encoder
3. Sort by cross-encoder score
4. Return top-5

### Fallback
If cross-encoder unavailable (model not loaded, GPU OOM):
- Graceful degradation to hybrid scores
- No-op reranker preserves interface

---

## Stage 7: Context Construction

### Purpose
Build optimal LLM context from retrieved chunks within token budget.

### Process
1. **Deduplication**: Jaccard similarity > 0.9 → remove near-duplicates
2. **Prioritization**: Sort by relevance score (descending)
3. **Token budgeting**: Fit within max_context_length (default 4096)
4. **Citation injection**: Format citations per chunk
5. **Metadata inclusion**: Page, section info in citation

### Context Format
```
[Source 1: inventory.txt, Page 5, Section: Calculations]
Safety stock is calculated as 1.5 * average daily usage * lead time in days.

[Source 2: inventory.txt, Page 6, Section: Reorder Points]
Reorder point = (Average daily usage * Lead time) + Safety stock.
```

### Deduplication
- Word-level Jaccard similarity
- Threshold: 0.9 (configurable)
- Keeps highest-scored duplicate

### Token Estimation
- Rough: 1 token ≈ 4 characters
- Conservative budget to leave room for prompt + response

---

## Stage 8: LLM Generation

### Backends

#### 1. Gemini API (Default)
- **Model**: `gemini-1.5-flash`
- **Cost**: Free tier available
- **Latency**: ~1-2s
- **Quality**: Strong instruction following

#### 2. Ollama (Local)
- **Model**: `llama3.2:3b` (quantized)
- **Cost**: Free (local compute)
- **Privacy**: No data leaves machine
- **Requirement**: Ollama server running

#### 3. Extractive Fallback (No LLM)
- Returns top retrieved passages directly
- Zero configuration
- Lower fluency but grounded

### System Prompt (Key Elements)
```
1. Answer ONLY from supplied context
2. EVERY factual claim needs citation
3. If insufficient context → say so explicitly
4. NEVER invent document contents, figures, citations
5. Format: Answer: [...] Sources: [...]
```

### Few-Shot Examples
5 supply-chain examples showing:
- Direct factual answers with citations
- "Insufficient information" responses
- Proper citation format

---

## Stage 9: Citation Validation

### Purpose
Verify that generated citations are grounded in retrieved context.

### Validation Checks
1. **Document exists**: Cited filename in retrieved sources
2. **Page exists**: Cited page number matches chunk metadata
3. **Context match**: Citation text supported by chunk content
2. **No hallucination**: No invented citations

### Citation Parsing
```
Regex: \[Document:\s*([^,\]]+)(?:,\s*Page:\s*(\d+))?(?:,\s*Section:\s*([^\]]+))?\]
```

### Scoring
- **Coverage**: Fraction of sentences with citations
- **Groundedness**: Average relevance of cited chunks
- **Correctness**: Valid citations / total citations

---

## Stage 10: Evaluation Framework

### Retrieval Metrics
| Metric | Formula | What It Measures |
|--------|---------|------------------|
| Precision@K | Relevant@K / K | Precision of top-K |
| Recall@K | Relevant@K / Total Relevant | Coverage of relevant |
| MRR | 1/rank(first relevant) | Ranking quality |
| Hit Rate@K | 1 if any relevant in top-K | Any relevant found |
| nDCG@K | DCG/IDCG | Graded relevance ranking |
| MAP | Mean AP across queries | Overall ranking |

### Generation Metrics
| Metric | Description |
|--------|-------------|
| Faithfulness | Answer claims supported by context |
| Answer Relevance | Answer addresses the question |
| Context Relevance | Retrieved context relevant to query |
| Citation Correctness | Citations valid and grounded |
| Answer Completeness | Covers expected information |

### Comparison Strategies
1. Semantic only
2. BM25 only
3. Hybrid (RRF)
4. Hybrid + Reranked

---

## Data Flow Summary

```
User Question
      │
      ▼
┌─────────────────────────────────────┐
│        Query Embedding              │
│  (all-MiniLM-L6-v2, 384-dim)        │
└─────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────┐
│        Hybrid Retrieval             │
│  Semantic (cosine) + BM25 → RRF     │
│  Top-30 candidates                  │
└─────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────┐
│        Cross-Encoder Rerank         │
│  [Query, Chunk] pairs → scores      │
│  Top-5 selected                     │
└─────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────┐
│        Context Construction         │
│  Dedupe → Budget → Format → Cite    │
└─────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────┐
│        LLM Generation               │
│  Prompt + Context → Answer          │
│  Citations enforced                 │
└─────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────┐
│        Citation Validation          │
│  Parse → Verify → Score             │
└─────────────────────────────────────┘
      │
      ▼
Final Answer with Citations
```

---

## Design Decisions Summary

| Decision | Rationale |
|----------|-----------|
| ChromaDB over FAISS | Built-in persistence, metadata filtering |
| all-MiniLM-L6-v2 | Best size/quality/speed for CPU |
| Recursive chunking | Better semantic boundaries |
| RRF (k=60) | Parameter-free, robust |
| Cross-encoder rerank | Significant quality boost |
| Gemini default | Free tier, good quality |
| Extractive fallback | Works without any LLM |
| Pydantic Settings | Type-safe, env var support |

---

## Interview Talking Points

1. **Why RAG over fine-tuning?**
   - No training needed, interpretable, citable, updatable

2. **How do you handle hallucination?**
   - Strict system prompt, citation enforcement, validation, "insufficient info" handling

3. **Why hybrid search?**
   - Semantic misses keywords; BM25 misses concepts; together they're complementary

4. **Why rerank?**
   - Cross-encoder sees query+doc together; bi-encoder only sees separate embeddings

5. **Chunk size tradeoffs?**
   - Small: precise but fragmented; Large: contextual but noisy; 512 is sweet spot

6. **How do you evaluate?**
   - Retrieval: P@K, R@K, MRR, nDCG; Generation: Faithfulness, Relevance, Citations

7. **Security considerations?**
   - Input validation, rate limiting, path traversal prevention, prompt injection defense