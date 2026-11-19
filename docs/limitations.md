# Limitations & Known Issues

This document honestly describes the limitations, known issues, and areas for improvement in SupplyChain Copilot.

---

## Core RAG Limitations

### 1. Hallucination Not Eliminated
**Reality**: RAG reduces but doesn't eliminate hallucination.
- Model may infer beyond context
- Citation validation catches document-level issues, not claim-level
- "Insufficient context" detection has false positives/negatives

**Mitigation**: Strict system prompt, citation enforcement, confidence scoring, extractive fallback

### 2. Retrieval ≠ Relevance
**Reality**: High similarity score ≠ actual relevance to question
- Semantic similarity captures topical relatedness, not answerability
- BM25 catches keywords but misses context
- Reranking helps but isn't perfect

**Mitigation**: Hybrid search, cross-encoder reranking, score thresholds, evaluation monitoring

### 3. Chunking Loses Context
**Reality**: Splitting documents breaks cross-chunk relationships
- Tables split across chunks
- Multi-page procedures fragmented
- References to "Figure 3" or "Section 4.2" may be in different chunk

**Mitigation**: Overlap, recursive chunking preserves structure, section metadata, windowed context

### 4. Embedding Model Limitations
**Reality**: `all-MiniLM-L6-v2` has known weaknesses
- 512 token limit → truncation for long chunks
- Training data cutoff → may miss recent terminology
- General domain → supply-chain jargon may be suboptimal
- No multilingual support

**Mitigation**: Chunking, domain fine-tuning, model upgrade path

---

## Functional Limitations

### 1. No Multi-Hop Reasoning
**Limitation**: Single retrieval pass
- Cannot decompose complex questions
- Cannot chain facts across documents
- "Compare X and Y" requires both in same retrieval

**Future**: Agentic RAG with query decomposition

### 2. No Structured Data Querying
**Limitation**: Text-only retrieval
- Cannot query CSV/Excel as tables
- No SQL-like filtering ("POs > $10,000 in Q1")
- Numbers treated as text tokens

**Future**: Text-to-SQL, table-aware embeddings

### 3. No Temporal Reasoning
**Limitation**: No understanding of time
- "Current policy" vs "2023 policy" not distinguished
- No versioning of document changes
- Date extraction not implemented

**Future**: Temporal metadata, version tracking

### 4. Single-User Architecture
**Limitation**: No multi-tenancy
- Single document registry
- No user isolation
- No authentication/authorization

**Future**: User management, per-user collections, RBAC

### 5. Limited Document Formats
**Supported**: PDF, DOCX, TXT, MD, CSV
**Not Supported**: 
- Excel (.xlsx) - limited CSV support
- PowerPoint (.pptx)
- Images (OCR placeholder only)
- Emails, HTML, XML
- Scanned PDFs (OCR not implemented)

### 6. No Real-Time Updates
**Limitation**: Batch ingestion only
- No file watcher / auto-reindex
- No incremental embedding updates
- Manual re-index required

---

## Technical Limitations

### 1. Scalability Ceiling
| Component | Current Limit | Bottleneck |
|-----------|---------------|------------|
| Documents | ~10,000 | ChromaDB single collection |
| Chunks | ~100,000 | HNSW memory |
| Query latency | ~500ms | Cross-encoder reranking |
| Concurrent users | ~10 | Streamlit single-threaded |

**Scaling Path**: Distributed vector DB (Weaviate, Pinecone), async API, caching

### 2. Memory Usage
- Embedding model: ~500MB RAM (PyTorch + model)
- ChromaDB: Scales with chunks (~1GB per 100K chunks)
- Cross-encoder: ~300MB additional when loaded

**Total**: ~2-3GB for production workload

### 3. GPU Utilization
- Embeddings: CPU by default (configurable to CUDA)
- Cross-encoder: CPU by default (configurable)
- No batch GPU optimization

### 4. Python 3.13 Compatibility
**Issue**: Some dependencies not yet compatible
- `sentence-transformers`, `chromadb` may have issues
- Recommended: Python 3.11 or 3.12

---

## Quality Limitations

### 1. Citation Quality
- Page numbers only for PDF (not DOCX/TXT)
- Section detection heuristic (heading styles)
- No character-level grounding
- Citation format fixed (not configurable)

### 2. Answer Quality Variance
- Depends heavily on retrieval quality
- Extractive mode low fluency
- Gemini: good but not perfect instruction following
- Ollama: quality varies by model size

### 3. Evaluation Metrics Approximations
- Faithfulness: Citation-based proxy (not claim-level)
- Answer relevance: Keyword overlap (not semantic)
- Completeness: Expected answer required (often unavailable)

---

## Operational Limitations

### 1. No Production Hardening
- No authentication
- No request validation middleware
- No structured logging for SIEM
- No metrics endpoint (Prometheus)
- No distributed tracing

### 2. Limited Monitoring
- Basic logging only
- No alerting on error rates
- No latency percentiles
- No usage analytics

### 3. Deployment Constraints
- Streamlit single-process
- No Docker image provided
- No Kubernetes manifests
- No CI/CD pipeline

### 4. Backup/Recovery
- Manual vector store backup
- No point-in-time recovery
- No cross-region replication

---

## Known Bugs / Issues

### 1. BM25 Index Rebuild
**Issue**: BM25 index not persisted, rebuilds on every startup
**Impact**: Slow startup with large collections
**Fix**: Persist inverted index to disk

### 2. Reranker Model Loading
**Issue**: Cross-encoder loads on first use (lazy), causes latency spike
**Impact**: First query after startup slow
**Fix**: Warm-up on startup, background loading

### 3. Embedding Cache Invalidation
**Issue**: Cache key includes model name but not version
**Impact**: Model update doesn't invalidate cache
**Fix**: Include model hash in cache key

### 4. CSV Chunking
**Issue**: Large CSVs create many small chunks (50 rows each)
**Impact**: Retrieval noise, citation fragmentation
**Fix**: Configurable row grouping, semantic chunking

### 5. Markdown Heading Detection
**Issue**: Only `# ## ###` detected, not `---` or `===` underlines
**Impact**: Some MD structure missed
**Fix**: Extended heading patterns

### 6. Streamlit Session State
**Issue**: Components reinitialized on every interaction
**Impact**: Rebuilds vector store connections, BM25 index
**Fix**: `@st.cache_resource` for heavy components

---

## Future Work Priority

### High Priority (Next Release)
1. BM25 index persistence
2. Component caching in Streamlit
3. Reranker warm-up
4. Embedding cache versioning
5. Multi-user architecture design

### Medium Priority
1. Agentic query decomposition
2. Table-aware retrieval
3. Document versioning
4. Excel/PPTX support
5. OCR for scanned PDFs
6. Prometheus metrics
7. Docker support

### Long Term
1. Distributed vector database
2. Fine-tuned domain embeddings
3. Multi-modal (images, tables)
4. Real-time ingestion pipeline
4. Advanced evaluation (human feedback loop)
5. A/B testing framework

---

## Honest Assessment

### What Works Well
✅ Document ingestion (multi-format, metadata preservation)
✅ Recursive chunking (semantic boundaries)
✅ Hybrid retrieval (RRF fusion)
✅ Cross-encoder reranking (quality boost)
✅ Citation system (traceable answers)
✅ Evaluation framework (metrics, benchmarking)
✅ Streamlit UI (6 functional pages)
✅ Configuration management (YAML + env)
✅ Security basics (validation, sanitization, rate limiting)

### What Needs Work
⚠️ BM25 index persistence
⚠️ Production deployment (auth, monitoring, scaling)
⚠️ Multi-hop reasoning
⚠️ Structured data querying
⚠️ Temporal/document versioning
⚠️ OCR for scanned docs
⚠️ Python 3.13 compatibility
⚠️ Production hardening

### What We Don't Claim
❌ "Hallucination-proof"
❌ "Production-ready out of box"
❌ "Scales to millions of docs"
❌ "Multi-user SaaS"
❌ "Real-time updates"
❌ "Perfect citations"

---

## Interview Talking Points

**Q: What's the biggest limitation of your RAG system?**
A: Single-hop retrieval. Complex questions requiring synthesis across multiple documents or reasoning steps aren't handled well. This is a fundamental limitation of standard RAG.

**Q: How do you handle the fact that embeddings lose document structure?**
A: We preserve metadata (page, section, chunk_index) and use overlap. But cross-chunk references (tables, figures, "as mentioned above") are a known gap.

**Q: Why not use a larger embedding model?**
A: Tradeoff. all-MiniLM-L6-v2 gives 95% quality at 20% size of mpnet. For CPU-only deployment with 16GB RAM, this is the right call. Fine-tuning would help more than bigger model.

**Q: What would you fix first for production?**
A: 1) Multi-user auth/tenancy 2) BM25 persistence 3) Monitoring/alerting 4) Docker/K8s deployment 5) Automated evaluation in CI/CD

**Q: How do you know your evaluation metrics are meaningful?**
A: We correlate automatic metrics with human judgments on a sample. Faithfulness via citation validation correlates well. But completeness needs reference answers which are expensive to create.

**Q: What's your stance on "RAG eliminates hallucination"?**
A: False. RAG constrains generation to retrieved context but models still hallucinate within that constraint. We mitigate with citations, validation, and "insufficient info" handling—but don't claim elimination.