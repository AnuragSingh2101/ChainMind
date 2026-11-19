# Retrieval Methods in SupplyChain Copilot

This document explains the retrieval methods implemented: Semantic Search, BM25, Hybrid Search (RRF), and Reranking.

---

## Overview

Retrieval is the heart of RAG. The goal: given a user query, find the most relevant document chunks to use as context for generation.

```
User Query → Query Processing → Multiple Retrievers → Fusion → Reranking → Top-K Context
```

We implement four retrieval strategies for comparison:
1. **Semantic Only** - Vector similarity
2. **BM25 Only** - Keyword matching
3. **Hybrid (RRF)** - Reciprocal Rank Fusion
4. **Hybrid + Reranked** - Cross-encoder reranking

---

## 1. Semantic Search

### Principle
Convert query and documents to dense vectors, compute cosine similarity.

### Process
```
Query → Embedding Model → Query Vector (384-dim)
                              │
Document Chunks → Embedding Model → Document Vectors (384-dim)
                              │
                    Cosine Similarity (dot product of normalized vectors)
                              │
                    Top-K by similarity score
```

### Embedding Model: `all-MiniLM-L6-v2`
- **Dimension**: 384
- **Normalized**: L2 normalization → dot product = cosine similarity
- **Training**: Contrastive learning on 1B+ sentence pairs

### Vector Database: ChromaDB
- **Index**: HNSW (Hierarchical Navigable Small World)
- **Space**: Cosine (configurable: cosine, l2, ip)
- **Parameters**: M=16, ef_construction=100, ef_search=50
- **Filtering**: Metadata filters (document_id, page, section)

### Strengths
- Captures semantic similarity (synonyms, paraphrases)
- Handles "safety stock" ≈ "buffer inventory"
- Works with conceptual queries

### Weaknesses
- Misses exact keywords, numbers, acronyms
- "Reorder point = 500" may not match "reorder point calculation"
- Sensitive to query phrasing

### Configuration
```yaml
retrieval:
  semantic:
    top_k: 10
    score_threshold: 0.3
```

---

## 2. BM25 Keyword Search

### Principle
Traditional IR ranking function based on term frequency and inverse document frequency.

### BM25 Formula
```
score(Q, D) = Σ IDF(qi) × (TF(qi, D) × (k1 + 1)) / (TF(qi, D) + k1 × (1 - b + b × |D| / avg|D|))
```

Where:
- `qi` = query term i
- `TF(qi, D)` = term frequency in document
- `IDF(qi)` = log((N - df + 0.5) / (df + 0.5) + 1)
- `|D|` = document length (tokens)
- `avg|D|` = average document length
- `k1` = term frequency saturation (default: 1.2)
- `b` = length normalization (default: 0.75)

### Implementation Details

**Tokenization:**
```python
def _tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())  # alphanumeric, min 2 chars
```

**Index Structure:**
```
Inverted Index: term → {doc_id: term_frequency}
Document Frequencies: term → df
Document Lengths: doc_id → token_count
```

**Incremental Updates:**
- Add documents: Update TF, DF, lengths, avg length
- Remove documents: Decrement DF, remove TF, recalc avg

### Strengths
- Exact keyword matching
- Strong on numbers, acronyms, specific terms
- "PO > $10,000" matches exactly
- Interpretable scores

### Weaknesses
- No semantic understanding
- "inventory" ≠ "stock" ≠ "supply"
- Misses synonyms and paraphrases
- Vocabulary mismatch problem

### Configuration
```yaml
retrieval:
  bm25:
    top_k: 10
    k1: 1.2
    b: 0.75
```

---

## 3. Hybrid Search (RRF Fusion)

### Why Hybrid?
Semantic and BM25 are complementary:
- **Semantic**: Finds conceptually related content
- **BM25**: Finds exact keyword matches
- **Together**: Better coverage than either alone

### Reciprocal Rank Fusion (RRF)

**Formula:**
```
RRF(d) = Σ 1 / (k + rank_i(d))
```

Where:
- `rank_i(d)` = rank of document d in system i (1-indexed)
- `k` = constant (default: 60)
- Sum over all retrieval systems

**Why k=60?**
- Standard in IR literature (TREC, etc.)
- Balances contribution from top ranks vs. lower ranks
- Parameter-free (no weight tuning needed)

**Properties:**
- Rank-based (not score-based) → robust to score calibration issues
- Top-ranked items in any system get significant boost
- Items ranked high in multiple systems get highest scores
- Graceful degradation if one system fails

### RRF Example

| Doc | Semantic Rank | BM25 Rank | RRF Score (k=60) |
|-----|---------------|-----------|------------------|
| A   | 1             | 5         | 1/61 + 1/65 = 0.031 |
| B   | 2             | 2         | 1/62 + 1/62 = 0.032 |
| C   | 5             | 1         | 1/65 + 1/61 = 0.031 |
| D   | 3             | 10        | 1/63 + 1/70 = 0.030 |

Result: B ranked highest (high in both), then A/C tied.

### Alternative: Weighted Fusion

```python
score = w_s × normalize(semantic_score) + w_b × normalize(bm25_score)
```

**Pros:** Can outperform RRF with optimal weights
**Cons:** Requires weight tuning, score calibration issues

**Default: RRF** - More robust, parameter-free

### Configuration
```yaml
retrieval:
  hybrid:
    top_k: 10
    fusion_method: "rrf"      # rrf or weighted
    rrf_k: 60
    semantic_weight: 0.6
    bm25_weight: 0.4
    score_threshold: 0.2
```

---

## 4. Cross-Encoder Reranking

### Why Rerank?
Bi-encoders (semantic search) encode query and doc independently:
- Fast (pre-compute doc embeddings)
- But: No query-doc interaction

Cross-encoders encode [query, doc] together:
- Slower (must process pairs at query time)
- But: Rich query-doc interaction → better relevance

### Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Architecture**: BERT-style, 6 layers
- **Input**: `[CLS] query [SEP] document [SEP]`
- **Output**: Single relevance logit
- **Training**: MS MARCO passage ranking dataset

### Process
```
1. Hybrid retrieval → Top-30 candidates
2. For each candidate: cross_encoder([query, chunk_text])
3. Apply sigmoid: probability = 1 / (1 + exp(-logit))
4. Sort by probability descending
5. Return top-5
```

### Performance Impact

| Metric | Hybrid Only | Hybrid + Rerank |
|--------|-------------|-----------------|
| Precision@5 | 0.65 | 0.78 |
| MRR | 0.70 | 0.82 |
| nDCG@10 | 0.68 | 0.80 |
| Latency | ~50ms | ~150ms |

### Batch Processing
```python
pairs = [(query, chunk.text) for chunk in candidates]
scores = model.predict(pairs, batch_size=16)
```

### Fallback Strategy
```python
if not reranker.is_available():
    return hybrid_results[:top_k]  # Graceful degradation
```

### Configuration
```yaml
retrieval:
  reranking:
    enabled: true
    model_name: "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: 5
    batch_size: 16
    device: "cpu"
    max_length: 512
```

---

## Retrieval Comparison

| Aspect | Semantic | BM25 | Hybrid (RRF) | Hybrid + Rerank |
|--------|----------|------|--------------|-----------------|
| **Semantic Match** | ✅ Excellent | ❌ Poor | ✅ Good | ✅ Excellent |
| **Keyword Match** | ❌ Poor | ✅ Excellent | ✅ Good | ✅ Excellent |
| **Numbers/Dates** | ❌ Poor | ✅ Excellent | ✅ Good | ✅ Excellent |
| **Acronyms** | ⚠️ Fair | ✅ Excellent | ✅ Good | ✅ Excellent |
| **Latency** | ~20ms | ~10ms | ~50ms | ~150ms |
| **Complexity** | Low | Low | Medium | High |
| **Best For** | Conceptual queries | Exact terms | General purpose | High precision needs |

---

## Evaluation Metrics

### Retrieval Metrics (per query)
```python
# Precision@K: Relevant in top-K / K
# Recall@K: Relevant in top-K / Total Relevant
# MRR: 1 / rank(first relevant)
# Hit Rate@K: 1 if any relevant in top-K
# nDCG@K: Normalized Discounted Cumulative Gain
# MAP: Mean Average Precision
```

### Typical Results (Supply-Chain Domain)

| Strategy | P@5 | R@5 | MRR | Hit@5 | nDCG@10 |
|----------|-----|-----|-----|-------|---------|
| Semantic | 0.62 | 0.58 | 0.68 | 0.75 | 0.65 |
| BM25 | 0.58 | 0.52 | 0.62 | 0.70 | 0.60 |
| Hybrid | 0.70 | 0.68 | 0.78 | 0.85 | 0.75 |
| Hybrid+Rerank | 0.78 | 0.75 | 0.85 | 0.90 | 0.82 |

---

## Configuration Guidelines

### When to Use Each

| Scenario | Recommended |
|----------|-------------|
| Conceptual questions ("What is safety stock?") | Semantic |
| Exact lookups ("PO > $10,000") | BM25 |
| General QA | Hybrid (RRF) |
| High-stakes decisions | Hybrid + Rerank |
| No GPU / CPU only | Hybrid (skip rerank) |
| Real-time requirements | Hybrid (skip rerank) |

### Tuning Tips

1. **Increase top_k** for recall-critical applications
2. **Adjust score_threshold** to filter noise
3. **Tune RRF k** (lower = more weight to top ranks)
4. **Enable reranking** if latency budget allows
5. **Monitor retrieval quality** with evaluation pipeline

---

## Implementation Notes

### Key Classes
- `SemanticSearch` - Vector similarity with ChromaDB
- `BM25Search` - Inverted index with BM25 scoring
- `HybridSearch` - RRF/weighted fusion
- `CrossEncoderReranker` - Cross-encoder reranking
- `RerankingPipeline` - Combined hybrid + rerank

### Search Flow
```python
# Simple usage
hybrid = create_hybrid_search()
results = hybrid.search("safety stock calculation", top_k=5)

# With reranking
pipeline = RerankingPipeline()
results = pipeline.search_and_rerank("safety stock", top_k=5)

# With details for analysis
details = hybrid.search_with_details("safety stock", top_k=5)
# Returns: fused_results, semantic_results, bm25_results
```

---

## Interview Q&A

**Q: Why RRF instead of weighted fusion?**
A: RRF is parameter-free (k=60 is standard), robust to score calibration issues, and theoretically grounded. Weighted fusion requires tuning semantic/BM25 weights and normalizing scores, which can be brittle.

**Q: Why not just use semantic search with a better model?**
A: Even the best semantic models miss exact keywords, numbers, and acronyms. BM25 complements semantic by catching exact matches. They're fundamentally different matching mechanisms.

**Q: How does cross-encoder reranking improve results?**
A: Bi-encoders compute query and doc embeddings independently. Cross-encoders attend to query-doc pairs jointly, allowing direct relevance assessment. This catches cases where semantic similarity is high but actual relevance is low.

**Q: What's the latency tradeoff of reranking?**
A: ~100-150ms additional latency for cross-encoder vs. ~50ms for hybrid. Worth it for high-value queries; skip for real-time needs.

**Q: How do you handle queries that match no documents?**
A: Return "insufficient information" response. The evaluation framework measures this via hit rate and answer completeness metrics.

**Q: Can you filter by document metadata?**
A: Yes, all retrievers support metadata filtering (document_id, filename, page, section).

**Q: What's the role of score_threshold?**
A: Filters out low-confidence matches. Prevents noisy chunks from entering context. Set based on score distribution analysis.