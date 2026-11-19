# Embedding Models in RAG Systems

This document explains the embedding model used in SupplyChain Copilot and the considerations for model selection.

---

## Overview

Embeddings are the foundation of semantic search in RAG. They convert text into dense vectors where semantic similarity corresponds to geometric proximity (cosine similarity).

---

## Model: `sentence-transformers/all-MiniLM-L6-v2`

### Specifications

| Property | Value |
|----------|-------|
| **Architecture** | MiniLM (distilled BERT) |
| **Layers** | 6 (vs 12 in BERT-base) |
| **Hidden Size** | 384 |
| **Attention Heads** | 12 |
| **Parameters** | ~22M |
| **Max Sequence Length** | 512 tokens |
| **Embedding Dimension** | 384 |
| **Model Size** | ~90 MB |
| **License** | Apache 2.0 |

### Training Data
- **Paraphrase datasets**: MRPC, QQP, STS
- **Natural Language Inference**: SNLI, MNLI
- **Semantic Textual Similarity**: STS Benchmark, SICK-R
- **Total**: 1B+ sentence pairs

### Performance Benchmarks

| Benchmark | Score |
|-----------|-------|
| STS Benchmark (Spearman) | 85.3 |
| SICK-R (Spearman) | 82.1 |
| MRPC (F1) | 89.2 |
| QQP (F1) | 87.5 |

---

## Why This Model?

### 1. CPU-Friendly
- 22M parameters → fast inference on CPU
- ~1000 sentences/second on modern CPU
- No GPU required for development

### 2. Good Quality/Size Tradeoff
| Model | Parameters | Dimension | STS Score | Size |
|-------|------------|-----------|-----------|------|
| all-MiniLM-L6-v2 | 22M | 384 | 85.3 | 90 MB |
| all-MiniLM-L12-v2 | 33M | 384 | 87.1 | 120 MB |
| all-mpnet-base-v2 | 110M | 768 | 89.3 | 420 MB |
| all-roberta-large-v1 | 355M | 1024 | 90.2 | 1.3 GB |

**Sweet spot**: MiniLM-L6-v2 offers 95% of mpnet quality at 20% of the size.

### 3. Domain Adaptability
- General-purpose training covers technical vocabulary
- Supply-chain terms ("safety stock", "reorder point", "lead time") well-represented
- Can be fine-tuned on domain data if needed

### 4. Production Ready
- Apache 2.0 license (commercial friendly)
- Stable API, well-maintained
- Wide community adoption

---

## Embedding Process

### 1. Tokenization
```
Text → WordPiece tokens → [CLS] tokens [SEP]
         │
         └─ Truncate to 512 tokens
```

### 2. Model Forward Pass
```
Tokens → Embedding Layer → 6 Transformer Layers → Pooling → 384-dim vector
```

### 3. Pooling Strategy (Mean Pooling)
```python
# Mean of token embeddings (excluding [CLS], [SEP])
embedding = mean(token_embeddings[1:-1], axis=0)
```

### 4. Normalization (L2)
```python
embedding = embedding / ||embedding||_2
# Now: cosine_similarity = dot_product
```

---

## Batch Processing

### Configuration
```yaml
embeddings:
  batch_size: 32        # Optimal for CPU memory
  normalize_embeddings: true
  device: "cpu"         # or "cuda", "mps"
```

### Performance
| Batch Size | Throughput (sentences/sec) | Memory |
|------------|---------------------------|--------|
| 1 | ~200 | Low |
| 8 | ~600 | Low |
| 32 | ~1000 | Medium |
| 64 | ~1100 | High |

### Implementation
```python
def encode(self, texts, batch_size=32):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        embeddings = self.model.encode(batch, 
                                       batch_size=batch_size,
                                       normalize_embeddings=True)
        all_embeddings.append(embeddings)
    return np.vstack(all_embeddings)
```

---

## Caching Strategy

### Why Cache?
- Avoid recomputing embeddings for same text
- Significant speedup for repeated queries
- Persistent across sessions

### Cache Key
```python
cache_key = sha256(f"{model_name}:{text}").hexdigest()
```

### Storage
- **In-memory**: Dict for current session
- **Disk**: Pickle file (`embedding_cache.pkl`)
- **Invalidation**: Model change → new cache

### Cache Effectiveness
| Scenario | Cache Hit Rate |
|----------|----------------|
| Repeated questions | 80-90% |
| Similar documents | 40-60% |
| New queries | 0% |

---

## Embedding Quality Validation

### Dimension Check
```python
assert embedding.shape == (384,)
```

### Value Check
```python
assert not np.any(np.isnan(embedding))
assert not np.any(np.isinf(embedding))
```

### Norm Check (if normalized)
```python
assert abs(np.linalg.norm(embedding) - 1.0) < 1e-5
```

### Similarity Sanity Checks
```python
# Identical texts → similarity ≈ 1.0
sim(text, text) ≈ 1.0

# Related texts → high similarity
sim("safety stock", "buffer inventory") > 0.7

# Unrelated texts → low similarity
sim("safety stock", "shipping label") < 0.3
```

---

## Alternative Models

### For Different Requirements

| Requirement | Recommended Model |
|-------------|-------------------|
| Higher quality, GPU available | `all-mpnet-base-v2` (768-dim) |
| Multilingual | `paraphrase-multilingual-MiniLM-L12-v2` |
| Code/Technical | `sentence-transformers/all-MiniLM-L6-v2` (fine-tuned) |
| Maximum speed | `sentence-transformers/all-MiniLM-L6-v2` (quantized) |
| Maximum quality | `all-roberta-large-v1` (1024-dim) |

### Fine-Tuning for Domain
```python
from sentence_transformers import SentenceTransformer, InputExample, losses

# Prepare domain-specific pairs
train_examples = [
    InputExample(texts=["safety stock formula", "1.5 * daily_usage * lead_time"]),
    InputExample(texts=["reorder point", "demand * lead_time + safety_stock"]),
    # ... more pairs
]

# Fine-tune
model = SentenceTransformer('all-MiniLM-L6-v2')
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
train_loss = losses.MultipleNegativesRankingLoss(model)
model.fit(train_objectives=[(train_dataloader, train_loss)], epochs=1)
```

---

## Quantization for Speed

### ONNX Runtime
```python
from optimum.onnxruntime import ORTModelForFeatureExtraction
model = ORTModelForFeatureExtraction.from_pretrained("all-MiniLM-L6-v2")
```

### INT8 Quantization
- 2-4x speedup on CPU
- <1% quality degradation
- Requires calibration dataset

---

## Embedding Similarity Interpretation

### Cosine Similarity Thresholds

| Similarity | Interpretation |
|------------|----------------|
| > 0.85 | Near duplicate / paraphrase |
| 0.70 - 0.85 | Strongly related |
| 0.50 - 0.70 | Related / same topic |
| 0.30 - 0.50 | Weakly related |
| < 0.30 | Unrelated |

### Retrieval Score Calibration
```python
# Raw cosine similarity → calibrated probability
# Using logistic calibration on validation set
prob = 1 / (1 + exp(-(a * similarity + b)))
```

---

## Common Issues & Solutions

### 1. Out-of-Vocabulary Terms
**Problem**: Technical terms not in tokenizer vocabulary
**Solution**: WordPiece handles subwords; fine-tune on domain data

### 2. Long Document Truncation
**Problem**: Documents > 512 tokens truncated
**Solution**: Chunk documents before embedding (already implemented)

### 3. Embedding Drift
**Problem**: Model updates change embeddings
**Solution**: Pin model version; re-embed on model change

### 4. Cold Start Latency
**Problem**: First embedding slow (model loading)
**Solution**: Warm-up on startup; keep model in memory

---

## Interview Q&A

**Q: Why not use OpenAI embeddings?**
A: Cost, privacy, latency, offline capability. Local MiniLM is free, keeps data on-premise, and has predictable latency.

**Q: How do you handle documents longer than 512 tokens?**
A: Chunk documents into overlapping segments before embedding. Each chunk gets its own embedding with metadata linking back to source.

**Q: What's the difference between bi-encoder and cross-encoder?**
A: Bi-encoder encodes query and doc separately (fast, pre-computable). Cross-encoder encodes [query, doc] together (slow, more accurate). We use bi-encoder for retrieval, cross-encoder for reranking.

**Q: How do you evaluate embedding quality?**
A: Intrinsic (STS benchmarks) and extrinsic (retrieval metrics: P@K, R@K, MRR on domain eval set).

**Q: Can you fine-tune on supply-chain data?**
A: Yes, using contrastive learning on (query, relevant_chunk) pairs from your document collection. Requires labeled data or synthetic generation.

**Q: What about multilingual support?**
A: Use `paraphrase-multilingual-MiniLM-L12-v2` for 50+ languages. Slightly larger (120MB) but same interface.

**Q: How do you handle embedding versioning?**
A: Include model name in cache key and vector store metadata. On model change, re-embed all documents or maintain multiple collections.