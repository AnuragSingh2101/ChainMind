# RAG Evaluation Framework

This document describes the evaluation methodology, metrics, and benchmarking approach used in SupplyChain Copilot.

---

## Evaluation Philosophy

Evaluation is not optional—it's how you know your RAG system actually works. We evaluate at two levels:

1. **Retrieval Evaluation**: Are we finding the right chunks?
2. **Generation Evaluation**: Are we generating correct, grounded answers?

---

## Evaluation Dataset

### Structure
```json
{
  "id": "eval_001",
  "question": "What is safety stock?",
  "expected_answer": "Safety stock is calculated as 1.5 * daily usage * lead time",
  "relevant_doc_ids": ["inventory_guide"],
  "relevant_chunk_ids": ["chunk_5", "chunk_6"],
  "relevant_pages": {"inventory_guide": [5, 6]},
  "category": "inventory",
  "difficulty": "easy"
}
```

### Sample Questions (10 Supply-Chain Questions)

| ID | Question | Category | Difficulty |
|----|----------|----------|------------|
| eval_001 | What is safety stock and how is it calculated? | inventory | easy |
| eval_002 | What is the reorder point formula? | inventory | easy |
| eval_003 | Procedures for delayed shipments? | operations | medium |
| eval_004 | Difference between FIFO and FEFO? | inventory | medium |
| eval_005 | Warehouse receiving procedures? | operations | medium |
| eval_006 | Supplier agreement delivery penalties? | procurement | hard |
| eval_007 | Transport requirements for cold chain? | transport | medium |
| eval_008 | Summarize inventory management policy? | inventory | medium |
| eval_009 | Compare two procurement policies? | procurement | hard |
| eval_010 | Which document has delivery escalation? | operations | medium |

### Categories
- **inventory**: Stock management, calculations, policies
- **operations**: Warehouse, shipping, receiving procedures
- **procurement**: Purchasing, supplier management, contracts
- **transport**: Logistics, cold chain, delivery requirements

### Difficulty Levels
- **easy**: Direct fact lookup, single document
- **medium**: Multi-step reasoning, 1-2 documents
- **hard**: Comparison, synthesis, implicit information

---

## Retrieval Metrics

### Definitions

| Metric | Formula | Range | Interpretation |
|--------|---------|-------|----------------|
| **Precision@K** | Relevant@K / K | [0,1] | Fraction of top-K that are relevant |
| **Recall@K** | Relevant@K / Total Relevant | [0,1] | Fraction of all relevant found in top-K |
| **MRR** | 1 / rank(first relevant) | [0,1] | How high is the first relevant result |
| **Hit Rate@K** | 1 if any relevant in top-K else 0 | [0,1] | Did we find at least one relevant? |
| **nDCG@K** | DCG@K / IDCG@K | [0,1] | Ranking quality with graded relevance |
| **MAP** | Mean AP across queries | [0,1] | Overall ranking performance |

### K Values Tested
Default: K ∈ {1, 3, 5, 10}

### Example Calculation

**Query**: "safety stock formula"
**Relevant chunks**: {chunk_5, chunk_6, chunk_12}
**Retrieved**: [chunk_5, chunk_3, chunk_6, chunk_1, chunk_12, ...]

| K | Retrieved@K | Relevant@K | Precision@K | Recall@K | Hit@K |
|---|-------------|------------|-------------|----------|-------|
| 1 | {chunk_5} | {chunk_5} | 1.0 | 0.33 | 1.0 |
| 3 | {chunk_5, chunk_3, chunk_6} | {chunk_5, chunk_6} | 0.67 | 0.67 | 1.0 |
| 5 | {chunk_5, chunk_3, chunk_6, chunk_1, chunk_12} | {chunk_5, chunk_6, chunk_12} | 0.60 | 1.0 | 1.0 |

**MRR**: 1/1 = 1.0 (first relevant at rank 1)

---

## Generation Metrics

### 1. Faithfulness
**Definition**: Are all factual claims in the answer supported by the retrieved context?

**Measurement**:
- Parse answer into claims
- Check each claim against source chunks
- Score = Supported claims / Total claims

**Implementation**: Citation validator checks if every citation maps to retrieved chunk

### 2. Answer Relevance
**Definition**: Does the answer actually address the question?

**Measurement**: Keyword overlap between question and answer (Jaccard on non-stopwords)

### 3. Context Relevance
**Definition**: Is the retrieved context relevant to the question?

**Measurement**: Average retrieval score of chunks used in context

### 4. Citation Correctness
**Definition**: Are citations valid and grounded?

**Measurement**: Valid citations / Total citations (from citation validator)

### 5. Answer Completeness
**Definition**: Does the answer cover all expected information?

**Measurement**: Keyword recall against expected/reference answer

---

## Benchmarking Methodology

### Strategies Compared

| Strategy | Description |
|----------|-------------|
| `semantic_only` | Vector similarity only |
| `bm25_only` | Keyword BM25 only |
| `hybrid` | RRF fusion (semantic + BM25) |
| `hybrid_reranked` | Hybrid + cross-encoder reranking |

### Benchmark Process

```python
1. Load evaluation dataset
2. For each strategy:
   a. For each query:
      - Retrieve top-K chunks
      - Record latency
   b. Compute retrieval metrics (P@K, R@K, MRR, nDCG)
   c. If generation enabled:
      - Generate answer using retrieved chunks
      - Compute generation metrics
3. Aggregate results
4. Rank strategies by MRR
5. Export report (JSON + CSV)
```

### Statistical Significance

- Run multiple times if stochastic
- Report mean ± std
- Paired t-test for strategy comparisons

---

## Expected Results (Supply-Chain Domain)

### Retrieval Metrics

| Strategy | P@5 | R@5 | MRR | Hit@5 | nDCG@10 | Latency (ms) |
|----------|-----|-----|-----|-------|---------|--------------|
| semantic_only | 0.62 | 0.58 | 0.68 | 0.75 | 0.65 | ~20 |
| bm25_only | 0.58 | 0.52 | 0.62 | 0.70 | 0.60 | ~10 |
| hybrid | 0.70 | 0.68 | 0.78 | 0.85 | 0.75 | ~50 |
| hybrid_reranked | 0.78 | 0.75 | 0.85 | 0.90 | 0.82 | ~150 |

### Generation Metrics

| Strategy | Faithfulness | Ans. Relevance | Ctx. Relevance | Citation Correct. | Completeness |
|----------|--------------|----------------|----------------|-------------------|--------------|
| hybrid | 0.72 | 0.68 | 0.75 | 0.70 | 0.65 |
| hybrid_reranked | 0.81 | 0.75 | 0.82 | 0.80 | 0.73 |

---

## Running Evaluation

### Command Line
```bash
# Run full benchmark
python -m src.evaluation.benchmark \
  --strategies semantic_only bm25_only hybrid hybrid_reranked \
  --output results/benchmark_$(date +%Y%m%d).json
```

### Streamlit UI
Navigate to **Evaluation Lab** page:
1. Select strategies
2. Choose dataset filters (category, difficulty)
3. Click "Run Benchmark"
4. View metrics tables and charts
5. Export JSON/CSV

### Programmatic
```python
from src.evaluation import run_benchmark, create_evaluation_dataset
from src.vectorstore import create_vector_store

dataset = create_evaluation_dataset()
vector_store = create_vector_store()

results = run_benchmark(
    dataset=dataset,
    vector_store=vector_store,
    strategies=["semantic_only", "hybrid", "hybrid_reranked"],
    output_path="benchmark_results.json"
)
```

---

## Interpreting Results

### What Good Looks Like

| Metric | Target | Excellent |
|--------|--------|-----------|
| MRR | > 0.7 | > 0.85 |
| Hit Rate@5 | > 0.8 | > 0.9 |
| nDCG@10 | > 0.7 | > 0.85 |
| Faithfulness | > 0.7 | > 0.85 |
| Citation Correctness | > 0.75 | > 0.9 |

### Red Flags

| Symptom | Likely Cause |
|---------|--------------|
| Low Hit Rate | Retrieval missing relevant docs |
| Low Precision | Too many irrelevant chunks retrieved |
| Low Faithfulness | Hallucination, poor grounding |
| Low Citation Correctness | Citation format issues, hallucinated refs |
| High Latency | Reranking too slow, large chunks |

### Actionable Improvements

| Problem | Solution |
|---------|----------|
| Low Recall | Increase top_k, improve chunking, add synonyms |
| Low Precision | Raise score_threshold, better reranking |
| Low Faithfulness | Stronger system prompt, citation enforcement |
| Slow Latency | Disable reranking, reduce top_k, smaller chunks |

---

## Reporting

### JSON Export Structure
```json
{
  "timestamp": "2026-11-19T14:30:00",
  "config": {...},
  "dataset_stats": {"total": 10, "categories": {...}},
  "strategy_results": {
    "hybrid_reranked": {
      "retrieval_metrics": {...},
      "generation_metrics": {...},
      "avg_latency_ms": 150,
      "errors": []
    }
  },
  "comparison": {
    "retrieval": {...},
    "generation": {...},
    "ranking": [
      {"strategy": "hybrid_reranked", "mrr": 0.85, "rank": 1},
      {"strategy": "hybrid", "mrr": 0.78, "rank": 2}
    ]
  }
}
```

### CSV Summary
```csv
strategy,mrr,map,p@1,p@3,p@5,p@10,r@1,r@5,hit@5,ndcg@10,latency_ms
hybrid_reranked,0.85,0.82,0.80,0.78,0.75,0.70,0.60,0.75,0.90,0.82,150
hybrid,0.78,0.75,0.72,0.70,0.68,0.65,0.55,0.68,0.85,0.75,50
```

---

## Continuous Evaluation

### Regression Testing
- Run benchmark on every significant change
- Compare against baseline
- Alert on metric regression > 5%

### A/B Testing
- Deploy multiple strategies
- Route percentage of traffic
- Compare user satisfaction metrics

### Human Evaluation
- Sample generated answers
- Expert rating (1-5) on accuracy, usefulness
- Correlate with automatic metrics

---

## Interview Q&A

**Q: Why evaluate retrieval separately from generation?**
A: Different failure modes. Retrieval can be perfect but generation hallucinates. Or retrieval fails but generation admits ignorance. Need to isolate.

**Q: What's the difference between MRR and MAP?**
A: MRR cares only about first relevant result rank. MAP averages precision at each relevant result position. MAP rewards finding all relevant docs; MRR rewards finding one quickly.

**Q: How do you measure faithfulness automatically?**
A: Citation validation—check every citation maps to retrieved chunk. For claim-level: decompose answer into atomic claims, verify each against context.

**Q: Why include BM25-only if hybrid is better?**
A: Ablation study. Shows contribution of each component. BM25 baseline helps understand when semantic search fails (exact keywords, numbers).

**Q: What sample size for statistical significance?**
A: Minimum 50 queries for stable MRR. 100+ for generation metrics. Our 10-question sample is for demo; production needs larger eval set.

**Q: How do you handle "no answer" cases in metrics?**
A: Count as recall=0, precision=0. Faithfulness=1 (correctly abstains). Completeness=0. Citation correctness=N/A (no citations).

**Q: Can you evaluate without ground truth?**
A: Yes—unsupervised metrics: retrieval score distributions, answer length, citation count, self-consistency (same question → similar answer).