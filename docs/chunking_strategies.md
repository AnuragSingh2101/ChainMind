# Chunking Strategies in RAG Systems

This document explains the chunking strategies implemented in SupplyChain Copilot and the tradeoffs involved.

## Why Chunking Matters

Chunking is one of the most critical decisions in a RAG system. It directly affects:

1. **Retrieval Quality**: Chunks that are too small lose context; chunks that are too large dilute relevance
2. **Embedding Quality**: Models have max sequence length (512 tokens for all-MiniLM-L6-v2)
3. **Citation Precision**: Smaller chunks = more precise citations
4. **Token Budget**: More chunks = more context options but higher token usage
5. **Latency**: More chunks = more embeddings to compute and search

---

## Chunking Strategies Implemented

### 1. Fixed-Size Chunking

**Algorithm:**
```
For each position i from 0 to len(text) with step (chunk_size - overlap):
    chunk = text[i : i + chunk_size]
    if len(chunk) >= min_chunk_length:
        add chunk
```

**Parameters:**
- `chunk_size`: Target characters per chunk (default: 512)
- `chunk_overlap`: Overlap between consecutive chunks (default: 50)
- `min_chunk_length`: Skip chunks smaller than this (default: 50)
- `max_chunk_length`: Hard limit (default: 1024)

**Pros:**
- Simple, predictable
- Uniform chunk sizes
- Easy to reason about token usage
- Fast implementation

**Cons:**
- Splits sentences mid-way
- Breaks semantic units (paragraphs, sections)
- Overlap helps but doesn't fix boundary issues
- May separate related concepts

**Best for:** Uniform text, simple documents, baseline comparison

---

### 2. Recursive Chunking (Default)

**Algorithm:**
```
Split by separators in order: \n\n → \n → . → ? → ! → ; → , → space → char
Recursively split chunks larger than chunk_size
Merge splits into target-size chunks with overlap
```

**Separators (Priority Order):**
1. `\n\n` - Paragraphs (strongest semantic boundary)
2. `\n` - Lines
3. `. ` - Sentences
4. `? ` - Questions
5. `! ` - Exclamations
6. `; ` - Clauses
7. `, ` - Phrases
8. ` ` - Words
9. `` - Characters (last resort)

**Process:**
1. **Split**: Recursively divide text using separators
2. **Merge**: Combine small splits into chunks near target size
3. **Overlap**: Add overlap from previous chunk when starting new chunk

**Pros:**
- Respects document structure
- Preserves paragraphs and sentences
- Adapts to content density
- Better semantic coherence
- Handles variable-length sections naturally

**Cons:**
- More complex implementation
- Variable chunk sizes
- Slightly slower than fixed-size
- Overlap calculation more complex

**Best for:** General purpose, structured documents, technical content

---

### 3. Sentence-Based Chunking

**Algorithm:**
```
1. Split text into sentences (regex-based)
2. Group sentences into chunks near target size
3. Use sentence overlap between chunks
```

**Sentence Detection:**
```python
SENTENCE_PATTERN = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
```
- Looks for punctuation followed by space and capital letter
- Handles common abbreviations poorly (e.g., "Dr. Smith")
- Good enough for most technical documents

**Process:**
1. Tokenize into sentences
2. Accumulate sentences until adding next would exceed chunk_size
3. Finalize chunk, start new with overlap sentences
4. Overlap = previous chunk's last N sentences fitting in overlap budget

**Pros:**
- Perfect sentence boundaries
- Natural reading flow
- Good for narrative text
- Citations align with complete thoughts

**Cons:**
- Regex-based sentence detection has edge cases
- Variable chunk sizes (sentence length varies)
- May create very small/large chunks
- Abbreviation handling (e.g., "Fig. 1", "e.g.")

**Best for:** Narrative documents, policies, procedures

---

## Comparison Table

| Aspect | Fixed-Size | Recursive | Sentence |
|--------|------------|-----------|----------|
| **Implementation** | Simple | Medium | Medium |
| **Semantic Coherence** | Low | High | High |
| **Boundary Preservation** | None | Paragraph/Sentence | Sentence |
| **Chunk Size Variance** | None | Medium | High |
| **Speed** | Fastest | Medium | Medium |
| **Citation Precision** | Low | High | High |
| **Best For** | Baseline, uniform text | General, technical | Narrative, policies |

---

## Overlap Management

### Why Overlap?
- Prevents context loss at chunk boundaries
- Ensures concepts spanning chunks are retrievable
- Improves recall for queries matching boundary content

### Overlap Implementation

**Fixed/Recursive:**
```python
overlap_text = previous_chunk[-overlap_chars:]
new_chunk = overlap_text + new_content
```

**Sentence:**
```python
overlap_sentences = previous_chunk.sentences[-N:]  # N fitting in overlap budget
new_chunk = overlap_sentences + new_sentences
```

### Overlap Tradeoffs

| Overlap | Pros | Cons |
|---------|------|------|
| Small (10-20%) | Less redundancy, more unique chunks | Risk of boundary loss |
| Medium (50-100 chars) | Good balance | Moderate redundancy |
| Large (20%+) | Maximum continuity | Significant redundancy, fewer chunks |

**Default: 50 chars (~10%)** - Good balance for 512-char chunks

---

## Chunk Size Selection

### Factors to Consider

1. **Embedding Model Max Length**
   - all-MiniLM-L6-v2: 512 tokens ≈ 2000 chars
   - Leave room for query + special tokens
   - Chunk < 512 tokens ≈ 1500 chars safe

2. **Document Type**
   - Technical docs: Larger chunks (dense info)
   - Narrative: Smaller chunks (flow matters)
   - Tables/lists: Special handling

3. **Query Type**
   - Specific fact queries: Smaller chunks better
   - Summary queries: Larger chunks better

4. **Retrieval Top-K**
   - More chunks retrieved = can afford smaller chunks
   - Fewer chunks retrieved = need larger chunks

### Recommended Ranges

| Use Case | Chunk Size | Overlap |
|----------|------------|---------|
| Technical docs (default) | 512 | 50 |
| Dense specifications | 1024 | 100 |
| Narrative policies | 256 | 30 |
| QA over short docs | 128 | 20 |
| Long-form analysis | 768 | 75 |

---

## Metadata Preservation

Each chunk preserves critical metadata for citations and filtering:

```python
@dataclass
class TextChunk:
    chunk_id: str           # Unique: doc_id + index + hash
    document_id: str        # Source document
    filename: str           # Original filename
    text: str               # Chunk content
    char_count: int         # Character length
    word_count: int         # Word count
    token_count: int        # Estimated tokens
    page_number: int?       # PDF page (1-indexed)
    section: str?           # Heading text
    section_level: int      # Heading level (1-6)
    char_start: int         # Start offset in document
    char_end: int           # End offset in document
    chunk_index: int        # Sequential index
    content_hash: str       # For deduplication
    overlap_prev: int       # Overlap with previous
    overlap_next: int       # Overlap with next
```

---

## Deduplication

### Chunk-Level Deduplication
- **During chunking**: Skip chunks with content hash already seen
- **During context building**: Jaccard similarity > 0.9 → remove
- **Vector store upsert**: Same chunk_id overwrites

### Document-Level Deduplication
- **Content hash**: SHA256 of full document text
- **Registry check**: Skip if hash exists in document registry
- **Filename + hash**: Document ID = `filename_hash`

---

## Configuration

All chunking parameters configurable via `config.yaml`:

```yaml
processing:
  chunking:
    strategy: "recursive"      # fixed, recursive, sentence
    chunk_size: 512            # Target characters
    chunk_overlap: 50          # Overlap characters
    max_chunk_length: 1024     # Hard limit
    min_chunk_length: 50       # Skip smaller
    preserve_sentences: true   # For sentence strategy
    preserve_paragraphs: true  # For recursive strategy
```

---

## Best Practices

1. **Start with recursive** - Best general-purpose balance
2. **Match chunk size to model** - Don't exceed embedding model capacity
3. **Use overlap** - 10-15% of chunk size
4. **Preserve metadata** - Essential for citations and debugging
5. **Test with your data** - Evaluate retrieval quality with different strategies
6. **Monitor chunk stats** - Track avg/min/max size, overlap effectiveness
7. **Consider hybrid approach** - Different strategies for different document types

---

## Interview Q&A

**Q: Why not just use fixed-size chunking?**
A: Fixed-size breaks semantic boundaries. A sentence about "safety stock calculation" split across chunks loses meaning. Recursive preserves paragraphs and sentences.

**Q: How does overlap help?**
A: If a query matches text at a chunk boundary, without overlap it might only match one chunk partially. Overlap ensures the full concept is in at least one chunk.

**Q: What's the ideal chunk size?**
A: Depends on embedding model (512 tokens max for MiniLM), document type, and query patterns. 512 chars is a good default for technical docs with all-MiniLM-L6-v2.

**Q: How do you handle tables in chunking?**
A: Tables are extracted as structured data (DOCX) or text (PDF), then included in their parent section's chunk or as separate chunks with table metadata.

**Q: Can you use different chunking for different document types?**
A: Yes, the chunking strategy is configurable per document or globally. You could use sentence-based for policies and recursive for technical manuals.