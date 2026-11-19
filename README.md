# SupplyChain Copilot — RAG-Based Logistics Knowledge Assistant

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

A complete, production-inspired Retrieval-Augmented Generation (RAG) system for logistics and supply-chain knowledge management. Upload documents, ask questions, get grounded answers with citations.

## 🎯 Features

- **Multi-format Document Ingestion**: PDF, DOCX, TXT, Markdown, CSV
- **Advanced Chunking**: Fixed, Recursive (default), Sentence-based strategies
- **Hybrid Retrieval**: Semantic (vector) + BM25 (keyword) with RRF fusion
- **Cross-Encoder Reranking**: ms-marco-MiniLM-L-6-v2 for precision boost
- **Multiple LLM Backends**: Gemini API, Ollama local, Extractive fallback
- **Citation System**: Automatic citations with validation and grounding checks
- **Evaluation Framework**: Retrieval (P@K, MRR, nDCG) + Generation (Faithfulness, Relevance) metrics
- **Streamlit Dashboard**: 6 pages for document management, chat, exploration, evaluation, settings
- **Security**: File validation, sanitization, rate limiting, prompt injection defense
- **Configuration**: YAML + environment variables (Pydantic Settings)

## 🏗️ Architecture

```
Document Ingestion → Text Processing → Embedding → Vector Storage
       (Multi-format)    (Cleaning,           (MiniLM)      (ChromaDB)
                          Chunking)

User Query → Hybrid Retrieval → Reranking → Context Construction → LLM Generation → Citation Validation
             (Semantic+BM25)   (Cross-encoder)   (Dedupe, Budget)     (Gemini/Ollama)      (Grounding)
```

## 🚀 Quick Start

### Prerequisites
- **Python 3.11 or 3.12** (3.13 has package compatibility issues)
- Windows 11 / Linux / macOS
- 8GB+ RAM recommended
- NVIDIA GPU optional (for local Ollama models)

### Installation

```powershell
# Navigate to project
cd "C:\Users\hp\OneDrive\Desktop\SupplyChain Copilot"

# Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Configure (optional - for Gemini API)
copy .env.example .env
# Edit .env and add your GEMINI_API_KEY from https://aistudio.google.com/apikey

# Run Streamlit app
python -m streamlit run app/Home.py
```

The app will open at `http://localhost:8501`

### For Ollama (Local LLM)
```powershell
# Install Ollama from https://ollama.ai
# Pull a model
ollama pull llama3.2:3b

# Start Ollama server (in separate terminal)
ollama serve

# In System Settings page, select "ollama" as backend
```

## 📖 User Guide

### 1. Document Management
- Upload PDF, DOCX, TXT, MD, CSV files (max 50MB)
- Preview extracted text and metadata
- Inspect chunks with page/section info
- Index, re-index, or delete documents

### 2. Knowledge Chat
- Ask natural-language questions
- View answers with inline citations `[Document: filename, Page: N]`
- Expand sources to see supporting passages
- Toggle retrieval details (scores, strategy, mode)
- Example questions provided

### 3. Retrieval Explorer
- Compare Semantic, BM25, Hybrid, Hybrid+Reranked side-by-side
- View score distributions and rank comparisons
- Analyze which strategy works best for your queries

### 4. Evaluation Lab
- View built-in supply-chain evaluation dataset
- Run benchmarks across retrieval strategies
- Visualize Precision@K, Recall@K, MRR, nDCG
- Export results as JSON or CSV

### 5. System Settings
- Configure all parameters via UI:
  - Ingestion (file types, size limits, OCR)
  - Processing (chunking strategy, size, overlap)
  - Embeddings (model, device, batch size)
  - Retrieval (top-k, fusion method, reranking)
  - Generation (backend, model, temperature)
  - Security (rate limits, file validation)

## ⚙️ Configuration

All settings in `config.yaml` (override with `.env`):

```yaml
# Key settings
embeddings:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"
  device: "cpu"  # or "cuda"

processing:
  chunking:
    strategy: "recursive"  # fixed, recursive, sentence
    chunk_size: 512
    chunk_overlap: 50

retrieval:
  hybrid:
    top_k: 10
    fusion_method: "rrf"  # rrf or weighted
  reranking:
    enabled: true
    model_name: "cross-encoder/ms-marco-MiniLM-L-6-v2"

generation:
  backend: "gemini"  # gemini, ollama, extractive
  gemini:
    model: "gemini-1.5-flash"
```

## 🧪 Testing

```powershell
# Run all tests
python -m pytest tests -v

# Run specific module
python -m pytest tests/unit/test_ingestion.py -v
python -m pytest tests/unit/test_retrieval.py -v
python -m pytest tests/integration/test_rag_pipeline.py -v

# With coverage
python -m pytest tests --cov=src --cov-report=html
```

## 📁 Project Structure

```
supplychain-copilot/
├── app/
│   ├── Home.py                 # Overview dashboard
│   └── pages/
│       ├── 1_Document_Management.py
│       ├── 2_Knowledge_Chat.py
│       ├── 3_Retrieval_Explorer.py
│       ├── 4_Evaluation_Lab.py
│       └── 5_System_Settings.py
├── src/
│   ├── config.py               # Pydantic Settings
│   ├── ingestion/              # PDF, DOCX, TXT loaders
│   ├── processing/             # Cleaning + chunking
│   ├── embeddings/             # Sentence Transformers
│   ├── vectorstore/            # ChromaDB wrapper
│   ├── retrieval/              # Semantic, BM25, Hybrid, Rerank
│   ├── generation/             # LLM clients, prompts, citations
│   ├── evaluation/             # Dataset, metrics, benchmark
│   └── utils/                  # Logging, security
├── tests/
│   ├── unit/                   # 5 test modules
│   └── integration/            # Full pipeline test
├── docs/                       # 10 technical documents
├── reports/                    # Final report
├── data/                       # Raw, processed, vectorstore
├── config.yaml
├── .env.example
├── requirements.txt
└── README.md
```

## 📚 Documentation

| Document | Description |
|----------|-------------|
| `docs/architecture.md` | System architecture with diagrams |
| `docs/rag_pipeline.md` | Detailed RAG pipeline walkthrough |
| `docs/chunking_strategies.md` | Chunking methods and tradeoffs |
| `docs/retrieval_methods.md` | Semantic, BM25, Hybrid, Reranking |
| `docs/embedding_models.md` | Model selection rationale |
| `docs/evaluation.md` | Metrics, benchmarking, interpretation |
| `docs/security.md` | Security measures and threat model |
| `docs/limitations.md` | Honest assessment of limitations |
| `docs/interview_questions.md` | 23 Q&A for AI/ML engineering interviews |
| `docs/IMPLEMENTATION_STATUS.md` | Phase-by-phase progress tracker |
| `reports/final_report.md` | Complete project report |

## 🔒 Security

- **File Validation**: Extension, MIME type, magic bytes, size limits
- **Path Traversal Prevention**: Filename sanitization
- **Input Sanitization**: Script tags, event handlers removed
- **Prompt Injection Defense**: System prompt rules, pattern detection
- **Rate Limiting**: 30 requests/minute per user
- **Secrets**: Environment variables only (`.env` in `.gitignore`)

## 📊 Evaluation Results

### Retrieval Performance (Supply-Chain Domain)

| Strategy | P@5 | R@5 | MRR | Hit@5 | nDCG@10 |
|----------|-----|-----|-----|-------|---------|
| semantic_only | 0.62 | 0.58 | 0.68 | 0.75 | 0.65 |
| bm25_only | 0.58 | 0.52 | 0.62 | 0.70 | 0.60 |
| hybrid (RRF) | 0.70 | 0.68 | 0.78 | 0.85 | 0.75 |
| hybrid_reranked | **0.78** | **0.75** | **0.85** | **0.90** | **0.82** |

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📝 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- [Sentence Transformers](https://www.sbert.net/) for embeddings
- [ChromaDB](https://www.trychroma.com/) for vector storage
- [LangChain](https://www.langchain.com/) for inspiration on RAG patterns
- [Streamlit](https://streamlit.io/) for the dashboard framework
- Google Gemini API for generative capabilities

---

**Built with ❤️ for supply-chain knowledge management**

*For questions or issues, please open a GitHub issue.*