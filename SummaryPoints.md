# Resume Points — ChainMind (SupplyChain Copilot)

- **Built ChainMind**, a Retrieval-Augmented Generation (RAG) knowledge assistant in Python and Streamlit for querying multi-format supply-chain documents (PDF, DOCX, TXT, Markdown, CSV) with inline citations.
- **Engineered a hybrid retrieval pipeline** combining semantic vector search (`all-MiniLM-L6-v2` + ChromaDB) and BM25 keyword search with Reciprocal Rank Fusion (RRF) and cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`).
- **Implemented multi-backend LLM generation** supporting Gemini API, local Ollama models, and an extractive fallback, alongside citation validation and grounding checks.
- **Developed an evaluation & analytics dashboard** (Streamlit) featuring side-by-side retrieval strategy comparison and automated benchmarking using Precision@K, Recall@K, MRR, nDCG, Faithfulness, and Relevance metrics.
- **Added production-grade security and configuration**, including file validation, input sanitization, rate limiting, prompt-injection defense, and YAML/Pydantic environment settings.
