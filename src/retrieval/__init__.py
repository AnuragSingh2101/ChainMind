"""
Retrieval Module for SupplyChain Copilot.
Provides semantic, BM25, and hybrid search with reranking.
"""
from .semantic_search import SemanticSearch, SemanticSearchConfig, create_semantic_search
from .bm25_search import BM25Search, BM25Index, BM25Config, create_bm25_search
from .hybrid_search import HybridSearch, HybridSearchConfig, create_hybrid_search
from .reranker import (
    CrossEncoderReranker,
    NoOpReranker,
    RerankingPipeline,
    RerankerConfig,
    create_reranker,
    rerank_results,
)

__all__ = [
    # Semantic search
    "SemanticSearch",
    "SemanticSearchConfig",
    "create_semantic_search",
    # BM25 search
    "BM25Search",
    "BM25Index",
    "BM25Config",
    "create_bm25_search",
    # Hybrid search
    "HybridSearch",
    "HybridSearchConfig",
    "create_hybrid_search",
    # Reranking
    "CrossEncoderReranker",
    "NoOpReranker",
    "RerankingPipeline",
    "RerankerConfig",
    "create_reranker",
    "rerank_results",
]