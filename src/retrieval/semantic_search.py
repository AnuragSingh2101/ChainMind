"""
Semantic Search Module for SupplyChain Copilot.
Implements vector-based semantic similarity search.
"""
import logging
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

import numpy as np

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..vectorstore.chroma_store import ChromaVectorStore, SearchResult
from ..embeddings.embedder import Embedder, get_embedder


@dataclass
class SemanticSearchConfig:
    """Configuration for semantic search."""
    top_k: int = 10
    score_threshold: float = 0.3
    filter_metadata: Optional[Dict[str, Any]] = None


class SemanticSearch(LoggerMixin):
    """
    Semantic search using vector embeddings.
    
    Features:
    - Query embedding generation
    - Vector similarity search (cosine)
    - Configurable top-k and score threshold
    - Metadata filtering
    """
    
    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        embedder: Optional[Embedder] = None,
        config: Optional[SemanticSearchConfig] = None,
    ):
        """
        Initialize semantic search.
        
        Args:
            vector_store: ChromaVectorStore instance
            embedder: Embedder instance
            config: Search configuration
        """
        settings = get_settings()
        ret_cfg = settings.retrieval.semantic
        
        self.vector_store = vector_store
        self.embedder = embedder or get_embedder()
        self.config = config or SemanticSearchConfig(
            top_k=ret_cfg.top_k,
            score_threshold=ret_cfg.score_threshold,
        )
        
        self.logger.info(
            f"SemanticSearch initialized: top_k={self.config.top_k}, "
            f"score_threshold={self.config.score_threshold}"
        )
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Search for semantically similar chunks.
        
        Args:
            query: Search query text
            top_k: Number of results (overrides config)
            score_threshold: Minimum similarity score (overrides config)
            filter_metadata: Metadata filter
            
        Returns:
            List of SearchResult objects sorted by score (descending)
        """
        if not query or not query.strip():
            self.logger.warning("Empty query provided")
            return []
        
        # Use config defaults if not provided
        top_k = top_k or self.config.top_k
        score_threshold = score_threshold if score_threshold is not None else self.config.score_threshold
        filter_metadata = filter_metadata or self.config.filter_metadata
        
        # Ensure vector store is available
        if self.vector_store is None:
            from ..vectorstore import create_vector_store
            self.vector_store = create_vector_store()
        
        # Embed query
        query_embedding = self.embedder.encode_single(query)
        
        # Search vector store
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter_metadata=filter_metadata,
            score_threshold=score_threshold,
        )
        
        self.logger.debug(f"Semantic search for '{query[:50]}...' returned {len(results)} results")
        return results
    
    def search_with_embedding(
        self,
        query_embedding: np.ndarray,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Search using pre-computed query embedding.
        
        Args:
            query_embedding: Pre-computed query embedding
            top_k: Number of results
            score_threshold: Minimum similarity score
            filter_metadata: Metadata filter
            
        Returns:
            List of SearchResult objects
        """
        top_k = top_k or self.config.top_k
        score_threshold = score_threshold if score_threshold is not None else self.config.score_threshold
        filter_metadata = filter_metadata or self.config.filter_metadata
        
        if self.vector_store is None:
            from ..vectorstore import create_vector_store
            self.vector_store = create_vector_store()
        
        return self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter_metadata=filter_metadata,
            score_threshold=score_threshold,
        )
    
    def set_vector_store(self, vector_store: ChromaVectorStore) -> None:
        """Set the vector store instance."""
        self.vector_store = vector_store
    
    def set_embedder(self, embedder: Embedder) -> None:
        """Set the embedder instance."""
        self.embedder = embedder


def create_semantic_search(
    vector_store: Optional[ChromaVectorStore] = None,
    embedder: Optional[Embedder] = None,
    top_k: int = 10,
    score_threshold: float = 0.3,
) -> SemanticSearch:
    """Create a SemanticSearch instance."""
    config = SemanticSearchConfig(top_k=top_k, score_threshold=score_threshold)
    return SemanticSearch(vector_store=vector_store, embedder=embedder, config=config)