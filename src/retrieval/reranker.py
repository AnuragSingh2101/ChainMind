"""
Reranking Module for SupplyChain Copilot.
Uses cross-encoder models to rerank retrieval results.
"""
import logging
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple

import numpy as np

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..vectorstore.chroma_store import SearchResult


@dataclass
class RerankerConfig:
    """Configuration for reranker."""
    enabled: bool = True
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 5
    batch_size: int = 16
    device: str = "cpu"
    max_length: int = 512


class CrossEncoderReranker(LoggerMixin):
    """
    Cross-encoder based reranker for retrieval results.
    
    Features:
    - Query-document pair scoring
    - Batch processing
    - Configurable model and parameters
    - Fallback when model unavailable
    - Score calibration
    """
    
    def __init__(self, config: Optional[RerankerConfig] = None):
        """
        Initialize reranker.
        
        Args:
            config: Reranker configuration
        """
        settings = get_settings()
        rr_cfg = settings.retrieval.reranking
        
        self.config = config or RerankerConfig(
            enabled=rr_cfg.enabled,
            model_name=rr_cfg.model_name,
            top_k=rr_cfg.top_k,
            batch_size=rr_cfg.batch_size,
            device=rr_cfg.device,
        )
        
        self._model = None
        self._model_loaded = False
        self._load_error = None
        
        self.logger.info(
            f"CrossEncoderReranker initialized: enabled={self.config.enabled}, "
            f"model={self.config.model_name}, top_k={self.config.top_k}"
        )
    
    @property
    def model(self):
        """Lazy load the cross-encoder model."""
        if self._model is None and not self._model_loaded:
            self._load_model()
        return self._model
    
    def _load_model(self) -> None:
        """Load the cross-encoder model."""
        self._model_loaded = True
        
        if not self.config.enabled:
            self.logger.info("Reranking disabled in config")
            return
        
        try:
            from sentence_transformers import CrossEncoder
            
            self.logger.info(f"Loading cross-encoder model: {self.config.model_name}")
            
            self._model = CrossEncoder(
                self.config.model_name,
                device=self.config.device,
                max_length=self.config.max_length,
            )
            
            self.logger.info("Cross-encoder model loaded successfully")
            
        except ImportError:
            self._load_error = "sentence-transformers not installed"
            self.logger.warning("sentence-transformers not installed. Reranking unavailable.")
        except Exception as e:
            self._load_error = str(e)
            self.logger.error(f"Failed to load cross-encoder model: {e}")
    
    def is_available(self) -> bool:
        """Check if reranker is available."""
        return self.config.enabled and self._model is not None and self._load_error is None
    
    def rerank(
        self,
        query: str,
        results: List[SearchResult],
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """
        Rerank search results using cross-encoder.
        
        Args:
            query: Search query
            results: List of SearchResult objects to rerank
            top_k: Number of top results to return
            
        Returns:
            Reranked SearchResult objects
        """
        if not results:
            return []
        
        if not self.is_available():
            self.logger.debug("Reranker not available, returning original results")
            return results[:top_k or self.config.top_k]
        
        top_k = top_k or self.config.top_k
        
        # Limit candidates for reranking
        candidates = results[:min(len(results), top_k * 3)]  # Rerank top 3*k
        
        # Prepare query-document pairs
        pairs = [(query, result.chunk.text) for result in candidates]
        
        try:
            # Get cross-encoder scores
            scores = self.model.predict(
                pairs,
                batch_size=self.config.batch_size,
                show_progress_bar=False,
            )
            
            # Create reranked results
            reranked = []
            for result, score in zip(candidates, scores):
                # Cross-encoder outputs logits, apply sigmoid for probability
                prob_score = 1.0 / (1.0 + np.exp(-float(score)))
                
                reranked.append(SearchResult(
                    chunk=result.chunk,
                    score=prob_score,
                    rank=0,  # Will be set after sorting
                ))
            
            # Sort by reranked score
            reranked.sort(key=lambda x: x.score, reverse=True)
            
            # Assign ranks and limit
            for i, result in enumerate(reranked[:top_k]):
                result.rank = i + 1
            
            self.logger.debug(f"Reranked {len(candidates)} candidates to top {top_k}")
            return reranked[:top_k]
            
        except Exception as e:
            self.logger.error(f"Reranking failed: {e}")
            # Fallback to original ranking
            for i, result in enumerate(results[:top_k]):
                result.rank = i + 1
            return results[:top_k]
    
    def rerank_with_scores(
        self,
        query: str,
        results: List[SearchResult],
        top_k: Optional[int] = None,
    ) -> List[Tuple[SearchResult, float]]:
        """
        Rerank and return both results and raw scores.
        
        Returns:
            List of (SearchResult, raw_cross_encoder_score) tuples
        """
        if not results or not self.is_available():
            return [(r, 0.0) for r in results[:top_k or self.config.top_k]]
        
        top_k = top_k or self.config.top_k
        candidates = results[:min(len(results), top_k * 3)]
        
        pairs = [(query, result.chunk.text) for result in candidates]
        
        try:
            raw_scores = self.model.predict(pairs, batch_size=self.config.batch_size)
            
            scored_results = []
            for result, raw_score in zip(candidates, raw_scores):
                prob_score = 1.0 / (1.0 + np.exp(-float(raw_score)))
                scored_results.append((result, prob_score))
            
            scored_results.sort(key=lambda x: x[1], reverse=True)
            
            # Assign ranks
            for i, (result, score) in enumerate(scored_results[:top_k]):
                result.rank = i + 1
                result.score = score
            
            return scored_results[:top_k]
            
        except Exception as e:
            self.logger.error(f"Reranking with scores failed: {e}")
            return [(r, 0.0) for r in results[:top_k]]


class NoOpReranker(LoggerMixin):
    """No-op reranker for when cross-encoder is unavailable."""
    
    def __init__(self, config: Optional[RerankerConfig] = None):
        self.config = config or RerankerConfig(enabled=False)
        self.logger.info("NoOpReranker initialized (reranking disabled)")
    
    def is_available(self) -> bool:
        return False
    
    def rerank(
        self,
        query: str,
        results: List[SearchResult],
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        top_k = top_k or (self.config.top_k if self.config else 5)
        for i, result in enumerate(results[:top_k]):
            result.rank = i + 1
        return results[:top_k]
    
    def rerank_with_scores(
        self,
        query: str,
        results: List[SearchResult],
        top_k: Optional[int] = None,
    ) -> List[Tuple[SearchResult, float]]:
        top_k = top_k or (self.config.top_k if self.config else 5)
        return [(r, 0.0) for r in results[:top_k]]


def create_reranker(config: Optional[RerankerConfig] = None) -> CrossEncoderReranker:
    """Create a reranker instance (with fallback)."""
    reranker = CrossEncoderReranker(config)
    
    if not reranker.is_available():
        # Return no-op reranker as fallback
        return NoOpReranker(config)
    
    return reranker


class RerankingPipeline(LoggerMixin):
    """
    Complete reranking pipeline integrating with hybrid search.
    """
    
    def __init__(
        self,
        hybrid_search: Any = None,
        reranker: Optional[CrossEncoderReranker] = None,
        config: Optional[RerankerConfig] = None,
    ):
        """
        Initialize reranking pipeline.
        
        Args:
            hybrid_search: HybridSearch instance
            reranker: CrossEncoderReranker instance
            config: Reranker configuration
        """
        from .hybrid_search import create_hybrid_search
        
        self.hybrid_search = hybrid_search or create_hybrid_search()
        self.reranker = reranker or create_reranker(config)
        self.config = config or RerankerConfig()
        
        self.logger.info("RerankingPipeline initialized")
    
    def search_and_rerank(
        self,
        query: str,
        top_k: Optional[int] = None,
        rerank_top_k: Optional[int] = None,
        **kwargs
    ) -> List[SearchResult]:
        """
        Perform hybrid search followed by reranking.
        
        Args:
            query: Search query
            top_k: Initial retrieval top-k
            rerank_top_k: Final reranked top-k
            **kwargs: Additional arguments for hybrid search
            
        Returns:
            Reranked SearchResult objects
        """
        # Initial retrieval
        initial_k = top_k or self.config.top_k * 3
        results = self.hybrid_search.search(query, top_k=initial_k, **kwargs)
        
        # Rerank
        final_k = rerank_top_k or self.config.top_k
        reranked = self.reranker.rerank(query, results, top_k=final_k)
        
        return reranked
    
    def search_with_comparison(
        self,
        query: str,
        top_k: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Search with both original and reranked results for comparison.
        
        Returns:
            Dictionary with original and reranked results
        """
        initial_k = top_k or self.config.top_k * 3
        results = self.hybrid_search.search(query, top_k=initial_k, **kwargs)
        
        reranked = self.reranker.rerank(query, results, top_k=top_k)
        
        return {
            "query": query,
            "original_results": results[:top_k] if top_k else results,
            "reranked_results": reranked,
            "reranker_available": self.reranker.is_available(),
        }


# Convenience function for easy reranking
def rerank_results(
    query: str,
    results: List[SearchResult],
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    top_k: int = 5,
    device: str = "cpu",
) -> List[SearchResult]:
    """
    Convenience function to rerank results.
    
    Args:
        query: Search query
        results: Results to rerank
        model_name: Cross-encoder model name
        top_k: Number of results to return
        device: Device to use
        
    Returns:
        Reranked results
    """
    config = RerankerConfig(
        model_name=model_name,
        top_k=top_k,
        device=device,
        enabled=True,
    )
    reranker = CrossEncoderReranker(config)
    return reranker.rerank(query, results, top_k)