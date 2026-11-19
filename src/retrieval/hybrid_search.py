"""
Hybrid Search Module for SupplyChain Copilot.
Combines semantic and keyword search using Reciprocal Rank Fusion (RRF).
"""
import logging
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple
from collections import defaultdict

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..vectorstore.chroma_store import SearchResult
from .semantic_search import SemanticSearch, SemanticSearchConfig
from .bm25_search import BM25Search, BM25Config


@dataclass
class HybridSearchConfig:
    """Configuration for hybrid search."""
    top_k: int = 10
    fusion_method: str = "rrf"  # rrf, weighted
    rrf_k: int = 60
    semantic_weight: float = 0.6
    bm25_weight: float = 0.4
    score_threshold: float = 0.2
    filter_metadata: Optional[Dict[str, Any]] = None


class HybridSearch(LoggerMixin):
    """
    Hybrid search combining semantic and BM25 retrieval.
    
    Features:
    - Reciprocal Rank Fusion (RRF)
    - Weighted score fusion
    - Configurable fusion parameters
    - Metadata filtering
    - Score thresholding
    """
    
    def __init__(
        self,
        semantic_search: Optional[SemanticSearch] = None,
        bm25_search: Optional[BM25Search] = None,
        config: Optional[HybridSearchConfig] = None,
    ):
        """
        Initialize hybrid search.
        
        Args:
            semantic_search: SemanticSearch instance
            bm25_search: BM25Search instance
            config: Hybrid search configuration
        """
        settings = get_settings()
        ret_cfg = settings.retrieval.hybrid
        
        self.semantic_search = semantic_search
        self.bm25_search = bm25_search
        self.config = config or HybridSearchConfig(
            top_k=ret_cfg.top_k,
            fusion_method=ret_cfg.fusion_method,
            rrf_k=ret_cfg.rrf_k,
            semantic_weight=ret_cfg.semantic_weight,
            bm25_weight=ret_cfg.bm25_weight,
            score_threshold=ret_cfg.score_threshold,
        )
        
        self.logger.info(
            f"HybridSearch initialized: fusion={self.config.fusion_method}, "
            f"top_k={self.config.top_k}, rrf_k={self.config.rrf_k}"
        )
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        fusion_method: Optional[str] = None,
        score_threshold: Optional[float] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Perform hybrid search.
        
        Args:
            query: Search query
            top_k: Number of results
            fusion_method: Fusion method (rrf, weighted)
            score_threshold: Minimum fused score
            filter_metadata: Metadata filter
            
        Returns:
            List of SearchResult objects with fused scores
        """
        if not query or not query.strip():
            return []
        
        top_k = top_k or self.config.top_k
        fusion_method = fusion_method or self.config.fusion_method
        score_threshold = score_threshold if score_threshold is not None else self.config.score_threshold
        filter_metadata = filter_metadata or self.config.filter_metadata
        
        # Ensure search components are initialized
        if self.semantic_search is None:
            from .semantic_search import create_semantic_search
            self.semantic_search = create_semantic_search(
                top_k=top_k * 2,  # Get more for fusion
                score_threshold=0.0,  # No threshold at component level
            )
        
        if self.bm25_search is None:
            from .bm25_search import create_bm25_search
            self.bm25_search = create_bm25_search(top_k=top_k * 2)
            # Build BM25 index if needed
            if not self.bm25_search.index._built:
                self.bm25_search.build_index()
        
        # Get results from both systems
        semantic_results = self.semantic_search.search(
            query=query,
            top_k=top_k * 2,
            filter_metadata=filter_metadata,
        )
        
        bm25_results = self.bm25_search.search(
            query=query,
            top_k=top_k * 2,
            filter_metadata=filter_metadata,
        )
        
        self.logger.debug(f"Hybrid search: semantic={len(semantic_results)}, bm25={len(bm25_results)}")
        
        # Fuse results
        if fusion_method == "rrf":
            fused_results = self._rrf_fusion(semantic_results, bm25_results, top_k)
        elif fusion_method == "weighted":
            fused_results = self._weighted_fusion(semantic_results, bm25_results, top_k)
        else:
            self.logger.warning(f"Unknown fusion method: {fusion_method}, using RRF")
            fused_results = self._rrf_fusion(semantic_results, bm25_results, top_k)
        
        # Apply score threshold
        fused_results = [r for r in fused_results if r.score >= score_threshold]
        
        # Limit to top_k
        fused_results = fused_results[:top_k]
        
        # Re-rank
        for i, result in enumerate(fused_results):
            result.rank = i + 1
        
        self.logger.debug(f"Hybrid search returned {len(fused_results)} results")
        return fused_results
    
    def _rrf_fusion(
        self,
        semantic_results: List[SearchResult],
        bm25_results: List[SearchResult],
        top_k: int,
    ) -> List[SearchResult]:
        """
        Reciprocal Rank Fusion (RRF).
        
        RRF(d) = sum(1 / (k + rank_i(d))) for each system i
        
        Args:
            semantic_results: Results from semantic search
            bm25_results: Results from BM25 search
            top_k: Number of results to return
            
        Returns:
            Fused and sorted results
        """
        k = self.config.rrf_k
        
        # Compute RRF scores
        rrf_scores = defaultdict(float)
        chunk_map = {}  # chunk_id -> SearchResult
        
        # Process semantic results
        for rank, result in enumerate(semantic_results, 1):
            chunk_id = result.chunk.chunk_id
            rrf_scores[chunk_id] += 1.0 / (k + rank)
            if chunk_id not in chunk_map:
                chunk_map[chunk_id] = result
        
        # Process BM25 results
        for rank, result in enumerate(bm25_results, 1):
            chunk_id = result.chunk.chunk_id
            rrf_scores[chunk_id] += 1.0 / (k + rank)
            if chunk_id not in chunk_map:
                chunk_map[chunk_id] = result
        
        # Create fused results
        fused = []
        for chunk_id, score in rrf_scores.items():
            if chunk_id in chunk_map:
                result = chunk_map[chunk_id]
                # Create new result with fused score
                fused.append(SearchResult(
                    chunk=result.chunk,
                    score=score,
                    rank=0,  # Will be set later
                ))
        
        # Sort by fused score descending
        fused.sort(key=lambda x: x.score, reverse=True)
        
        return fused
    
    def _weighted_fusion(
        self,
        semantic_results: List[SearchResult],
        bm25_results: List[SearchResult],
        top_k: int,
    ) -> List[SearchResult]:
        """
        Weighted score fusion.
        
        Score = w_s * norm_semantic_score + w_b * norm_bm25_score
        
        Args:
            semantic_results: Results from semantic search
            bm25_results: Results from BM25 search
            top_k: Number of results to return
            
        Returns:
            Fused and sorted results
        """
        w_s = self.config.semantic_weight
        w_b = self.config.bm25_weight
        
        # Normalize scores to [0, 1] range
        sem_scores = [r.score for r in semantic_results]
        bm25_scores = [r.score for r in bm25_results]
        
        sem_min, sem_max = (min(sem_scores), max(sem_scores)) if sem_scores else (0, 1)
        bm25_min, bm25_max = (min(bm25_scores), max(bm25_scores)) if bm25_scores else (0, 1)
        
        def normalize(score: float, min_val: float, max_val: float) -> float:
            if max_val == min_val:
                return 0.5
            return (score - min_val) / (max_val - min_val)
        
        # Compute fused scores
        fused_scores = defaultdict(float)
        chunk_map = {}
        
        for result in semantic_results:
            chunk_id = result.chunk.chunk_id
            norm_score = normalize(result.score, sem_min, sem_max)
            fused_scores[chunk_id] += w_s * norm_score
            chunk_map[chunk_id] = result
        
        for result in bm25_results:
            chunk_id = result.chunk.chunk_id
            norm_score = normalize(result.score, bm25_min, bm25_max)
            fused_scores[chunk_id] += w_b * norm_score
            if chunk_id not in chunk_map:
                chunk_map[chunk_id] = result
        
        # Create fused results
        fused = []
        for chunk_id, score in fused_scores.items():
            if chunk_id in chunk_map:
                fused.append(SearchResult(
                    chunk=chunk_map[chunk_id].chunk,
                    score=score,
                    rank=0,
                ))
        
        # Sort by fused score descending
        fused.sort(key=lambda x: x.score, reverse=True)
        
        return fused
    
    def search_with_details(
        self,
        query: str,
        top_k: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Search with detailed component results.
        
        Returns:
            Dictionary with fused results and component results
        """
        top_k = top_k or self.config.top_k
        
        # Get component results
        if self.semantic_search is None:
            from .semantic_search import create_semantic_search
            self.semantic_search = create_semantic_search(top_k=top_k * 2)
        
        if self.bm25_search is None:
            from .bm25_search import create_bm25_search
            self.bm25_search = create_bm25_search(top_k=top_k * 2)
            if not self.bm25_search.index._built:
                self.bm25_search.build_index()
        
        semantic_results = self.semantic_search.search(query, top_k=top_k * 2)
        bm25_results = self.bm25_search.search(query, top_k=top_k * 2)
        
        # Fuse
        fused_results = self.search(query, top_k=top_k, **kwargs)
        
        return {
            "query": query,
            "fused_results": fused_results,
            "semantic_results": semantic_results,
            "bm25_results": bm25_results,
            "fusion_method": self.config.fusion_method,
            "top_k": top_k,
        }


def create_hybrid_search(
    semantic_search: Optional[SemanticSearch] = None,
    bm25_search: Optional[BM25Search] = None,
    top_k: int = 10,
    fusion_method: str = "rrf",
    rrf_k: int = 60,
    semantic_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> HybridSearch:
    """Create a HybridSearch instance."""
    config = HybridSearchConfig(
        top_k=top_k,
        fusion_method=fusion_method,
        rrf_k=rrf_k,
        semantic_weight=semantic_weight,
        bm25_weight=bm25_weight,
    )
    return HybridSearch(
        semantic_search=semantic_search,
        bm25_search=bm25_search,
        config=config,
    )