"""
Retrieval Metrics Module for SupplyChain Copilot.
Implements standard IR metrics for evaluating retrieval quality.
"""
import logging
from dataclasses import dataclass
from typing import List, Dict, Any, Set, Optional
from collections import defaultdict

import numpy as np

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..vectorstore.chroma_store import SearchResult


@dataclass
class RetrievalMetricsResult:
    """Result of retrieval metrics computation."""
    precision_at_k: Dict[int, float]
    recall_at_k: Dict[int, float]
    mrr: float
    hit_rate_at_k: Dict[int, float]
    ndcg_at_k: Dict[int, float]
    avg_precision: float
    map: float  # Mean Average Precision
    per_query: List[Dict[str, Any]]


class RetrievalMetrics(LoggerMixin):
    """
    Computes retrieval evaluation metrics.
    
    Metrics:
    - Precision@K
    - Recall@K
    - Mean Reciprocal Rank (MRR)
    - Hit Rate@K
    - nDCG@K
    - Average Precision (AP)
    - Mean Average Precision (MAP)
    """
    
    def __init__(self, k_values: List[int] = None):
        """
        Initialize metrics calculator.
        
        Args:
            k_values: List of K values for @K metrics
        """
        settings = get_settings()
        eval_cfg = settings.evaluation
        
        self.k_values = k_values or eval_cfg.k_values
        self.logger.info(f"RetrievalMetrics initialized with k_values={self.k_values}")
    
    def compute(
        self,
        retrieved_results: List[List[SearchResult]],
        relevant_docs: List[Set[str]],
        relevant_chunks: Optional[List[Set[str]]] = None,
    ) -> RetrievalMetricsResult:
        """
        Compute retrieval metrics for multiple queries.
        
        Args:
            retrieved_results: List of retrieved results per query
            relevant_docs: Set of relevant document IDs per query
            relevant_chunks: Set of relevant chunk IDs per query (optional)
            
        Returns:
            RetrievalMetricsResult with all metrics
        """
        if len(retrieved_results) != len(relevant_docs):
            raise ValueError("Number of queries must match number of relevance sets")
        
        n_queries = len(retrieved_results)
        per_query_results = []
        
        # Accumulators for macro averages
        precision_sums = {k: 0.0 for k in self.k_values}
        recall_sums = {k: 0.0 for k in self.k_values}
        hit_rate_sums = {k: 0.0 for k in self.k_values}
        ndcg_sums = {k: 0.0 for k in self.k_values}
        mrr_sum = 0.0
        ap_sum = 0.0
        
        for i, (results, rel_docs) in enumerate(zip(retrieved_results, relevant_docs)):
            # Use chunk-level relevance if available, else document-level
            if relevant_chunks and i < len(relevant_chunks):
                rel_set = relevant_chunks[i]
                retrieved_ids = [r.chunk.chunk_id for r in results]
            else:
                rel_set = rel_docs
                retrieved_ids = [r.chunk.document_id for r in results]
            
            # Compute metrics for this query
            query_metrics = self._compute_single_query(
                retrieved_ids, rel_set, results
            )
            query_metrics["query_index"] = i
            per_query_results.append(query_metrics)
            
            # Accumulate
            for k in self.k_values:
                precision_sums[k] += query_metrics.get(f"precision_at_{k}", 0)
                recall_sums[k] += query_metrics.get(f"recall_at_{k}", 0)
                hit_rate_sums[k] += query_metrics.get(f"hit_rate_at_{k}", 0)
                ndcg_sums[k] += query_metrics.get(f"ndcg_at_{k}", 0)
            
            mrr_sum += query_metrics.get("mrr", 0)
            ap_sum += query_metrics.get("ap", 0)
        
        # Compute averages
        precision_at_k = {k: precision_sums[k] / n_queries for k in self.k_values}
        recall_at_k = {k: recall_sums[k] / n_queries for k in self.k_values}
        hit_rate_at_k = {k: hit_rate_sums[k] / n_queries for k in self.k_values}
        ndcg_at_k = {k: ndcg_sums[k] / n_queries for k in self.k_values}
        mrr = mrr_sum / n_queries
        map_score = ap_sum / n_queries
        
        return RetrievalMetricsResult(
            precision_at_k=precision_at_k,
            recall_at_k=recall_at_k,
            mrr=mrr,
            hit_rate_at_k=hit_rate_at_k,
            ndcg_at_k=ndcg_at_k,
            avg_precision=ap_sum / n_queries,
            map=map_score,
            per_query=per_query_results,
        )
    
    def _compute_single_query(
        self,
        retrieved_ids: List[str],
        relevant_set: Set[str],
        results: List[SearchResult],
    ) -> Dict[str, float]:
        """Compute metrics for a single query."""
        if not relevant_set:
            # No relevant documents - all metrics zero
            metrics = {f"precision_at_{k}": 0.0 for k in self.k_values}
            metrics.update({f"recall_at_{k}": 0.0 for k in self.k_values})
            metrics.update({f"hit_rate_at_{k}": 0.0 for k in self.k_values})
            metrics.update({f"ndcg_at_{k}": 0.0 for k in self.k_values})
            metrics["mrr"] = 0.0
            metrics["ap"] = 0.0
            return metrics
        
        # Precision@K and Recall@K
        precision_at_k = {}
        recall_at_k = {}
        hit_rate_at_k = {}
        
        for k in self.k_values:
            top_k = retrieved_ids[:k]
            relevant_retrieved = len(set(top_k) & relevant_set)
            
            precision_at_k[k] = relevant_retrieved / k if k > 0 else 0.0
            recall_at_k[k] = relevant_retrieved / len(relevant_set) if relevant_set else 0.0
            hit_rate_at_k[k] = 1.0 if relevant_retrieved > 0 else 0.0
        
        # MRR (Mean Reciprocal Rank)
        mrr = 0.0
        for rank, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_set:
                mrr = 1.0 / rank
                break
        
        # Average Precision
        ap = 0.0
        relevant_count = 0
        for rank, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_set:
                relevant_count += 1
                precision_at_rank = relevant_count / rank
                ap += precision_at_rank
        
        ap = ap / len(relevant_set) if relevant_set else 0.0
        
        # nDCG@K
        ndcg_at_k = {}
        for k in self.k_values:
            ndcg_at_k[k] = self._compute_ndcg(retrieved_ids[:k], relevant_set, results[:k])
        
        return {
            **{f"precision_at_{k}": v for k, v in precision_at_k.items()},
            **{f"recall_at_{k}": v for k, v in recall_at_k.items()},
            **{f"hit_rate_at_{k}": v for k, v in hit_rate_at_k.items()},
            **{f"ndcg_at_{k}": v for k, v in ndcg_at_k.items()},
            "mrr": mrr,
            "ap": ap,
        }
    
    def _compute_ndcg(
        self,
        retrieved_ids: List[str],
        relevant_set: Set[str],
        results: List[SearchResult],
    ) -> float:
        """Compute normalized Discounted Cumulative Gain."""
        if not retrieved_ids:
            return 0.0
        
        # DCG: sum of (relevance / log2(rank + 1))
        dcg = 0.0
        for rank, (doc_id, result) in enumerate(zip(retrieved_ids, results), 1):
            relevance = 1.0 if doc_id in relevant_set else 0.0
            # Could use result.score as graded relevance
            dcg += relevance / np.log2(rank + 1)
        
        # IDCG: ideal DCG (all relevant docs at top)
        ideal_relevant = min(len(relevant_set), len(retrieved_ids))
        idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_relevant + 1))
        
        return dcg / idcg if idcg > 0 else 0.0
    
    def compute_single(
        self,
        retrieved_ids: List[str],
        relevant_set: Set[str],
    ) -> Dict[str, float]:
        """Compute metrics for a single query (simplified)."""
        return self._compute_single_query(retrieved_ids, relevant_set, [])


def compute_retrieval_metrics(
    retrieved_results: List[List[SearchResult]],
    relevant_docs: List[Set[str]],
    k_values: List[int] = None,
) -> RetrievalMetricsResult:
    """Convenience function to compute retrieval metrics."""
    metrics = RetrievalMetrics(k_values=k_values)
    return metrics.compute(retrieved_results, relevant_docs)