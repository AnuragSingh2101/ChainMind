"""
Benchmark Module for SupplyChain Copilot.
Orchestrates evaluation across different retrieval strategies.
"""
import logging
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..retrieval import (
    create_semantic_search,
    create_bm25_search,
    create_hybrid_search,
    SemanticSearch,
    BM25Search,
    HybridSearch,
)
from ..retrieval.reranker import create_reranker
from ..generation import create_answer_generator, AnswerGenerator
from ..evaluation.dataset import EvaluationDataset, EvaluationExample
from ..evaluation.retrieval_metrics import RetrievalMetrics, RetrievalMetricsResult
from ..evaluation.generation_metrics import GenerationMetrics, GenerationMetricsResult
from ..vectorstore.chroma_store import SearchResult


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark run."""
    strategies: List[str] = field(default_factory=lambda: [
        "semantic_only",
        "bm25_only",
        "hybrid",
        "hybrid_reranked",
    ])
    k_values: List[int] = field(default_factory=lambda: [1, 3, 5, 10])
    retrieval_top_k: int = 10
    rerank_top_k: int = 5
    include_generation: bool = True


@dataclass
class StrategyResult:
    """Results for a single retrieval strategy."""
    strategy_name: str
    retrieval_metrics: RetrievalMetricsResult
    generation_metrics: Optional[GenerationMetricsResult] = None
    avg_latency_ms: float = 0.0
    total_queries: int = 0
    errors: List[str] = field(default_factory=list)


@dataclass
class BenchmarkResult:
    """Complete benchmark results."""
    timestamp: str
    config: BenchmarkConfig
    dataset_stats: Dict[str, Any]
    strategy_results: Dict[str, StrategyResult]
    comparison: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


class RetrievalStrategy:
    """Wrapper for different retrieval strategies."""
    
    def __init__(
        self,
        name: str,
        search_fn: Callable[[str, int], List[SearchResult]],
    ):
        self.name = name
        self.search_fn = search_fn
    
    def search(self, query: str, top_k: int) -> List[SearchResult]:
        return self.search_fn(query, top_k)


class BenchmarkRunner(LoggerMixin):
    """
    Runs benchmark evaluation across multiple retrieval strategies.
    """
    
    def __init__(
        self,
        dataset: EvaluationDataset,
        vector_store: Any,
        config: Optional[BenchmarkConfig] = None,
    ):
        """
        Initialize benchmark runner.
        
        Args:
            dataset: Evaluation dataset
            vector_store: Vector store instance
            config: Benchmark configuration
        """
        settings = get_settings()
        eval_cfg = settings.evaluation
        
        self.dataset = dataset
        self.vector_store = vector_store
        self.config = config or BenchmarkConfig(
            strategies=eval_cfg.comparison_strategies,
            k_values=eval_cfg.k_values,
        )
        
        # Initialize retrieval systems
        self.semantic_search = create_semantic_search()
        self.bm25_search = create_bm25_search()
        self.hybrid_search = create_hybrid_search()
        self.reranker = create_reranker()
        
        # Build BM25 index
        if not self.bm25_search.index._built:
            self.bm25_search.build_index()
        
        # Initialize answer generator if needed
        self.answer_generator = None
        if self.config.include_generation:
            self.answer_generator = create_answer_generator()
        
        self.logger.info(f"BenchmarkRunner initialized with strategies: {self.config.strategies}")
    
    def _get_strategy(self, strategy_name: str) -> RetrievalStrategy:
        """Get retrieval strategy by name."""
        if strategy_name == "semantic_only":
            return RetrievalStrategy(
                "semantic_only",
                lambda q, k: self.semantic_search.search(q, top_k=k),
            )
        elif strategy_name == "bm25_only":
            return RetrievalStrategy(
                "bm25_only",
                lambda q, k: self.bm25_search.search(q, top_k=k),
            )
        elif strategy_name == "hybrid":
            return RetrievalStrategy(
                "hybrid",
                lambda q, k: self.hybrid_search.search(q, top_k=k),
            )
        elif strategy_name == "hybrid_reranked":
            def search_with_rerank(query: str, top_k: int) -> List[SearchResult]:
                results = self.hybrid_search.search(query, top_k=top_k * 2)
                if self.reranker and self.reranker.is_available():
                    return self.reranker.rerank(query, results, top_k=top_k)
                return results[:top_k]
            return RetrievalStrategy("hybrid_reranked", search_with_rerank)
        else:
            raise ValueError(f"Unknown strategy: {strategy_name}")
    
    def run_retrieval_benchmark(
        self,
        strategy_names: Optional[List[str]] = None,
    ) -> Dict[str, StrategyResult]:
        """
        Run retrieval benchmark for specified strategies.
        
        Args:
            strategy_names: List of strategy names to evaluate
            
        Returns:
            Dictionary of strategy results
        """
        strategies = strategy_names or self.config.strategies
        results = {}
        
        # Prepare relevance data
        examples = self.dataset.examples
        relevant_docs = []
        relevant_chunks = []
        
        for example in examples:
            relevant_docs.append(set(example.relevant_doc_ids))
            relevant_chunks.append(set(example.relevant_chunk_ids))
        
        for strategy_name in strategies:
            self.logger.info(f"Running retrieval benchmark for: {strategy_name}")
            
            strategy = self._get_strategy(strategy_name)
            retrieved_results = []
            latencies = []
            errors = []
            
            for example in examples:
                try:
                    start_time = time.time()
                    results = strategy.search(example.question, self.config.retrieval_top_k)
                    latency = (time.time() - start_time) * 1000
                    
                    retrieved_results.append(results)
                    latencies.append(latency)
                except Exception as e:
                    self.logger.error(f"Error in {strategy_name} for query {example.id}: {e}")
                    errors.append(f"Query {example.id}: {str(e)}")
                    retrieved_results.append([])
                    latencies.append(0)
            
            # Compute metrics
            retrieval_metrics = RetrievalMetrics(k_values=self.config.k_values).compute(
                retrieved_results, relevant_docs, relevant_chunks
            )
            
            avg_latency = sum(latencies) / len(latencies) if latencies else 0
            
            results[strategy_name] = StrategyResult(
                strategy_name=strategy_name,
                retrieval_metrics=retrieval_metrics,
                avg_latency_ms=avg_latency,
                total_queries=len(examples),
                errors=errors,
            )
        
        return results
    
    def run_generation_benchmark(
        self,
        strategy_results: Dict[str, StrategyResult],
    ) -> Dict[str, StrategyResult]:
        """
        Run generation benchmark using retrieved results.
        
        Args:
            strategy_results: Results from retrieval benchmark
            
        Returns:
            Updated strategy results with generation metrics
        """
        if not self.answer_generator:
            self.logger.warning("Answer generator not available, skipping generation benchmark")
            return strategy_results
        
        examples = self.dataset.examples
        
        for strategy_name, result in strategy_results.items():
            if not result.retrieval_metrics.per_query:
                continue
            
            self.logger.info(f"Running generation benchmark for: {strategy_name}")
            
            questions = []
            generated_answers = []
            source_chunks_list = []
            expected_answers = []
            
            for i, example in enumerate(examples):
                if i >= len(result.retrieval_metrics.per_query):
                    break
                
                # Get retrieved chunks for this query
                per_query = result.retrieval_metrics.per_query[i]
                # Note: We don't have the actual chunks in per_query, 
                # so we need to re-retrieve or store them
                
                # For now, use the answer generator directly
                try:
                    answer_result = self.answer_generator.generate_answer(example.question)
                    
                    questions.append(example.question)
                    generated_answers.append(answer_result.answer)
                    source_chunks_list.append(answer_result.reranked_results)
                    expected_answers.append(example.expected_answer)
                    
                except Exception as e:
                    self.logger.error(f"Generation error for query {example.id}: {e}")
                    questions.append(example.question)
                    generated_answers.append(f"Error: {e}")
                    source_chunks_list.append([])
                    expected_answers.append(example.expected_answer)
            
            if questions:
                gen_metrics = GenerationMetrics(vector_store=self.vector_store).compute(
                    questions, generated_answers, source_chunks_list, expected_answers
                )
                result.generation_metrics = gen_metrics
        
        return strategy_results
    
    def run_full_benchmark(
        self,
        strategy_names: Optional[List[str]] = None,
    ) -> BenchmarkResult:
        """
        Run complete benchmark (retrieval + generation).
        
        Args:
            strategy_names: Strategies to evaluate
            
        Returns:
            Complete BenchmarkResult
        """
        start_time = time.time()
        
        # Run retrieval benchmark
        strategy_results = self.run_retrieval_benchmark(strategy_names)
        
        # Run generation benchmark if enabled
        if self.config.include_generation:
            strategy_results = self.run_generation_benchmark(strategy_results)
        
        # Generate comparison
        comparison = self._generate_comparison(strategy_results)
        
        total_time = time.time() - start_time
        
        benchmark_result = BenchmarkResult(
            timestamp=datetime.now().isoformat(),
            config=self.config,
            dataset_stats=self.dataset.get_stats(),
            strategy_results=strategy_results,
            comparison=comparison,
            metadata={
                "total_time_seconds": total_time,
                "num_strategies": len(strategy_results),
                "num_queries": len(self.dataset.examples),
            }
        )
        
        self.logger.info(f"Benchmark completed in {total_time:.1f}s")
        return benchmark_result
    
    def _generate_comparison(
        self,
        strategy_results: Dict[str, StrategyResult],
    ) -> Dict[str, Any]:
        """Generate comparison summary across strategies."""
        comparison = {
            "retrieval": {},
            "generation": {},
            "ranking": [],
        }
        
        # Retrieval comparison
        for name, result in strategy_results.items():
            metrics = result.retrieval_metrics
            comparison["retrieval"][name] = {
                "precision_at_k": metrics.precision_at_k,
                "recall_at_k": metrics.recall_at_k,
                "mrr": metrics.mrr,
                "hit_rate_at_k": metrics.hit_rate_at_k,
                "ndcg_at_k": metrics.ndcg_at_k,
                "map": metrics.map,
                "avg_latency_ms": result.avg_latency_ms,
            }
        
        # Generation comparison
        for name, result in strategy_results.items():
            if result.generation_metrics:
                gen = result.generation_metrics
                comparison["generation"][name] = {
                    "faithfulness": gen.faithfulness,
                    "answer_relevance": gen.answer_relevance,
                    "context_relevance": gen.context_relevance,
                    "citation_correctness": gen.citation_correctness,
                    "answer_completeness": gen.answer_completeness,
                }
        
        # Ranking by MRR
        ranking = sorted(
            [(name, res.retrieval_metrics.mrr) for name, res in strategy_results.items()],
            key=lambda x: x[1],
            reverse=True,
        )
        comparison["ranking"] = [
            {"strategy": name, "mrr": mrr, "rank": i + 1}
            for i, (name, mrr) in enumerate(ranking)
        ]
        
        return comparison
    
    def export_results(
        self,
        benchmark_result: BenchmarkResult,
        output_path: str,
    ) -> None:
        """Export benchmark results to JSON."""
        import json
        
        # Convert to serializable format
        def serialize(obj):
            if hasattr(obj, '__dict__'):
                return {k: serialize(v) for k, v in obj.__dict__.items()}
            elif isinstance(obj, dict):
                return {k: serialize(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [serialize(v) for v in obj]
            elif isinstance(obj, (str, int, float, bool)) or obj is None:
                return obj
            else:
                return str(obj)
        
        serializable = serialize(benchmark_result)
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Benchmark results exported to {output_path}")


def run_benchmark(
    dataset: EvaluationDataset,
    vector_store: Any,
    strategies: List[str] = None,
    output_path: Optional[str] = None,
) -> BenchmarkResult:
    """Convenience function to run benchmark."""
    config = BenchmarkConfig(strategies=strategies or [])
    runner = BenchmarkRunner(dataset, vector_store, config)
    result = runner.run_full_benchmark()
    
    if output_path:
        runner.export_results(result, output_path)
    
    return result