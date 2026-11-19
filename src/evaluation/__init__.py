"""
Evaluation Module for SupplyChain Copilot.
Provides dataset management, retrieval metrics, generation metrics, and benchmarking.
"""
from .dataset import EvaluationDataset, EvaluationExample, create_evaluation_dataset
from .retrieval_metrics import RetrievalMetrics, RetrievalMetricsResult, compute_retrieval_metrics
from .generation_metrics import GenerationMetrics, GenerationMetricsResult, compute_generation_metrics
from .benchmark import (
    BenchmarkConfig,
    StrategyResult,
    BenchmarkResult,
    BenchmarkRunner,
    run_benchmark,
)

__all__ = [
    # Dataset
    "EvaluationDataset",
    "EvaluationExample",
    "create_evaluation_dataset",
    # Retrieval Metrics
    "RetrievalMetrics",
    "RetrievalMetricsResult",
    "compute_retrieval_metrics",
    # Generation Metrics
    "GenerationMetrics",
    "GenerationMetricsResult",
    "compute_generation_metrics",
    # Benchmark
    "BenchmarkConfig",
    "StrategyResult",
    "BenchmarkResult",
    "BenchmarkRunner",
    "run_benchmark",
]