"""
Generation Metrics Module for SupplyChain Copilot.
Implements metrics for evaluating generated answer quality.
"""
import logging
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Set

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..generation.citation_validator import CitationValidator, ValidationResult
from ..vectorstore.chroma_store import SearchResult


@dataclass
class GenerationMetricsResult:
    """Result of generation metrics computation."""
    faithfulness: float
    answer_relevance: float
    context_relevance: float
    citation_correctness: float
    answer_completeness: float
    per_query: List[Dict[str, Any]]


class GenerationMetrics(LoggerMixin):
    """
    Computes generation evaluation metrics.
    
    Metrics:
    - Faithfulness (answer grounded in context)
    - Answer Relevance (answer addresses question)
    - Context Relevance (context relevant to question)
    - Citation Correctness (citations valid and grounded)
    - Answer Completeness (answer covers expected information)
    """
    
    def __init__(self, vector_store: Optional[Any] = None):
        """
        Initialize generation metrics calculator.
        
        Args:
            vector_store: Vector store for citation validation
        """
        self.vector_store = vector_store
        self.citation_validator = CitationValidator(vector_store=vector_store)
        self.logger.info("GenerationMetrics initialized")
    
    def compute(
        self,
        questions: List[str],
        generated_answers: List[str],
        source_chunks_list: List[List[SearchResult]],
        expected_answers: Optional[List[str]] = None,
    ) -> GenerationMetricsResult:
        """
        Compute generation metrics for multiple queries.
        
        Args:
            questions: List of questions
            generated_answers: List of generated answers
            source_chunks_list: List of source chunks per query
            expected_answers: Optional list of expected/reference answers
            
        Returns:
            GenerationMetricsResult with all metrics
        """
        n = len(questions)
        if n != len(generated_answers) or n != len(source_chunks_list):
            raise ValueError("All input lists must have same length")
        
        per_query_results = []
        
        faithfulness_sum = 0.0
        answer_relevance_sum = 0.0
        context_relevance_sum = 0.0
        citation_correctness_sum = 0.0
        answer_completeness_sum = 0.0
        
        for i in range(n):
            question = questions[i]
            answer = generated_answers[i]
            source_chunks = source_chunks_list[i]
            expected = expected_answers[i] if expected_answers else None
            
            metrics = self._compute_single_query(
                question, answer, source_chunks, expected
            )
            metrics["query_index"] = i
            per_query_results.append(metrics)
            
            faithfulness_sum += metrics["faithfulness"]
            answer_relevance_sum += metrics["answer_relevance"]
            context_relevance_sum += metrics["context_relevance"]
            citation_correctness_sum += metrics["citation_correctness"]
            answer_completeness_sum += metrics["answer_completeness"]
        
        return GenerationMetricsResult(
            faithfulness=faithfulness_sum / n,
            answer_relevance=answer_relevance_sum / n,
            context_relevance=context_relevance_sum / n,
            citation_correctness=citation_correctness_sum / n,
            answer_completeness=answer_completeness_sum / n,
            per_query=per_query_results,
        )
    
    def _compute_single_query(
        self,
        question: str,
        answer: str,
        source_chunks: List[SearchResult],
        expected_answer: Optional[str] = None,
    ) -> Dict[str, float]:
        """Compute metrics for a single query."""
        # 1. Faithfulness: Is answer grounded in context?
        faithfulness = self._compute_faithfulness(answer, source_chunks)
        
        # 2. Answer Relevance: Does answer address the question?
        answer_relevance = self._compute_answer_relevance(question, answer)
        
        # 3. Context Relevance: Is retrieved context relevant to question?
        context_relevance = self._compute_context_relevance(question, source_chunks)
        
        # 4. Citation Correctness: Are citations valid and grounded?
        citation_correctness = self._compute_citation_correctness(answer, source_chunks)
        
        # 5. Answer Completeness: Does answer cover expected information?
        answer_completeness = self._compute_answer_completeness(
            answer, expected_answer, source_chunks
        ) if expected_answer else 1.0
        
        return {
            "faithfulness": faithfulness,
            "answer_relevance": answer_relevance,
            "context_relevance": context_relevance,
            "citation_correctness": citation_correctness,
            "answer_completeness": answer_completeness,
        }
    
    def _compute_faithfulness(
        self,
        answer: str,
        source_chunks: List[SearchResult],
    ) -> float:
        """
        Compute faithfulness: proportion of answer claims supported by context.
        Simplified: check if cited content matches source chunks.
        """
        if not answer or not source_chunks:
            return 0.0
        
        # Use citation validator
        validation = self.citation_validator.validate_answer(answer, source_chunks)
        
        # Faithfulness based on groundedness score
        return validation.groundedness_score
    
    def _compute_answer_relevance(
        self,
        question: str,
        answer: str,
    ) -> float:
        """
        Compute answer relevance: semantic similarity between question and answer.
        Simplified: keyword overlap between question and answer.
        """
        if not question or not answer:
            return 0.0
        
        # Extract keywords (non-stopwords)
        question_words = self._extract_keywords(question)
        answer_words = self._extract_keywords(answer)
        
        if not question_words:
            return 0.5  # Neutral if no keywords
        
        # Jaccard similarity
        intersection = len(question_words & answer_words)
        union = len(question_words | answer_words)
        
        return intersection / union if union > 0 else 0.0
    
    def _compute_context_relevance(
        self,
        question: str,
        source_chunks: List[SearchResult],
    ) -> float:
        """
        Compute context relevance: average relevance of retrieved chunks to question.
        """
        if not source_chunks:
            return 0.0
        
        # Use retrieval scores as proxy for relevance
        scores = [chunk.score for chunk in source_chunks]
        return sum(scores) / len(scores) if scores else 0.0
    
    def _compute_citation_correctness(
        self,
        answer: str,
        source_chunks: List[SearchResult],
    ) -> float:
        """
        Compute citation correctness: fraction of citations that are valid.
        """
        if not answer:
            return 0.0
        
        validation = self.citation_validator.validate_answer(answer, source_chunks)
        
        total_citations = len(validation.citations)
        if total_citations == 0:
            # No citations - check if answer claims need them
            return 0.5  # Neutral
        
        valid_citations = len(validation.validated_citations)
        return valid_citations / total_citations
    
    def _compute_answer_completeness(
        self,
        answer: str,
        expected_answer: str,
        source_chunks: List[SearchResult],
    ) -> float:
        """
        Compute answer completeness: coverage of expected information.
        Simplified: keyword overlap with expected answer.
        """
        if not expected_answer:
            return 1.0
        
        expected_keywords = self._extract_keywords(expected_answer)
        answer_keywords = self._extract_keywords(answer)
        
        if not expected_keywords:
            return 1.0
        
        # Recall: how many expected keywords appear in answer
        covered = len(expected_keywords & answer_keywords)
        return covered / len(expected_keywords)
    
    def _extract_keywords(self, text: str) -> Set[str]:
        """Extract keywords from text (simple implementation)."""
        # Remove punctuation, lowercase, split
        words = re.findall(r'\b\w+\b', text.lower())
        
        # Filter stopwords (simplified)
        stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this',
            'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
            'what', 'how', 'when', 'where', 'why', 'who', 'which'
        }
        
        return {w for w in words if w not in stopwords and len(w) > 2}


def compute_generation_metrics(
    questions: List[str],
    generated_answers: List[str],
    source_chunks_list: List[List[SearchResult]],
    expected_answers: Optional[List[str]] = None,
    vector_store: Optional[Any] = None,
) -> GenerationMetricsResult:
    """Convenience function to compute generation metrics."""
    metrics = GenerationMetrics(vector_store=vector_store)
    return metrics.compute(questions, generated_answers, source_chunks_list, expected_answers)