"""
Answer Generation Module for SupplyChain Copilot.
Orchestrates retrieval, context building, and LLM generation.
"""
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..retrieval import HybridSearch, create_hybrid_search
from ..retrieval.reranker import create_reranker, CrossEncoderReranker
from ..generation.context_builder import ContextBuilder, create_context_builder
from ..generation.llm_client import (
    BaseLLMClient,
    GenerationResult,
    create_llm_client,
    LLMClientManager,
)
from ..generation.prompt_templates import PromptBuilder, get_prompt_builder
from ..vectorstore.chroma_store import SearchResult


@dataclass
class GenerationConfig:
    """Configuration for answer generation."""
    use_reranking: bool = True
    retrieval_top_k: int = 10
    rerank_top_k: int = 5
    context_max_length: int = 4096
    context_max_chunks: int = 5
    backend: str = "gemini"
    extractive_fallback: bool = True
    min_relevance_score: float = 0.3


@dataclass
class AnswerResult:
    """Complete answer generation result."""
    question: str
    answer: str
    citations: List[str]
    source_chunks: List[SearchResult]
    generation_result: GenerationResult
    retrieval_results: List[SearchResult]
    reranked_results: List[SearchResult]
    context_used: str
    confidence: float
    mode: str  # "generative", "extractive", "insufficient_context"
    metadata: Dict[str, Any] = field(default_factory=dict)


class AnswerGenerator(LoggerMixin):
    """
    Main answer generation pipeline.
    
    Pipeline:
    1. Hybrid retrieval (semantic + BM25)
    2. Optional reranking
    3. Context construction
    4. LLM generation (with fallback)
    5. Citation validation
    """
    
    def __init__(self, config: Optional[GenerationConfig] = None):
        """
        Initialize answer generator.
        
        Args:
            config: Generation configuration
        """
        settings = get_settings()
        gen_cfg = settings.generation
        
        self.config = config or GenerationConfig(
            use_reranking=gen_cfg.generation.get("reranking", {}).get("enabled", True) if hasattr(gen_cfg, 'generation') else True,
            backend=gen_cfg.backend,
        )
        
        # Initialize components
        self.hybrid_search = create_hybrid_search()
        self.reranker = create_reranker() if self.config.use_reranking else None
        self.context_builder = create_context_builder(
            max_context_length=self.config.context_max_length,
            max_chunks=self.config.context_max_chunks,
        )
        self.llm_manager = LLMClientManager()
        self.prompt_builder = get_prompt_builder()
        
        self.logger.info(
            f"AnswerGenerator initialized: backend={self.config.backend}, "
            f"reranking={self.config.use_reranking}, "
            f"retrieval_top_k={self.config.retrieval_top_k}"
        )
    
    def generate_answer(
        self,
        question: str,
        filter_metadata: Optional[Dict[str, Any]] = None,
        backend: Optional[str] = None,
        use_reranking: Optional[bool] = None,
    ) -> AnswerResult:
        """
        Generate answer for a question.
        
        Args:
            question: User question
            filter_metadata: Optional metadata filter for retrieval
            backend: Override LLM backend
            use_reranking: Override reranking setting
            
        Returns:
            AnswerResult with answer, citations, and metadata
        """
        if not question or not question.strip():
            return self._empty_result(question, "Empty question provided")
        
        self.logger.info(f"Generating answer for: {question[:100]}...")
        
        # Step 1: Hybrid retrieval
        retrieval_results = self.hybrid_search.search(
            query=question,
            top_k=self.config.retrieval_top_k,
            filter_metadata=filter_metadata,
        )
        
        if not retrieval_results:
            return self._empty_result(
                question,
                "No relevant documents found in the knowledge base.",
                retrieval_results=[],
            )
        
        # Step 2: Reranking (optional)
        rerank_enabled = use_reranking if use_reranking is not None else self.config.use_reranking
        reranked_results = retrieval_results
        
        if rerank_enabled and self.reranker and self.reranker.is_available():
            reranked_results = self.reranker.rerank(
                query=question,
                results=retrieval_results,
                top_k=self.config.rerank_top_k,
            )
            self.logger.debug(f"Reranked {len(retrieval_results)} -> {len(reranked_results)} results")
        else:
            # Limit to rerank_top_k
            reranked_results = retrieval_results[:self.config.rerank_top_k]
            for i, r in enumerate(reranked_results):
                r.rank = i + 1
        
        # Check relevance threshold
        top_score = reranked_results[0].score if reranked_results else 0
        if top_score < self.config.min_relevance_score:
            self.logger.warning(f"Low relevance score: {top_score:.3f}")
            return self._empty_result(
                question,
                "The available documents do not provide enough information to answer this question confidently.",
                retrieval_results=retrieval_results,
                reranked_results=reranked_results,
                confidence=top_score,
            )
        
        # Step 3: Context construction
        context_result = self.context_builder.build_context(reranked_results)
        
        if not context_result.context_text.strip():
            return self._empty_result(
                question,
                "Unable to construct context from retrieved documents.",
                retrieval_results=retrieval_results,
                reranked_results=reranked_results,
            )
        
        # Step 4: LLM Generation
        backend_to_use = backend or self.config.backend
        generation_result = self._generate_with_llm(
            question=question,
            context=context_result.context_text,
            backend=backend_to_use,
        )
        
        # Step 5: Post-process answer
        answer = generation_result.text.strip()
        
        # Determine mode
        if "extractive" in generation_result.model.lower():
            mode = "extractive"
        elif "insufficient" in answer.lower() or "do not provide" in answer.lower():
            mode = "insufficient_context"
        else:
            mode = "generative"
        
        # Calculate confidence based on retrieval scores and generation
        confidence = self._calculate_confidence(reranked_results, generation_result)
        
        result = AnswerResult(
            question=question,
            answer=answer,
            citations=context_result.citations,
            source_chunks=context_result.chunks_used,
            generation_result=generation_result,
            retrieval_results=retrieval_results,
            reranked_results=reranked_results,
            context_used=context_result.context_text,
            confidence=confidence,
            mode=mode,
            metadata={
                "retrieval_count": len(retrieval_results),
                "reranked_count": len(reranked_results),
                "context_chunks": len(context_result.chunks_used),
                "context_tokens": context_result.total_tokens,
                "top_relevance_score": top_score,
                "llm_model": generation_result.model,
                "llm_usage": generation_result.usage,
            }
        )
        
        self.logger.info(
            f"Answer generated: mode={mode}, confidence={confidence:.2f}, "
            f"citations={len(context_result.citations)}"
        )
        
        return result
    
    def _generate_with_llm(
        self,
        question: str,
        context: str,
        backend: str,
    ) -> GenerationResult:
        """Generate answer using LLM."""
        # Build prompt
        prompt_data = self.prompt_builder.build_qa_prompt(context, question)
        
        # Get LLM client
        client = self.llm_manager.get_client(backend)
        
        try:
            return client.generate(
                prompt=prompt_data["user"],
                system_prompt=prompt_data["system"],
            )
        except Exception as e:
            self.logger.error(f"LLM generation failed with {backend}: {e}")
            
            # Try extractive fallback
            if self.config.extractive_fallback and backend != "extractive":
                self.logger.info("Falling back to extractive mode")
                extractive_client = self.llm_manager.get_client("extractive")
                return extractive_client.generate(prompt_data["user"], prompt_data["system"])
            
            # Last resort: return error message
            return GenerationResult(
                text=f"Error generating answer: {str(e)}",
                model="error",
                usage={},
                metadata={"error": str(e)},
            )
    
    def _calculate_confidence(
        self,
        reranked_results: List[SearchResult],
        generation_result: GenerationResult,
    ) -> float:
        """Calculate confidence score for the answer."""
        if not reranked_results:
            return 0.0
        
        # Base confidence from top retrieval score
        top_score = reranked_results[0].score
        
        # Adjust based on number of relevant chunks
        num_chunks = len([r for r in reranked_results if r.score > 0.3])
        chunk_factor = min(1.0, num_chunks / 3.0)  # Max at 3+ chunks
        
        # Adjust for generation mode
        mode_factor = 1.0
        if "extractive" in generation_result.model.lower():
            mode_factor = 0.8  # Lower confidence for extractive
        elif "error" in generation_result.model.lower():
            mode_factor = 0.1
        
        confidence = top_score * chunk_factor * mode_factor
        return min(1.0, max(0.0, confidence))
    
    def _empty_result(
        self,
        question: str,
        message: str,
        retrieval_results: List[SearchResult] = None,
        reranked_results: List[SearchResult] = None,
        confidence: float = 0.0,
    ) -> AnswerResult:
        """Create empty/insufficient context result."""
        return AnswerResult(
            question=question,
            answer=message,
            citations=[],
            source_chunks=[],
            generation_result=GenerationResult(
                text=message,
                model="none",
                usage={},
                metadata={"reason": message},
            ),
            retrieval_results=retrieval_results or [],
            reranked_results=reranked_results or [],
            context_used="",
            confidence=confidence,
            mode="insufficient_context",
        )
    
    def generate_extractive_answer(
        self,
        question: str,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> AnswerResult:
        """
        Generate extractive answer (passages only, no LLM).
        
        Args:
            question: User question
            filter_metadata: Optional metadata filter
            
        Returns:
            AnswerResult with extracted passages
        """
        # Retrieve
        retrieval_results = self.hybrid_search.search(
            query=question,
            top_k=self.config.retrieval_top_k,
            filter_metadata=filter_metadata,
        )
        
        if not retrieval_results:
            return self._empty_result(question, "No relevant documents found.")
        
        # Rerank if available
        if self.reranker and self.reranker.is_available():
            reranked_results = self.reranker.rerank(
                query=question,
                results=retrieval_results,
                top_k=self.config.rerank_top_k,
            )
        else:
            reranked_results = retrieval_results[:self.config.rerank_top_k]
        
        # Build context
        context_result = self.context_builder.build_context(reranked_results)
        
        # Format extractive answer
        passages = []
        for i, chunk in enumerate(context_result.chunks_used):
            citation = context_result.citations[i] if i < len(context_result.citations) else ""
            passages.append(f"Passage {i+1} {citation}:\n{chunk.chunk.text}")
        
        answer = "Relevant passages from the documents:\n\n" + "\n\n".join(passages)
        
        if not passages:
            answer = "The available documents do not provide enough information to answer this question."
        
        return AnswerResult(
            question=question,
            answer=answer,
            citations=context_result.citations,
            source_chunks=context_result.chunks_used,
            generation_result=GenerationResult(
                text=answer,
                model="extractive",
                usage={},
                metadata={},
            ),
            retrieval_results=retrieval_results,
            reranked_results=reranked_results,
            context_used=context_result.context_text,
            confidence=reranked_results[0].score if reranked_results else 0.0,
            mode="extractive",
        )
    
    def compare_documents(
        self,
        question: str,
        document_ids: List[str],
    ) -> AnswerResult:
        """
        Compare information across specific documents.
        
        Args:
            question: Comparison question
            document_ids: List of document IDs to compare
            
        Returns:
            AnswerResult with comparison
        """
        # Filter by document IDs
        filter_metadata = {"document_id": {"$in": document_ids}}
        
        # Use comparison prompt
        retrieval_results = self.hybrid_search.search(
            query=question,
            top_k=self.config.retrieval_top_k * 2,  # More results for comparison
            filter_metadata=filter_metadata,
        )
        
        if not retrieval_results:
            return self._empty_result(question, "No relevant content found in specified documents.")
        
        # Rerank
        if self.reranker and self.reranker.is_available():
            reranked_results = self.reranker.rerank(
                query=question,
                results=retrieval_results,
                top_k=self.config.rerank_top_k * 2,
            )
        else:
            reranked_results = retrieval_results[:self.config.rerank_top_k * 2]
        
        # Build context
        context_result = self.context_builder.build_context(
            reranked_results,
            max_chunks=self.config.context_max_chunks * 2,
        )
        
        # Generate with comparison prompt
        prompt_data = self.prompt_builder.build_comparison_prompt(
            context_result.context_text,
            question,
        )
        
        client = self.llm_manager.get_client(self.config.backend)
        generation_result = client.generate(
            prompt=prompt_data["user"],
            system_prompt=prompt_data["system"],
        )
        
        return AnswerResult(
            question=question,
            answer=generation_result.text.strip(),
            citations=context_result.citations,
            source_chunks=context_result.chunks_used,
            generation_result=generation_result,
            retrieval_results=retrieval_results,
            reranked_results=reranked_results,
            context_used=context_result.context_text,
            confidence=reranked_results[0].score if reranked_results else 0.0,
            mode="comparison",
            metadata={"document_ids": document_ids},
        )


def create_answer_generator(
    backend: str = "gemini",
    use_reranking: bool = True,
    retrieval_top_k: int = 10,
    rerank_top_k: int = 5,
) -> AnswerGenerator:
    """Create an AnswerGenerator instance."""
    config = GenerationConfig(
        backend=backend,
        use_reranking=use_reranking,
        retrieval_top_k=retrieval_top_k,
        rerank_top_k=rerank_top_k,
    )
    return AnswerGenerator(config)