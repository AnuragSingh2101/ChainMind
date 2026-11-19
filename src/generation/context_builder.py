"""
Context Construction Module for SupplyChain Copilot.
Builds optimized context from retrieved chunks for LLM generation.
"""
import logging
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..vectorstore.chroma_store import SearchResult, TextChunk
from ..processing.chunking import TextChunk as ProcessingTextChunk


@dataclass
class ContextConfig:
    """Configuration for context construction."""
    max_context_length: int = 4096
    max_chunks: int = 5
    prioritize_by_score: bool = True
    deduplicate_threshold: float = 0.9
    include_metadata: bool = True
    citation_format: str = "[Document: {filename}, Page: {page}]"


@dataclass
class ContextResult:
    """Result of context construction."""
    context_text: str
    chunks_used: List[SearchResult]
    total_tokens: int
    total_chars: int
    citations: List[str]
    truncated: bool


class ContextBuilder(LoggerMixin):
    """
    Builds LLM-ready context from retrieved chunks.
    
    Features:
    - Token budget management
    - Deduplication of similar chunks
    - Score-based prioritization
    - Citation formatting
    - Metadata inclusion
    """
    
    def __init__(self, config: Optional[ContextConfig] = None):
        """
        Initialize context builder.
        
        Args:
            config: Context construction configuration
        """
        settings = get_settings()
        ctx_cfg = settings.context
        
        self.config = config or ContextConfig(
            max_context_length=ctx_cfg.max_context_length,
            max_chunks=ctx_cfg.max_chunks,
            prioritize_by_score=ctx_cfg.prioritize_by_score,
            deduplicate_threshold=ctx_cfg.deduplicate_threshold,
            include_metadata=ctx_cfg.include_metadata,
            citation_format=ctx_cfg.citation_format,
        )
        
        self.logger.info(
            f"ContextBuilder initialized: max_len={self.config.max_context_length}, "
            f"max_chunks={self.config.max_chunks}, "
            f"dedup_threshold={self.config.deduplicate_threshold}"
        )
    
    def build_context(
        self,
        results: List[SearchResult],
        max_length: Optional[int] = None,
        max_chunks: Optional[int] = None,
    ) -> ContextResult:
        """
        Build context from search results.
        
        Args:
            results: List of SearchResult objects
            max_length: Override max context length
            max_chunks: Override max chunks
            
        Returns:
            ContextResult with formatted context and metadata
        """
        if not results:
            return ContextResult(
                context_text="",
                chunks_used=[],
                total_tokens=0,
                total_chars=0,
                citations=[],
                truncated=False,
            )
        
        max_length = max_length or self.config.max_context_length
        max_chunks = max_chunks or self.config.max_chunks
        
        # Step 1: Deduplicate similar chunks
        deduplicated = self._deduplicate_chunks(results)
        self.logger.debug(f"Deduplicated {len(results)} -> {len(deduplicated)} chunks")
        
        # Step 2: Prioritize by score if enabled
        if self.config.prioritize_by_score:
            deduplicated.sort(key=lambda x: x.score, reverse=True)
        
        # Step 3: Select top chunks within budget
        selected_chunks = self._select_chunks(deduplicated, max_length, max_chunks)
        
        # Step 4: Build context text with citations
        context_text, citations = self._format_context(selected_chunks)
        
        # Calculate stats
        total_chars = sum(len(chunk.chunk.text) for chunk in selected_chunks)
        total_tokens = total_chars // 4  # Rough estimate
        truncated = len(selected_chunks) < len(deduplicated)
        
        result = ContextResult(
            context_text=context_text,
            chunks_used=selected_chunks,
            total_tokens=total_tokens,
            total_chars=total_chars,
            citations=citations,
            truncated=truncated,
        )
        
        self.logger.info(
            f"Built context: {len(selected_chunks)} chunks, "
            f"{total_chars} chars, {total_tokens} tokens, "
            f"truncated={truncated}"
        )
        
        return result
    
    def _deduplicate_chunks(self, results: List[SearchResult]) -> List[SearchResult]:
        """
        Remove duplicate or near-duplicate chunks.
        
        Uses simple text similarity (Jaccard on word sets).
        """
        if len(results) <= 1:
            return results
        
        unique = []
        seen_texts = []
        
        for result in results:
            text = result.chunk.text.strip()
            if not text:
                continue
            
            # Check similarity with already selected
            is_duplicate = False
            text_words = set(text.lower().split())
            
            for seen_text in seen_texts:
                seen_words = set(seen_text.lower().split())
                
                if not text_words or not seen_words:
                    continue
                
                # Jaccard similarity
                intersection = len(text_words & seen_words)
                union = len(text_words | seen_words)
                similarity = intersection / union if union > 0 else 0
                
                if similarity >= self.config.deduplicate_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique.append(result)
                seen_texts.append(text)
        
        return unique
    
    def _select_chunks(
        self,
        results: List[SearchResult],
        max_length: int,
        max_chunks: int,
    ) -> List[SearchResult]:
        """Select chunks within token budget."""
        selected = []
        current_length = 0
        
        for result in results:
            if len(selected) >= max_chunks:
                break
            
            chunk_text = result.chunk.text
            chunk_length = len(chunk_text)
            
            # Add citation overhead estimate
            citation_overhead = 50
            
            if current_length + chunk_length + citation_overhead > max_length:
                if not selected:  # Always include at least one chunk
                    selected.append(result)
                break
            
            selected.append(result)
            current_length += chunk_length + citation_overhead
        
        return selected
    
    def _format_context(
        self,
        chunks: List[SearchResult],
    ) -> Tuple[str, List[str]]:
        """
        Format chunks into context text with citations.
        
        Returns:
            Tuple of (context_text, citations_list)
        """
        if not chunks:
            return "", []
        
        context_parts = []
        citations = []
        
        for i, result in enumerate(chunks):
            chunk = result.chunk
            
            # Build citation
            page_str = f", Page: {chunk.page_number}" if chunk.page_number else ""
            section_str = f", Section: {chunk.section}" if chunk.section else ""
            
            citation = self.config.citation_format.format(
                filename=chunk.filename,
                page=chunk.page_number or "N/A",
            )
            
            if self.config.include_metadata and (chunk.page_number or chunk.section):
                citation = citation.rstrip("]") + f"{page_str}{section_str}]"
            
            citations.append(citation)
            
            # Format chunk with citation
            chunk_header = f"[Source {i+1}: {chunk.filename}"
            if chunk.page_number:
                chunk_header += f", Page {chunk.page_number}"
            if chunk.section:
                chunk_header += f", Section: {chunk.section}"
            chunk_header += "]"
            
            context_parts.append(f"{chunk_header}\n{chunk.text}\n")
        
        context_text = "\n".join(context_parts)
        
        return context_text, citations
    
    def build_context_with_window(
        self,
        results: List[SearchResult],
        query: str,
        window_size: int = 1,
    ) -> ContextResult:
        """
        Build context with surrounding chunks for better continuity.
        
        Args:
            results: Search results
            query: Original query (for reference)
            window_size: Number of adjacent chunks to include
            
        Returns:
            ContextResult
        """
        if not results:
            return ContextResult(
                context_text="",
                chunks_used=[],
                total_tokens=0,
                total_chars=0,
                citations=[],
                truncated=False,
            )
        
        # Group by document and page to find adjacent chunks
        doc_page_groups = {}
        for result in results:
            chunk = result.chunk
            key = (chunk.document_id, chunk.page_number or 0)
            if key not in doc_page_groups:
                doc_page_groups[key] = []
            doc_page_groups[key].append(result)
        
        # For each group, sort by chunk_index and expand with window
        expanded_chunks = []
        seen_chunk_ids = set()
        
        for group in doc_page_groups.values():
            group.sort(key=lambda x: x.chunk.chunk_index)
            
            for i, result in enumerate(group):
                if result.chunk.chunk_id in seen_chunk_ids:
                    continue
                
                # Add window around this chunk
                start = max(0, i - window_size)
                end = min(len(group), i + window_size + 1)
                
                for j in range(start, end):
                    neighbor = group[j]
                    if neighbor.chunk.chunk_id not in seen_chunk_ids:
                        expanded_chunks.append(neighbor)
                        seen_chunk_ids.add(neighbor.chunk.chunk_id)
        
        # Sort by original score
        expanded_chunks.sort(key=lambda x: x.score, reverse=True)
        
        return self.build_context(expanded_chunks)


def create_context_builder(
    max_context_length: int = 4096,
    max_chunks: int = 5,
    deduplicate_threshold: float = 0.9,
    citation_format: str = "[Document: {filename}, Page: {page}]",
) -> ContextBuilder:
    """Create a ContextBuilder instance."""
    config = ContextConfig(
        max_context_length=max_context_length,
        max_chunks=max_chunks,
        deduplicate_threshold=deduplicate_threshold,
        citation_format=citation_format,
    )
    return ContextBuilder(config)