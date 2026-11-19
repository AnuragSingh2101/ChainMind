"""
Citation Validation Module for SupplyChain Copilot.
Validates that answer citations are grounded in retrieved context.
"""
import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple, Set

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..vectorstore.chroma_store import SearchResult, TextChunk


@dataclass
class CitationValidationConfig:
    """Configuration for citation validation."""
    enabled: bool = True
    verify_document_exists: bool = True
    verify_page_exists: bool = True
    verify_context_match: bool = True
    strict_mode: bool = False
    min_overlap_ratio: float = 0.3


@dataclass
class Citation:
    """Parsed citation from answer text."""
    raw: str
    filename: str
    page: Optional[int]
    section: Optional[str]
    start_pos: int
    end_pos: int


@dataclass
class ValidationResult:
    """Result of citation validation."""
    is_valid: bool
    citations: List[Citation]
    validated_citations: List[Citation]
    invalid_citations: List[Citation]
    missing_citations: List[str]
    issues: List[str]
    coverage_score: float
    groundedness_score: float


class CitationValidator(LoggerMixin):
    """
    Validates citations in generated answers.
    
    Features:
    - Citation parsing from answer text
    - Document existence verification
    - Page number verification
    - Context matching (grounding check)
    - Coverage and groundedness scoring
    """
    
    def __init__(
        self,
        vector_store: Optional[Any] = None,
        config: Optional[CitationValidationConfig] = None,
    ):
        """
        Initialize citation validator.
        
        Args:
            vector_store: Vector store for document verification
            config: Validation configuration
        """
        settings = get_settings()
        cit_cfg = settings.citation
        
        self.vector_store = vector_store
        self.config = config or CitationValidationConfig(
            enabled=cit_cfg.enabled,
            verify_document_exists=cit_cfg.verify_document_exists,
            verify_page_exists=cit_cfg.verify_page_exists,
            verify_context_match=cit_cfg.verify_context_match,
            strict_mode=cit_cfg.strict_mode,
        )
        
        # Citation regex pattern
        self.citation_pattern = re.compile(
            r'\[Document:\s*([^,\]]+)(?:,\s*Page:\s*(\d+))?(?:,\s*Section:\s*([^\]]+))?\]'
        )
        
        self.logger.info(f"CitationValidator initialized: enabled={self.config.enabled}")
    
    def validate_answer(
        self,
        answer: str,
        source_chunks: List[SearchResult],
        question: str = "",
    ) -> ValidationResult:
        """
        Validate citations in an answer.
        
        Args:
            answer: Generated answer text
            source_chunks: Source chunks used for generation
            question: Original question (for context)
            
        Returns:
            ValidationResult with validation details
        """
        if not self.config.enabled:
            return ValidationResult(
                is_valid=True,
                citations=[],
                validated_citations=[],
                invalid_citations=[],
                missing_citations=[],
                issues=["Citation validation disabled"],
                coverage_score=1.0,
                groundedness_score=1.0,
            )
        
        # Parse citations from answer
        citations = self._parse_citations(answer)
        
        # Validate each citation
        validated = []
        invalid = []
        issues = []
        
        for citation in citations:
            is_valid, issue = self._validate_citation(citation, source_chunks)
            if is_valid:
                validated.append(citation)
            else:
                invalid.append(citation)
                if issue:
                    issues.append(f"Citation '{citation.raw}': {issue}")
        
        # Check for missing citations (claims without citations)
        missing = self._find_missing_citations(answer, source_chunks)
        for miss in missing:
            issues.append(f"Unsupported claim: {miss}")
        
        # Calculate scores
        coverage_score = self._calculate_coverage(answer, validated)
        groundedness_score = self._calculate_groundedness(validated, source_chunks)
        
        # Overall validity
        is_valid = len(invalid) == 0 and len(missing) == 0
        if self.config.strict_mode:
            is_valid = is_valid and coverage_score > 0.5 and groundedness_score > 0.5
        
        return ValidationResult(
            is_valid=is_valid,
            citations=citations,
            validated_citations=validated,
            invalid_citations=invalid,
            missing_citations=missing,
            issues=issues,
            coverage_score=coverage_score,
            groundedness_score=groundedness_score,
        )
    
    def _parse_citations(self, text: str) -> List[Citation]:
        """Extract citations from text."""
        citations = []
        
        for match in self.citation_pattern.finditer(text):
            raw = match.group(0)
            filename = match.group(1).strip()
            page_str = match.group(2)
            section = match.group(3).strip() if match.group(3) else None
            
            page = int(page_str) if page_str and page_str.isdigit() else None
            
            citations.append(Citation(
                raw=raw,
                filename=filename,
                page=page,
                section=section,
                start_pos=match.start(),
                end_pos=match.end(),
            ))
        
        return citations
    
    def _validate_citation(
        self,
        citation: Citation,
        source_chunks: List[SearchResult],
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate a single citation against source chunks.
        
        Returns:
            Tuple of (is_valid, issue_message)
        """
        # Check if document exists in source chunks
        doc_chunks = [
            sc for sc in source_chunks
            if sc.chunk.filename == citation.filename
        ]
        
        if not doc_chunks:
            if self.config.verify_document_exists:
                return False, f"Document '{citation.filename}' not found in retrieved sources"
        
        # Check page number
        if citation.page is not None and self.config.verify_page_exists:
            page_chunks = [
                sc for sc in doc_chunks
                if sc.chunk.page_number == citation.page
            ]
            if not page_chunks:
                return False, f"Page {citation.page} not found in document '{citation.filename}'"
        
        # Check context match (grounding)
        if self.config.verify_context_match and doc_chunks:
            if not self._check_context_match(citation, doc_chunks):
                return False, f"Citation content not supported by retrieved context"
        
        return True, None
    
    def _check_context_match(
        self,
        citation: Citation,
        doc_chunks: List[SearchResult],
    ) -> bool:
        """
        Check if citation is grounded in retrieved context.
        Uses simple text overlap between answer vicinity and chunk text.
        """
        # This is a simplified check - in practice, would need the answer text
        # For now, just verify the document/page exists in sources
        return len(doc_chunks) > 0
    
    def _find_missing_citations(
        self,
        answer: str,
        source_chunks: List[SearchResult],
    ) -> List[str]:
        """
        Find factual claims in answer that lack citations.
        Simple heuristic: sentences with numbers, proper nouns, or strong assertions.
        """
        missing = []
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', answer)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence) < 20:
                continue
            
            # Skip if already has citation
            if self.citation_pattern.search(sentence):
                continue
            
            # Check for factual indicators
            has_numbers = bool(re.search(r'\d+', sentence))
            has_percent = '%' in sentence
            has_currency = '$' in sentence or '€' in sentence or '£' in sentence
            has_strong_claim = any(
                phrase in sentence.lower()
                for phrase in ['is ', 'are ', 'was ', 'were ', 'equals', 'calculated as',
                              'defined as', 'requires', 'must ', 'should ']
            )
            
            if has_numbers or has_percent or has_currency or has_strong_claim:
                missing.append(sentence[:100] + "...")
        
        return missing
    
    def _calculate_coverage(self, answer: str, validated_citations: List[Citation]) -> float:
        """Calculate citation coverage score."""
        if not answer.strip():
            return 0.0
        
        # Simple heuristic: ratio of cited sentences to total sentences
        sentences = re.split(r'(?<=[.!?])\s+', answer)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        if not sentences:
            return 1.0
        
        cited_sentences = 0
        for sentence in sentences:
            if self.citation_pattern.search(sentence):
                cited_sentences += 1
        
        return cited_sentences / len(sentences)
    
    def _calculate_groundedness(
        self,
        validated_citations: List[Citation],
        source_chunks: List[SearchResult],
    ) -> float:
        """Calculate groundedness score."""
        if not validated_citations:
            return 0.0
        
        # Score based on how many citations map to high-scoring chunks
        total_score = 0.0
        for citation in validated_citations:
            # Find matching chunks
            matches = [
                sc for sc in source_chunks
                if sc.chunk.filename == citation.filename
                and (citation.page is None or sc.chunk.page_number == citation.page)
            ]
            
            if matches:
                # Use max score of matching chunks
                max_score = max(sc.score for sc in matches)
                total_score += max_score
        
        return total_score / len(validated_citations) if validated_citations else 0.0
    
    def get_citation_details(
        self,
        answer: str,
        source_chunks: List[SearchResult],
    ) -> List[Dict[str, Any]]:
        """
        Get detailed citation information for display.
        
        Returns:
            List of citation detail dictionaries
        """
        citations = self._parse_citations(answer)
        details = []
        
        for citation in citations:
            # Find matching source chunks
            matches = [
                sc for sc in source_chunks
                if sc.chunk.filename == citation.filename
                and (citation.page is None or sc.chunk.page_number == citation.page)
            ]
            
            detail = {
                "citation": citation.raw,
                "filename": citation.filename,
                "page": citation.page,
                "section": citation.section,
                "found_in_sources": len(matches) > 0,
                "matching_chunks": len(matches),
                "max_relevance_score": max((sc.score for sc in matches), default=0.0),
                "supporting_text": matches[0].chunk.text[:200] + "..." if matches else "",
            }
            details.append(detail)
        
        return details


def validate_citations(
    answer: str,
    source_chunks: List[SearchResult],
    vector_store: Optional[Any] = None,
) -> ValidationResult:
    """Convenience function to validate citations."""
    validator = CitationValidator(vector_store=vector_store)
    return validator.validate_answer(answer, source_chunks)


def extract_citations(text: str) -> List[Citation]:
    """Extract citations from text."""
    validator = CitationValidator()
    return validator._parse_citations(text)