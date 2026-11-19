"""
Unit tests for generation module.
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.generation import (
    ContextBuilder,
    ContextConfig,
    ContextResult,
    PromptBuilder,
    CitationValidator,
    ValidationResult,
    Citation,
    SYSTEM_PROMPT_GROUNDED,
    USER_PROMPT_QA,
    CITATION_FORMAT,
    create_context_builder,
    get_prompt_builder,
)
from src.vectorstore import SearchResult, TextChunk


class TestContextBuilder:
    """Tests for ContextBuilder."""
    
    def setup_method(self):
        """Setup test components."""
        self.builder = ContextBuilder()
        
        # Create test chunks
        self.chunks = [
            SearchResult(
                chunk=TextChunk(
                    chunk_id=f"chunk_{i}",
                    document_id="doc1",
                    filename=f"doc{i}.pdf",
                    text=f"This is test content for chunk {i} about supply chain.",
                    char_count=50,
                    word_count=10,
                    token_count=12,
                    page_number=i + 1,
                    section="Introduction" if i == 0 else "Details",
                    section_level=1,
                    chunk_index=i,
                    content_hash=f"hash{i}",
                ),
                score=0.9 - i * 0.1,
                rank=i + 1,
            )
            for i in range(5)
        ]
    
    def test_build_context_basic(self):
        """Test basic context building."""
        result = self.builder.build_context(self.chunks, max_length=1000, max_chunks=3)
        
        assert isinstance(result, ContextResult)
        assert len(result.chunks_used) <= 3
        assert result.total_chars > 0
        assert len(result.citations) == len(result.chunks_used)
        assert result.context_text != ""
    
    def test_context_length_limit(self):
        """Test context respects length limit."""
        result = self.builder.build_context(self.chunks, max_length=200, max_chunks=10)
        
        assert result.total_chars <= 200 + 200  # Some overhead for citations
        assert result.truncated is True
    
    def test_max_chunks_limit(self):
        """Test context respects max chunks limit."""
        result = self.builder.build_context(self.chunks, max_length=10000, max_chunks=2)
        
        assert len(result.chunks_used) == 2
        assert result.truncated is True
    
    def test_deduplication(self):
        """Test deduplication of similar chunks."""
        # Add near-duplicate chunk
        dup_chunk = SearchResult(
            chunk=TextChunk(
                chunk_id="dup_chunk",
                document_id="doc1",
                filename="doc1.pdf",
                text="This is test content for chunk 0 about supply chain.",  # Same as chunk_0
                char_count=50,
                word_count=10,
                token_count=12,
                page_number=1,
                section="Introduction",
                section_level=1,
                chunk_index=5,
                content_hash="duphash",
            ),
            score=0.85,
            rank=6,
        )
        
        chunks_with_dup = self.chunks + [dup_chunk]
        result = self.builder.build_context(chunks_with_dup, max_length=1000, max_chunks=10)
        
        # Should have fewer chunks due to deduplication
        assert len(result.chunks_used) <= 5
    
    def test_citation_format(self):
        """Test citation formatting."""
        result = self.builder.build_context(self.chunks[:1], max_length=1000, max_chunks=1)
        
        assert len(result.citations) == 1
        citation = result.citations[0]
        assert "Document:" in citation
        assert "Page:" in citation
        assert "doc0.pdf" in citation
    
    def test_empty_results(self):
        """Test with empty results."""
        result = self.builder.build_context([], max_length=1000, max_chunks=5)
        
        assert result.context_text == ""
        assert result.chunks_used == []
        assert result.citations == []
        assert result.total_chars == 0
    
    def test_prioritize_by_score(self):
        """Test prioritization by score."""
        # Shuffle chunks
        import random
        shuffled = self.chunks.copy()
        random.shuffle(shuffled)
        
        result = self.builder.build_context(shuffled, max_length=1000, max_chunks=3)
        
        # Should be sorted by score (highest first)
        scores = [c.score for c in result.chunks_used]
        assert scores == sorted(scores, reverse=True)


class TestPromptBuilder:
    """Tests for PromptBuilder."""
    
    def setup_method(self):
        """Setup prompt builder."""
        self.builder = PromptBuilder()
    
    def test_build_qa_prompt(self):
        """Test QA prompt building."""
        context = "Test context about supply chain."
        question = "What is supply chain?"
        
        prompt = self.builder.build_qa_prompt(context, question)
        
        assert "system" in prompt
        assert "user" in prompt
        assert "full" in prompt
        assert context in prompt["user"]
        assert question in prompt["user"]
        assert SYSTEM_PROMPT_GROUNDED in prompt["system"]
    
    def test_build_extractive_prompt(self):
        """Test extractive prompt building."""
        context = "Test context."
        question = "What is this?"
        
        prompt = self.builder.build_extractive_prompt(context, question)
        
        assert SYSTEM_PROMPT_EXTRACTIVE in prompt["system"]
        assert context in prompt["user"]
        assert question in prompt["user"]
    
    def test_build_comparison_prompt(self):
        """Test comparison prompt building."""
        context = "Doc1: Policy A. Doc2: Policy B."
        question = "Compare policies."
        
        prompt = self.builder.build_comparison_prompt(context, question)
        
        assert SYSTEM_PROMPT_COMPARISON in prompt["system"]
        assert context in prompt["user"]
        assert question in prompt["user"]
    
    def test_build_summarization_prompt(self):
        """Test summarization prompt building."""
        context = "Long document content..."
        question = "Summarize."
        
        prompt = self.builder.build_summarization_prompt(context, question)
        
        assert SYSTEM_PROMPT_SUMMARIZATION in prompt["system"]
        assert context in prompt["user"]
        assert question in prompt["user"]


class TestCitationValidator:
    """Tests for CitationValidator."""
    
    def setup_method(self):
        """Setup validator and test data."""
        self.validator = CitationValidator()
        
        self.source_chunks = [
            SearchResult(
                chunk=TextChunk(
                    chunk_id="chunk_1",
                    document_id="doc1",
                    filename="warehouse_sop.pdf",
                    text="All incoming shipments must be inspected within 24 hours of arrival.",
                    char_count=65,
                    word_count=11,
                    token_count=14,
                    page_number=5,
                    section="Receiving Procedures",
                    section_level=2,
                    chunk_index=0,
                    content_hash="hash1",
                ),
                score=0.9,
                rank=1,
            ),
            SearchResult(
                chunk=TextChunk(
                    chunk_id="chunk_2",
                    document_id="doc2",
                    filename="procurement_policy.pdf",
                    text="Purchase orders over $10,000 require director approval.",
                    char_count=52,
                    word_count=9,
                    token_count=11,
                    page_number=3,
                    section="Approval Thresholds",
                    section_level=1,
                    chunk_index=0,
                    content_hash="hash2",
                ),
                score=0.85,
                rank=2,
            ),
        ]
    
    def test_parse_citations(self):
        """Test citation parsing."""
        answer = "Shipments must be inspected within 24 hours [Document: warehouse_sop.pdf, Page: 5]."
        
        citations = self.validator._parse_citations(answer)
        
        assert len(citations) == 1
        assert citations[0].filename == "warehouse_sop.pdf"
        assert citations[0].page == 5
    
    def test_parse_multiple_citations(self):
        """Test parsing multiple citations."""
        answer = (
            "Shipments inspected in 24 hours [Document: warehouse_sop.pdf, Page: 5]. "
            "POs over $10k need director approval [Document: procurement_policy.pdf, Page: 3]."
        )
        
        citations = self.validator._parse_citations(answer)
        
        assert len(citations) == 2
        assert citations[0].filename == "warehouse_sop.pdf"
        assert citations[1].filename == "procurement_policy.pdf"
    
    def test_validate_citation_valid(self):
        """Test validating a valid citation."""
        citation = Citation(
            raw="[Document: warehouse_sop.pdf, Page: 5]",
            filename="warehouse_sop.pdf",
            page=5,
            section=None,
            start_pos=0,
            end_pos=40,
        )
        
        is_valid, issue = self.validator._validate_citation(citation, self.source_chunks)
        assert is_valid is True
        assert issue is None
    
    def test_validate_citation_invalid_doc(self):
        """Test validating citation for non-existent document."""
        citation = Citation(
            raw="[Document: nonexistent.pdf, Page: 1]",
            filename="nonexistent.pdf",
            page=1,
            section=None,
            start_pos=0,
            end_pos=30,
        )
        
        is_valid, issue = self.validator._validate_citation(citation, self.source_chunks)
        assert is_valid is False
        assert "not found" in issue
    
    def test_validate_citation_invalid_page(self):
        """Test validating citation with wrong page."""
        citation = Citation(
            raw="[Document: warehouse_sop.pdf, Page: 99]",
            filename="warehouse_sop.pdf",
            page=99,
            section=None,
            start_pos=0,
            end_pos=40,
        )
        
        is_valid, issue = self.validator._validate_citation(citation, self.source_chunks)
        assert is_valid is False
        assert "Page 99 not found" in issue
    
    def test_validate_answer(self):
        """Test full answer validation."""
        answer = "Shipments must be inspected within 24 hours [Document: warehouse_sop.pdf, Page: 5]."
        
        result = self.validator.validate_answer(answer, self.source_chunks)
        
        assert isinstance(result, ValidationResult)
        assert result.is_valid is True
        assert len(result.validated_citations) == 1
        assert len(result.invalid_citations) == 0
    
    def test_validate_answer_with_invalid_citation(self):
        """Test validation with invalid citation."""
        answer = "Wrong info [Document: fake.pdf, Page: 1]."
        
        result = self.validator.validate_answer(answer, self.source_chunks)
        
        assert result.is_valid is False
        assert len(result.invalid_citations) == 1
        assert len(result.issues) > 0
    
    def test_calculate_coverage(self):
        """Test coverage calculation."""
        answer = "First sentence. Second sentence [Document: doc.pdf, Page: 1]. Third sentence."
        
        # Create mock validated citations
        citations = [
            Citation(
                raw="[Document: doc.pdf, Page: 1]",
                filename="doc.pdf",
                page=1,
                section=None,
                start_pos=20,
                end_pos=40,
            )
        ]
        
        coverage = self.validator._calculate_coverage(answer, citations)
        # 1 out of 3 sentences cited
        assert abs(coverage - 1/3) < 0.01
    
    def test_extract_citations_function(self):
        """Test standalone extract_citations function."""
        from src.generation import extract_citations
        
        text = "Test [Document: test.pdf, Page: 1] more text [Document: other.pdf, Page: 2]"
        citations = extract_citations(text)
        
        assert len(citations) == 2
        assert citations[0].filename == "test.pdf"
        assert citations[1].filename == "other.pdf"


class TestCitationFormat:
    """Tests for citation format constants."""
    
    def test_citation_format(self):
        """Test citation format string."""
        formatted = CITATION_FORMAT.format(filename="test.pdf", page=5)
        assert formatted == "[Document: test.pdf, Page: 5]"
    
    def test_system_prompt_exists(self):
        """Test system prompt is defined."""
        assert len(SYSTEM_PROMPT_GROUNDED) > 100
        assert "citation" in SYSTEM_PROMPT_GROUNDED.lower()
        assert "document" in SYSTEM_PROMPT_GROUNDED.lower()
    
    def test_user_prompt_template(self):
        """Test user prompt template."""
        from string import Template
        t = Template(USER_PROMPT_QA.template)
        result = t.substitute(context="ctx", question="q")
        assert "ctx" in result
        assert "q" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])