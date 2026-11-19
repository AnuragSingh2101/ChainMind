"""
Unit tests for text processing module.
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.processing import (
    TextCleaner,
    Chunker,
    ChunkingStrategy,
    TextChunk,
    ChunkingResult,
    create_chunker,
)


class TestTextCleaner:
    """Tests for TextCleaner."""
    
    def test_clean_empty_text(self):
        """Test cleaning empty text."""
        cleaner = TextCleaner()
        result = cleaner.clean("")
        assert result.cleaned_text == ""
        assert result.removed_chars == 0
    
    def test_normalize_whitespace(self):
        """Test whitespace normalization."""
        cleaner = TextCleaner()
        text = "Hello    world\n\n\n  test  "
        result = cleaner.clean(text)
        assert "  " not in result.cleaned_text  # No double spaces
        assert result.cleaned_text.strip() == result.cleaned_text  # No leading/trailing
    
    def test_remove_page_numbers(self):
        """Test page number removal."""
        cleaner = TextCleaner()
        text = "Content\n\n42\n\nMore content"
        result = cleaner.clean(text)
        assert "42" not in result.cleaned_text.split("\n")
    
    def test_fix_encoding(self):
        """Test encoding artifact fixes."""
        cleaner = TextCleaner()
        text = "Caf\u00e9 \u201csmart quotes\u201d \u2014 dash"
        result = cleaner.clean(text)
        assert "Cafe" in result.cleaned_text or "Café" in result.cleaned_text
        assert '"' in result.cleaned_text or "smart quotes" in result.cleaned_text
    
    def test_clean_pages(self):
        """Test cleaning multiple pages."""
        cleaner = TextCleaner()
        pages = [
            "Header\nPage 1 content\nFooter",
            "Header\nPage 2 content\nFooter",
            "Header\nPage 3 content\nFooter",
        ]
        results = cleaner.clean_pages(pages)
        assert len(results) == 3
        for r in results:
            assert isinstance(r.cleaned_text, str)


class TestChunker:
    """Tests for Chunker and chunking strategies."""
    
    def test_fixed_chunking(self):
        """Test fixed-size chunking."""
        chunker = create_chunker()
        chunker.strategy = ChunkingStrategy.FIXED
        chunker.chunk_size = 100
        chunker.chunk_overlap = 20
        
        text = "A" * 500  # 500 chars
        result = chunker.chunk_document(text, "doc1", "test.txt")
        
        assert result.total_chunks > 0
        assert all(c.char_count <= 120 for c in result.chunks)  # max_chunk_length
        # Check overlap
        for i in range(1, len(result.chunks)):
            assert result.chunks[i].overlap_prev > 0
    
    def test_recursive_chunking(self):
        """Test recursive chunking."""
        chunker = create_chunker()
        chunker.strategy = ChunkingStrategy.RECURSIVE
        chunker.chunk_size = 100
        chunker.chunk_overlap = 20
        
        text = "Paragraph 1.\n\nParagraph 2.\n\nParagraph 3 with more content."
        result = chunker.chunk_document(text, "doc1", "test.txt")
        
        assert result.total_chunks > 0
        # Should respect paragraph boundaries
        assert all(c.char_count <= chunker.max_chunk_length for c in result.chunks)
    
    def test_sentence_chunking(self):
        """Test sentence-based chunking."""
        chunker = create_chunker()
        chunker.strategy = ChunkingStrategy.SENTENCE
        chunker.chunk_size = 100
        chunker.chunk_overlap = 20
        
        text = "Sentence one. Sentence two. Sentence three. Sentence four."
        result = chunker.chunk_document(text, "doc1", "test.txt")
        
        assert result.total_chunks > 0
        # Check sentences preserved (no mid-sentence cuts)
        for chunk in result.chunks:
            # Chunks should end with punctuation or be complete
            assert chunk.text.strip().endswith((".", "!", "?")) or len(chunk.text) < chunker.min_chunk_length
    
    def test_chunk_metadata(self):
        """Test chunk metadata preservation."""
        chunker = create_chunker()
        chunker.strategy = ChunkingStrategy.FIXED
        chunker.chunk_size = 50
        chunker.chunk_overlap = 10
        
        text = "Test content for metadata"
        result = chunker.chunk_document(
            text, "doc123", "test.pdf", page_number=5, section="Introduction", section_level=1
        )
        
        assert len(result.chunks) > 0
        chunk = result.chunks[0]
        assert chunk.document_id == "doc123"
        assert chunk.filename == "test.pdf"
        assert chunk.page_number == 5
        assert chunk.section == "Introduction"
        assert chunk.section_level == 1
        assert chunk.content_hash != ""
    
    def test_empty_text(self):
        """Test chunking empty text."""
        chunker = create_chunker()
        result = chunker.chunk_document("", "doc1", "test.txt")
        assert result.total_chunks == 0
        assert result.chunks == []
    
    def test_short_text(self):
        """Test chunking text shorter than chunk size."""
        chunker = create_chunker()
        chunker.chunk_size = 100
        chunker.chunk_overlap = 20
        
        text = "Short text"
        result = chunker.chunk_document(text, "doc1", "test.txt")
        
        assert result.total_chunks == 1
        assert result.chunks[0].text == text


class TestChunkInspection:
    """Tests for chunk inspection utilities."""
    
    def test_chunk_properties(self):
        """Test TextChunk properties."""
        chunk = TextChunk(
            chunk_id="test_chunk_1",
            document_id="doc1",
            filename="test.txt",
            text="Test content",
            char_count=12,
            word_count=2,
            token_count=3,
            page_number=1,
            section="Intro",
            section_level=1,
            char_start=0,
            char_end=12,
            chunk_index=0,
            content_hash="abc123",
        )
        
        assert chunk.chunk_id == "test_chunk_1"
        assert chunk.document_id == "doc1"
        assert chunk.token_count == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])