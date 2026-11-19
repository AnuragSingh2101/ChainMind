"""
Unit tests for document ingestion module.
"""
import tempfile
import pytest
from pathlib import Path

# Import ingestion modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.ingestion import (
    PDFLoader,
    DOCXLoader,
    TextLoader,
    DocumentManager,
    load_pdf,
    load_docx,
    load_txt,
    load_markdown,
    load_csv,
)


class TestPDFLoader:
    """Tests for PDFLoader."""
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent file raises FileNotFoundError."""
        loader = PDFLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("nonexistent.pdf")
    
    def test_load_invalid_extension(self):
        """Test loading non-PDF file raises ValueError."""
        loader = PDFLoader()
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"test content")
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError):
                loader.load(temp_path)
        finally:
            Path(temp_path).unlink()


class TestDOCXLoader:
    """Tests for DOCXLoader."""
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent file raises FileNotFoundError."""
        loader = DOCXLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("nonexistent.docx")
    
    def test_load_invalid_extension(self):
        """Test loading non-DOCX file raises ValueError."""
        loader = DOCXLoader()
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"test content")
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError):
                loader.load(temp_path)
        finally:
            Path(temp_path).unlink()


class TestTextLoader:
    """Tests for TextLoader (TXT, MD, CSV)."""
    
    def test_load_txt_file(self):
        """Test loading a plain text file."""
        loader = TextLoader()
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("Line 1\nLine 2\n\nParagraph 2\nLine 4")
            temp_path = f.name
        
        try:
            doc = loader.load(temp_path)
            assert doc.filename == Path(temp_path).name
            assert doc.mime_type == "text/plain"
            assert doc.total_chars > 0
            assert doc.total_words > 0
            assert len(doc.sections) > 0
        finally:
            Path(temp_path).unlink()
    
    def test_load_markdown_file(self):
        """Test loading a Markdown file with headings."""
        loader = TextLoader()
        
        md_content = """# Main Heading
Some content here.

## Subheading
More content.

### Another heading
Final content."""
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write(md_content)
            temp_path = f.name
        
        try:
            doc = loader.load(temp_path)
            assert doc.filename == Path(temp_path).name
            assert doc.mime_type == "text/markdown"
            assert doc.total_sections >= 3  # At least 3 headings
            # Check heading detection
            headings = [s.heading for s in doc.sections if s.level > 0]
            assert "Main Heading" in headings
            assert "Subheading" in headings
        finally:
            Path(temp_path).unlink()
    
    def test_load_csv_file(self):
        """Test loading a CSV file."""
        loader = TextLoader()
        
        csv_content = """Name,Quantity,Price
Widget A,100,10.50
Widget B,200,20.00
Widget C,50,5.75"""
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as f:
            f.write(csv_content)
            temp_path = f.name
        
        try:
            doc = loader.load(temp_path)
            assert doc.filename == Path(temp_path).name
            assert doc.mime_type == "text/csv"
            assert doc.csv_headers == ["Name", "Quantity", "Price"]
            assert doc.csv_row_count == 3
            assert doc.total_sections >= 2  # Headers + at least one data section
        finally:
            Path(temp_path).unlink()
    
    def test_load_empty_csv(self):
        """Test loading an empty CSV file."""
        loader = TextLoader()
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as f:
            f.write("")
            temp_path = f.name
        
        try:
            doc = loader.load(temp_path)
            assert doc.csv_row_count == 0
            assert doc.total_sections == 0
        finally:
            Path(temp_path).unlink()
    
    def test_encoding_detection(self):
        """Test encoding detection for different encodings."""
        loader = TextLoader()
        
        # Create a file with latin-1 encoding
        content = "Café naïve résumé"
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".txt", delete=False) as f:
            f.write(content.encode("latin-1"))
            temp_path = f.name
        
        try:
            doc = loader.load(temp_path)
            assert "Café" in doc.sections[0].text or "Caf" in doc.sections[0].text
        finally:
            Path(temp_path).unlink()
    
    def test_file_too_large(self):
        """Test that oversized files are rejected."""
        loader = TextLoader(max_file_size_mb=1)  # 1 MB limit
        
        # Create a file larger than 1 MB
        large_content = "x" * (2 * 1024 * 1024)  # 2 MB
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write(large_content)
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError, match="too large"):
                loader.load(temp_path)
        finally:
            Path(temp_path).unlink()


class TestDocumentManager:
    """Tests for DocumentManager."""
    
    def test_validate_file(self):
        """Test file validation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DocumentManager(raw_data_dir=tmpdir)
            
            # Create test file
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Test content")
            
            result = manager.validate_file(test_file)
            assert result["valid"] is True
            assert result["mime_type"] == "text/plain"
            assert result["size"] > 0
    
    def test_validate_nonexistent_file(self):
        """Test validation of non-existent file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DocumentManager(raw_data_dir=tmpdir)
            
            result = manager.validate_file(Path(tmpdir) / "nonexistent.txt")
            assert result["valid"] is False
            assert "does not exist" in result["errors"][0]
    
    def test_validate_unsupported_extension(self):
        """Test validation of unsupported file type."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DocumentManager(raw_data_dir=tmpdir)
            
            test_file = Path(tmpdir) / "test.xyz"
            test_file.write_text("content")
            
            result = manager.validate_file(test_file)
            assert result["valid"] is False
            assert "Unsupported file type" in result["errors"][0]
    
    def test_ingest_text_file(self):
        """Test ingesting a text file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DocumentManager(raw_data_dir=tmpdir)
            
            # Create test file
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("This is a test document with some content.")
            
            record = manager.ingest_file(test_file)
            
            assert record.document_id != ""
            assert record.filename == "test.txt"
            assert record.total_chars > 0
            assert record.total_words > 0
            assert record.error is None
            assert record.content_hash != ""
    
    def test_ingest_duplicate_file(self):
        """Test that duplicate files are detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DocumentManager(raw_data_dir=tmpdir)
            
            # Create test file
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Duplicate content test.")
            
            # Ingest first time
            record1 = manager.ingest_file(test_file)
            
            # Ingest same content again (different filename)
            test_file2 = Path(tmpdir) / "test2.txt"
            test_file2.write_text("Duplicate content test.")
            
            record2 = manager.ingest_file(test_file2)
            
            # Should return same record (duplicate detected)
            assert record2.document_id == record1.document_id
            assert record2.content_hash == record1.content_hash
    
    def test_list_documents(self):
        """Test listing documents."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DocumentManager(raw_data_dir=tmpdir)
            
            # Ingest a few files
            for i in range(3):
                test_file = Path(tmpdir) / f"test{i}.txt"
                test_file.write_text(f"Content {i}")
                manager.ingest_file(test_file)
            
            docs = manager.list_documents()
            assert len(docs) == 3
            
            # Test limit
            docs_limited = manager.list_documents(limit=2)
            assert len(docs_limited) == 2
    
    def test_get_stats(self):
        """Test registry statistics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DocumentManager(raw_data_dir=tmpdir)
            
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Test content for statistics.")
            manager.ingest_file(test_file)
            
            stats = manager.get_stats()
            assert stats["total_documents"] == 1
            assert stats["indexed_documents"] == 0
            assert stats["total_chars"] > 0
            assert stats["total_words"] > 0
            assert ".txt" in stats["by_type"]
    
    def test_remove_document(self):
        """Test removing a document from registry."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DocumentManager(raw_data_dir=tmpdir)
            
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Content to remove.")
            record = manager.ingest_file(test_file)
            
            # Remove
            result = manager.remove_document(record.document_id)
            assert result is True
            
            # Verify removed
            docs = manager.list_documents()
            assert len(docs) == 0
    
    def test_remove_nonexistent(self):
        """Test removing non-existent document."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DocumentManager(raw_data_dir=tmpdir)
            
            result = manager.remove_document("nonexistent-id")
            assert result is False


class TestConvenienceFunctions:
    """Test convenience functions."""
    
    def test_load_txt_function(self):
        """Test load_txt convenience function."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("Test content for load_txt")
            temp_path = f.name
        
        try:
            doc = load_txt(temp_path)
            assert isinstance(doc, type(load_txt.__annotations__["return"]))
            assert doc.total_chars > 0
        finally:
            Path(temp_path).unlink()
    
    def test_load_markdown_function(self):
        """Test load_markdown convenience function."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write("# Heading\nContent")
            temp_path = f.name
        
        try:
            doc = load_markdown(temp_path)
            assert doc.total_sections >= 1
        finally:
            Path(temp_path).unlink()
    
    def test_load_csv_function(self):
        """Test load_csv convenience function."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as f:
            f.write("A,B\n1,2")
            temp_path = f.name
        
        try:
            doc = load_csv(temp_path)
            assert doc.csv_headers == ["A", "B"]
            assert doc.csv_row_count == 1
        finally:
            Path(temp_path).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])