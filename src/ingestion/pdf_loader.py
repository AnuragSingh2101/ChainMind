"""
PDF Document Loader using PyMuPDF (fitz).
Extracts text with page-level metadata for citation support.
"""
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any

import fitz  # PyMuPDF

from ..config import get_settings
from ..utils.logging_config import LoggerMixin


@dataclass
class DocumentPage:
    """Represents a single page from a PDF document."""
    page_number: int
    text: str
    char_count: int
    word_count: int
    has_images: bool
    image_count: int
    metadata: Dict[str, Any]


@dataclass
class LoadedDocument:
    """Represents a fully loaded document with all pages."""
    document_id: str
    filename: str
    file_path: str
    file_size: int
    mime_type: str
    pages: List[DocumentPage]
    total_pages: int
    total_chars: int
    total_words: int
    metadata: Dict[str, Any]
    content_hash: str


class PDFLoader(LoggerMixin):
    """
    Loads PDF documents using PyMuPDF.
    
    Features:
    - Page-level text extraction with metadata
    - Image detection
    - Document metadata extraction (title, author, etc.)
    - Content hashing for deduplication
    - Configurable page limits
    - Error handling for corrupted files
    """
    
    def __init__(self, max_pages: Optional[int] = None):
        """
        Initialize PDF loader.
        
        Args:
            max_pages: Maximum pages to process (None for unlimited)
        """
        settings = get_settings()
        self.max_pages = max_pages or settings.ingestion.max_pages_per_pdf
        self.logger.info(f"PDFLoader initialized with max_pages={self.max_pages}")
    
    def load(self, file_path: Union[str, Path]) -> LoadedDocument:
        """
        Load a PDF document and extract all text with metadata.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            LoadedDocument with all extracted content
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file is not a valid PDF
            RuntimeError: If PDF is corrupted or password-protected
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        if not file_path.suffix.lower() == ".pdf":
            raise ValueError(f"File is not a PDF: {file_path}")
        
        file_size = file_path.stat().st_size
        self.logger.info(f"Loading PDF: {file_path} ({file_size} bytes)")
        
        try:
            doc = fitz.open(file_path)
        except Exception as e:
            self.logger.error(f"Failed to open PDF {file_path}: {e}")
            raise RuntimeError(f"Cannot open PDF (may be corrupted or password-protected): {e}")
        
        try:
            # Check if document is encrypted
            if doc.needs_pass:
                raise RuntimeError("PDF is password-protected")
            
            # Extract document metadata
            doc_metadata = doc.metadata or {}
            
            # Process pages
            pages = []
            total_chars = 0
            total_words = 0
            
            pages_to_process = min(len(doc), self.max_pages)
            
            for page_num in range(pages_to_process):
                page = doc[page_num]
                page_text = page.get_text("text")
                
                # Count images
                image_list = page.get_images(full=True)
                has_images = len(image_list) > 0
                image_count = len(image_list)
                
                # Calculate stats
                char_count = len(page_text)
                word_count = len(page_text.split()) if page_text else 0
                
                total_chars += char_count
                total_words += word_count
                
                # Page-level metadata
                page_metadata = {
                    "rotation": page.rotation,
                    "mediabox": list(page.mediabox) if page.mediabox else None,
                    "cropbox": list(page.cropbox) if page.cropbox else None,
                }
                
                pages.append(DocumentPage(
                    page_number=page_num + 1,  # 1-indexed for citations
                    text=page_text,
                    char_count=char_count,
                    word_count=word_count,
                    has_images=has_images,
                    image_count=image_count,
                    metadata=page_metadata,
                ))
            
            # Generate content hash for deduplication
            full_text = "".join(p.text for p in pages)
            content_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]
            
            # Document ID from filename + hash
            document_id = f"{file_path.stem}_{content_hash}"
            
            loaded_doc = LoadedDocument(
                document_id=document_id,
                filename=file_path.name,
                file_path=str(file_path.absolute()),
                file_size=file_size,
                mime_type="application/pdf",
                pages=pages,
                total_pages=len(doc),
                total_chars=total_chars,
                total_words=total_words,
                metadata={
                    "title": doc_metadata.get("title", ""),
                    "author": doc_metadata.get("author", ""),
                    "subject": doc_metadata.get("subject", ""),
                    "creator": doc_metadata.get("creator", ""),
                    "producer": doc_metadata.get("producer", ""),
                    "creation_date": doc_metadata.get("creationDate", ""),
                    "modification_date": doc_metadata.get("modDate", ""),
                    "pages_processed": pages_to_process,
                    "pages_total": len(doc),
                },
                content_hash=content_hash,
            )
            
            self.logger.info(
                f"Loaded PDF: {file_path.name} - "
                f"{len(pages)} pages, {total_chars} chars, {total_words} words, "
                f"hash={content_hash}"
            )
            
            return loaded_doc
            
        finally:
            doc.close()
    
    def load_multiple(self, file_paths: List[Union[str, Path]]) -> List[LoadedDocument]:
        """
        Load multiple PDF files.
        
        Args:
            file_paths: List of paths to PDF files
            
        Returns:
            List of LoadedDocument objects (failed loads are logged and skipped)
        """
        documents = []
        for file_path in file_paths:
            try:
                doc = self.load(file_path)
                documents.append(doc)
            except Exception as e:
                self.logger.error(f"Failed to load {file_path}: {e}")
                continue
        return documents
    
    def extract_text_only(self, file_path: Union[str, Path]) -> str:
        """
        Extract plain text from PDF (for quick preview).
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Concatenated text from all pages
        """
        doc = self.load(file_path)
        return "\n\n".join(page.text for page in doc.pages)
    
    def get_page_count(self, file_path: Union[str, Path]) -> int:
        """Get total page count without loading full content."""
        file_path = Path(file_path)
        try:
            doc = fitz.open(file_path)
            count = len(doc)
            doc.close()
            return count
        except Exception as e:
            self.logger.error(f"Failed to get page count for {file_path}: {e}")
            raise


# Convenience function
def load_pdf(file_path: Union[str, Path], max_pages: Optional[int] = None) -> LoadedDocument:
    """Convenience function to load a single PDF."""
    loader = PDFLoader(max_pages=max_pages)
    return loader.load(file_path)