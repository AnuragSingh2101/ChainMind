"""
Document Ingestion Module for SupplyChain Copilot.
Provides loaders for PDF, DOCX, TXT, Markdown, and CSV files.
"""
from .pdf_loader import PDFLoader, LoadedDocument, DocumentPage, load_pdf
from .docx_loader import DOCXLoader, LoadedDOCXDocument, DocumentSection, load_docx
from .txt_loader import TextLoader, LoadedTextDocument, TextSection, load_txt, load_markdown, load_csv
from .document_manager import DocumentManager, DocumentRecord, create_document_manager

__all__ = [
    # PDF
    "PDFLoader",
    "LoadedDocument",
    "DocumentPage",
    "load_pdf",
    # DOCX
    "DOCXLoader",
    "LoadedDOCXDocument",
    "DocumentSection",
    "load_docx",
    # Text/MD/CSV
    "TextLoader",
    "LoadedTextDocument",
    "TextSection",
    "load_txt",
    "load_markdown",
    "load_csv",
    # Manager
    "DocumentManager",
    "DocumentRecord",
    "create_document_manager",
]