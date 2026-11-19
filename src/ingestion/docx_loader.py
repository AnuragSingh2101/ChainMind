"""
DOCX Document Loader using python-docx.
Extracts text with structure preservation (headings, tables, lists).
"""
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Any, Union

from docx import Document
from docx.document import Document as DocxDocument
from docx.text.paragraph import Paragraph
from docx.table import Table
from docx.oxml.ns import qn

from ..config import get_settings
from ..utils.logging_config import LoggerMixin


@dataclass
class DocumentSection:
    """Represents a logical section in a DOCX document."""
    section_index: int
    heading: str
    level: int  # Heading level (1-9)
    text: str
    char_count: int
    word_count: int
    paragraphs: List[str] = field(default_factory=list)
    tables: List[List[List[str]]] = field(default_factory=list)


@dataclass
class LoadedDOCXDocument:
    """Represents a fully loaded DOCX document."""
    document_id: str
    filename: str
    file_path: str
    file_size: int
    mime_type: str
    sections: List[DocumentSection]
    total_sections: int
    total_chars: int
    total_words: int
    total_paragraphs: int
    total_tables: int
    metadata: Dict[str, Any]
    content_hash: str


class DOCXLoader(LoggerMixin):
    """
    Loads DOCX documents using python-docx.
    
    Features:
    - Structure-aware extraction (headings, paragraphs, tables)
    - Section detection based on heading styles
    - Table extraction as structured data
    - Core properties metadata (author, title, etc.)
    - Content hashing for deduplication
    - Error handling for corrupted files
    """
    
    def __init__(self):
        """Initialize DOCX loader."""
        self.logger.info("DOCXLoader initialized")
    
    def load(self, file_path: Union[str, Path]) -> LoadedDOCXDocument:
        """
        Load a DOCX document and extract structured content.
        
        Args:
            file_path: Path to the DOCX file
            
        Returns:
            LoadedDOCXDocument with all extracted content
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file is not a valid DOCX
            RuntimeError: If DOCX is corrupted
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"DOCX file not found: {file_path}")
        
        if not file_path.suffix.lower() in [".docx", ".doc"]:
            raise ValueError(f"File is not a DOCX: {file_path}")
        
        file_size = file_path.stat().st_size
        self.logger.info(f"Loading DOCX: {file_path} ({file_size} bytes)")
        
        try:
            doc = Document(file_path)
        except Exception as e:
            self.logger.error(f"Failed to open DOCX {file_path}: {e}")
            raise RuntimeError(f"Cannot open DOCX (may be corrupted): {e}")
        
        # Extract core properties
        core_props = doc.core_properties
        metadata = {
            "title": core_props.title or "",
            "author": core_props.author or "",
            "subject": core_props.subject or "",
            "keywords": core_props.keywords or "",
            "category": core_props.category or "",
            "comments": core_props.comments or "",
            "created": core_props.created.isoformat() if core_props.created else "",
            "modified": core_props.modified.isoformat() if core_props.modified else "",
            "last_modified_by": core_props.last_modified_by or "",
            "revision": core_props.revision or 0,
            "version": core_props.version or "",
        }
        
        # Process document structure
        sections = self._extract_sections(doc)
        
        # Calculate totals
        total_chars = sum(s.char_count for s in sections)
        total_words = sum(s.word_count for s in sections)
        total_paragraphs = sum(len(s.paragraphs) for s in sections)
        total_tables = sum(len(s.tables) for s in sections)
        
        # Generate content hash
        full_text = "".join(s.text for s in sections)
        content_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]
        
        # Document ID from filename + hash
        document_id = f"{file_path.stem}_{content_hash}"
        
        loaded_doc = LoadedDOCXDocument(
            document_id=document_id,
            filename=file_path.name,
            file_path=str(file_path.absolute()),
            file_size=file_size,
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            sections=sections,
            total_sections=len(sections),
            total_chars=total_chars,
            total_words=total_words,
            total_paragraphs=total_paragraphs,
            total_tables=total_tables,
            metadata=metadata,
            content_hash=content_hash,
        )
        
        self.logger.info(
            f"Loaded DOCX: {file_path.name} - "
            f"{len(sections)} sections, {total_paragraphs} paragraphs, "
            f"{total_tables} tables, {total_chars} chars, hash={content_hash}"
        )
        
        return loaded_doc
    
    def _extract_sections(self, doc: DocxDocument) -> List[DocumentSection]:
        """
        Extract logical sections from document based on heading styles.
        
        Args:
            doc: python-docx Document object
            
        Returns:
            List of DocumentSection objects
        """
        sections = []
        current_section: Optional[DocumentSection] = None
        section_index = 0
        
        for element in doc.element.body:
            # Handle paragraphs
            if element.tag.endswith("}p"):
                para = Paragraph(element, doc)
                text = para.text.strip()
                
                if not text:
                    continue
                
                # Check if this is a heading
                style_name = para.style.name.lower() if para.style else ""
                is_heading = style_name.startswith("heading")
                
                if is_heading:
                    # Save previous section if exists
                    if current_section is not None:
                        sections.append(current_section)
                    
                    # Determine heading level
                    level = 1
                    for i in range(1, 10):
                        if f"heading {i}" in style_name or f"heading{i}" in style_name:
                            level = i
                            break
                    
                    # Start new section
                    current_section = DocumentSection(
                        section_index=section_index,
                        heading=text,
                        level=level,
                        text=text,
                        char_count=len(text),
                        word_count=len(text.split()),
                        paragraphs=[text],
                        tables=[],
                    )
                    section_index += 1
                    
                elif current_section is not None:
                    # Add to current section
                    current_section.text += "\n" + text
                    current_section.char_count += len(text)
                    current_section.word_count += len(text.split())
                    current_section.paragraphs.append(text)
                    
                else:
                    # No heading yet - create implicit section
                    if current_section is None:
                        current_section = DocumentSection(
                            section_index=section_index,
                            heading="Document Start",
                            level=0,
                            text=text,
                            char_count=len(text),
                            word_count=len(text.split()),
                            paragraphs=[text],
                            tables=[],
                        )
                        section_index += 1
                    else:
                        current_section.text += "\n" + text
                        current_section.char_count += len(text)
                        current_section.word_count += len(text.split())
                        current_section.paragraphs.append(text)
            
            # Handle tables
            elif element.tag.endswith("}tbl"):
                table = Table(element, doc)
                table_data = self._extract_table(table)
                
                if current_section is not None:
                    current_section.tables.append(table_data)
                    # Add table text to section
                    table_text = self._table_to_text(table_data)
                    current_section.text += "\n" + table_text
                    current_section.char_count += len(table_text)
                    current_section.word_count += len(table_text.split())
                else:
                    # Table before any section - create implicit section
                    if current_section is None:
                        current_section = DocumentSection(
                            section_index=section_index,
                            heading="Document Start",
                            level=0,
                            text="",
                            char_count=0,
                            word_count=0,
                            paragraphs=[],
                            tables=[],
                        )
                        section_index += 1
                    current_section.tables.append(table_data)
                    table_text = self._table_to_text(table_data)
                    current_section.text += "\n" + table_text
                    current_section.char_count += len(table_text)
                    current_section.word_count += len(table_text.split())
        
        # Don't forget the last section
        if current_section is not None:
            sections.append(current_section)
        
        # If no sections found, create one from all text
        if not sections:
            all_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            if all_text:
                sections.append(DocumentSection(
                    section_index=0,
                    heading="Full Document",
                    level=0,
                    text=all_text,
                    char_count=len(all_text),
                    word_count=len(all_text.split()),
                    paragraphs=[p.text for p in doc.paragraphs if p.text.strip()],
                    tables=[],
                ))
        
        return sections
    
    def _extract_table(self, table: Table) -> List[List[str]]:
        """
        Extract table data as list of rows (each row is list of cell texts).
        
        Args:
            table: python-docx Table object
            
        Returns:
            2D list of cell texts
        """
        table_data = []
        for row in table.rows:
            row_data = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                row_data.append(cell_text)
            table_data.append(row_data)
        return table_data
    
    def _table_to_text(self, table_data: List[List[str]]) -> str:
        """Convert table data to readable text format."""
        if not table_data:
            return ""
        
        lines = []
        for row in table_data:
            lines.append(" | ".join(row))
        return "\n".join(lines)
    
    def load_multiple(self, file_paths: List[Union[str, Path]]) -> List[LoadedDOCXDocument]:
        """Load multiple DOCX files."""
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
        """Extract plain text from DOCX (for quick preview)."""
        doc = self.load(file_path)
        return "\n\n".join(section.text for section in doc.sections)


# Convenience function
def load_docx(file_path: Union[str, Path]) -> LoadedDOCXDocument:
    """Convenience function to load a single DOCX."""
    loader = DOCXLoader()
    return loader.load(file_path)