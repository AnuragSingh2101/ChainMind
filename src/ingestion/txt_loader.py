"""
Text/Markdown/CSV Document Loader.
Handles plain text, Markdown, and CSV files with appropriate parsing.
"""
import csv
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, TextIO

from ..config import get_settings
from ..utils.logging_config import LoggerMixin


@dataclass
class TextSection:
    """Represents a section in a text-based document."""
    section_index: int
    heading: str
    level: int
    text: str
    char_count: int
    word_count: int
    line_start: int
    line_end: int


@dataclass
class LoadedTextDocument:
    """Represents a loaded text-based document (TXT, MD, CSV)."""
    document_id: str
    filename: str
    file_path: str
    file_size: int
    mime_type: str
    sections: List[TextSection]
    total_sections: int
    total_chars: int
    total_words: int
    total_lines: int
    encoding: str
    metadata: Dict[str, Any]
    content_hash: str
    # CSV-specific
    csv_headers: List[str] = field(default_factory=list)
    csv_row_count: int = 0


class TextLoader(LoggerMixin):
    """
    Loads text-based documents (TXT, MD, CSV).
    
    Features:
    - Encoding detection and handling
    - Markdown heading detection for section structure
    - CSV parsing with header preservation
    - Content hashing for deduplication
    - Large file streaming support
    """
    
    # Supported encodings to try (in order)
    ENCODINGS = ["utf-8", "utf-16", "latin-1", "cp1252", "iso-8859-1"]
    
    def __init__(self, max_file_size_mb: Optional[int] = None):
        """
        Initialize text loader.
        
        Args:
            max_file_size_mb: Maximum file size in MB
        """
        settings = get_settings()
        self.max_file_size_mb = max_file_size_mb or settings.ingestion.max_file_size_mb
        self.logger.info(f"TextLoader initialized with max_file_size_mb={self.max_file_size_mb}")
    
    def load(self, file_path: Union[str, Path]) -> LoadedTextDocument:
        """
        Load a text-based document.
        
        Args:
            file_path: Path to the file
            
        Returns:
            LoadedTextDocument with extracted content
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file type not supported or too large
            RuntimeError: If file cannot be decoded
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        suffix = file_path.suffix.lower()
        supported = [".txt", ".md", ".markdown", ".csv", ".text"]
        if suffix not in supported:
            raise ValueError(f"Unsupported file type: {suffix}. Supported: {supported}")
        
        file_size = file_path.stat().st_size
        max_size = self.max_file_size_mb * 1024 * 1024
        
        if file_size > max_size:
            raise ValueError(
                f"File too large: {file_size / (1024*1024):.1f} MB > {self.max_file_size_mb} MB"
            )
        
        self.logger.info(f"Loading text file: {file_path} ({file_size} bytes)")
        
        # Detect MIME type
        mime_types = {
            ".txt": "text/plain",
            ".md": "text/markdown",
            ".markdown": "text/markdown",
            ".csv": "text/csv",
            ".text": "text/plain",
        }
        mime_type = mime_types.get(suffix, "text/plain")
        
        # Read file with encoding detection
        content, encoding = self._read_with_encoding(file_path)
        
        # Parse based on file type
        if suffix == ".csv":
            return self._parse_csv(file_path, content, encoding, mime_type, file_size)
        elif suffix in [".md", ".markdown"]:
            return self._parse_markdown(file_path, content, encoding, mime_type, file_size)
        else:
            return self._parse_plain_text(file_path, content, encoding, mime_type, file_size)
    
    def _read_with_encoding(self, file_path: Path) -> tuple[str, str]:
        """
        Read file trying multiple encodings.
        
        Returns:
            Tuple of (content, encoding_used)
        """
        last_error = None
        
        for encoding in self.ENCODINGS:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    content = f.read()
                self.logger.debug(f"Successfully read {file_path} with encoding {encoding}")
                return content, encoding
            except UnicodeDecodeError as e:
                last_error = e
                continue
            except Exception as e:
                self.logger.error(f"Error reading {file_path} with {encoding}: {e}")
                last_error = e
        
        # If all encodings fail, try with errors='replace'
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            self.logger.warning(f"Read {file_path} with utf-8 (errors=replace)")
            return content, "utf-8 (with replacement)"
        except Exception as e:
            raise RuntimeError(f"Cannot read file with any encoding: {e}")
    
    def _parse_plain_text(
        self, 
        file_path: Path, 
        content: str, 
        encoding: str, 
        mime_type: str, 
        file_size: int
    ) -> LoadedTextDocument:
        """Parse plain text file into sections (paragraphs)."""
        lines = content.splitlines()
        total_lines = len(lines)
        
        # Split into paragraphs (double newline separated)
        paragraphs = []
        current_para = []
        
        for line in lines:
            if line.strip() == "":
                if current_para:
                    paragraphs.append("\n".join(current_para))
                    current_para = []
            else:
                current_para.append(line)
        
        if current_para:
            paragraphs.append("\n".join(current_para))
        
        # Create sections from paragraphs
        sections = []
        for i, para in enumerate(paragraphs):
            if para.strip():
                sections.append(TextSection(
                    section_index=i,
                    heading=f"Paragraph {i+1}",
                    level=0,
                    text=para,
                    char_count=len(para),
                    word_count=len(para.split()),
                    line_start=0,  # Could track actual line numbers
                    line_end=0,
                ))
        
        # If no paragraphs, treat whole file as one section
        if not sections and content.strip():
            sections.append(TextSection(
                section_index=0,
                heading="Full Document",
                level=0,
                text=content,
                char_count=len(content),
                word_count=len(content.split()),
                line_start=1,
                line_end=total_lines,
            ))
        
        total_chars = sum(s.char_count for s in sections)
        total_words = sum(s.word_count for s in sections)
        
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        document_id = f"{file_path.stem}_{content_hash}"
        
        return LoadedTextDocument(
            document_id=document_id,
            filename=file_path.name,
            file_path=str(file_path.absolute()),
            file_size=file_size,
            mime_type=mime_type,
            sections=sections,
            total_sections=len(sections),
            total_chars=total_chars,
            total_words=total_words,
            total_lines=total_lines,
            encoding=encoding,
            metadata={"paragraph_count": len(paragraphs)},
            content_hash=content_hash,
        )
    
    def _parse_markdown(
        self, 
        file_path: Path, 
        content: str, 
        encoding: str, 
        mime_type: str, 
        file_size: int
    ) -> LoadedTextDocument:
        """Parse Markdown file with heading-based sections."""
        lines = content.splitlines()
        total_lines = len(lines)
        
        sections = []
        current_section: Optional[TextSection] = None
        section_index = 0
        current_heading = "Document Start"
        current_level = 0
        section_lines = []
        section_start_line = 1
        
        for line_num, line in enumerate(lines, 1):
            # Check for Markdown heading
            stripped = line.lstrip()
            if stripped.startswith("#"):
                # Count heading level
                level = 0
                for ch in stripped:
                    if ch == "#":
                        level += 1
                    else:
                        break
                
                if level > 0 and level <= 6:
                    # Save previous section
                    if current_section is not None:
                        section_text = "\n".join(section_lines)
                        current_section.text = section_text
                        current_section.char_count = len(section_text)
                        current_section.word_count = len(section_text.split())
                        current_section.line_end = line_num - 1
                        sections.append(current_section)
                    
                    # Start new section
                    heading_text = stripped[level:].strip()
                    current_heading = heading_text or f"Heading {section_index + 1}"
                    current_level = level
                    section_lines = [line]
                    section_start_line = line_num
                    
                    current_section = TextSection(
                        section_index=section_index,
                        heading=current_heading,
                        level=current_level,
                        text="",
                        char_count=0,
                        word_count=0,
                        line_start=section_start_line,
                        line_end=0,
                    )
                    section_index += 1
                    continue
            
            # Add line to current section
            section_lines.append(line)
        
        # Don't forget last section
        if current_section is not None:
            section_text = "\n".join(section_lines)
            current_section.text = section_text
            current_section.char_count = len(section_text)
            current_section.word_count = len(section_text.split())
            current_section.line_end = total_lines
            sections.append(current_section)
        
        # If no headings found, treat as plain text
        if not sections and content.strip():
            sections.append(TextSection(
                section_index=0,
                heading="Full Document",
                level=0,
                text=content,
                char_count=len(content),
                word_count=len(content.split()),
                line_start=1,
                line_end=total_lines,
            ))
        
        total_chars = sum(s.char_count for s in sections)
        total_words = sum(s.word_count for s in sections)
        
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        document_id = f"{file_path.stem}_{content_hash}"
        
        return LoadedTextDocument(
            document_id=document_id,
            filename=file_path.name,
            file_path=str(file_path.absolute()),
            file_size=file_size,
            mime_type=mime_type,
            sections=sections,
            total_sections=len(sections),
            total_chars=total_chars,
            total_words=total_words,
            total_lines=total_lines,
            encoding=encoding,
            metadata={"heading_count": sum(1 for s in sections if s.level > 0)},
            content_hash=content_hash,
        )
    
    def _parse_csv(
        self, 
        file_path: Path, 
        content: str, 
        encoding: str, 
        mime_type: str, 
        file_size: int
    ) -> LoadedTextDocument:
        """Parse CSV file preserving structure."""
        lines = content.splitlines()
        total_lines = len(lines)
        
        # Parse CSV
        reader = csv.reader(lines)
        rows = list(reader)
        
        if not rows:
            # Empty CSV
            return LoadedTextDocument(
                document_id=f"{file_path.stem}_empty",
                filename=file_path.name,
                file_path=str(file_path.absolute()),
                file_size=file_size,
                mime_type=mime_type,
                sections=[],
                total_sections=0,
                total_chars=0,
                total_words=0,
                total_lines=total_lines,
                encoding=encoding,
                metadata={},
                content_hash=hashlib.sha256(b"").hexdigest()[:16],
                csv_headers=[],
                csv_row_count=0,
            )
        
        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []
        
        # Create sections - one per row for large CSVs, or grouped
        sections = []
        
        # Add header section
        header_text = " | ".join(headers)
        sections.append(TextSection(
            section_index=0,
            heading="CSV Headers",
            level=1,
            text=header_text,
            char_count=len(header_text),
            word_count=len(header_text.split()),
            line_start=1,
            line_end=1,
        ))
        
        # Group data rows into sections (e.g., 50 rows per section)
        rows_per_section = 50
        for i in range(0, len(data_rows), rows_per_section):
            chunk = data_rows[i:i + rows_per_section]
            chunk_text_lines = [" | ".join(row) for row in chunk]
            chunk_text = "\n".join(chunk_text_lines)
            
            sections.append(TextSection(
                section_index=len(sections),
                heading=f"Rows {i+2}-{min(i+rows_per_section+1, len(rows))}",
                level=2,
                text=chunk_text,
                char_count=len(chunk_text),
                word_count=len(chunk_text.split()),
                line_start=i + 2,
                line_end=min(i + rows_per_section + 1, len(rows)),
            ))
        
        total_chars = sum(s.char_count for s in sections)
        total_words = sum(s.word_count for s in sections)
        
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        document_id = f"{file_path.stem}_{content_hash}"
        
        return LoadedTextDocument(
            document_id=document_id,
            filename=file_path.name,
            file_path=str(file_path.absolute()),
            file_size=file_size,
            mime_type=mime_type,
            sections=sections,
            total_sections=len(sections),
            total_chars=total_chars,
            total_words=total_words,
            total_lines=total_lines,
            encoding=encoding,
            metadata={
                "header_count": len(headers),
                "data_row_count": len(data_rows),
            },
            content_hash=content_hash,
            csv_headers=headers,
            csv_row_count=len(data_rows),
        )
    
    def load_multiple(self, file_paths: List[Union[str, Path]]) -> List[LoadedTextDocument]:
        """Load multiple text files."""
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
        """Extract plain text from file (for quick preview)."""
        doc = self.load(file_path)
        return "\n\n".join(section.text for section in doc.sections)


# Convenience functions
def load_txt(file_path: Union[str, Path]) -> LoadedTextDocument:
    """Load a plain text file."""
    loader = TextLoader()
    return loader.load(file_path)


def load_markdown(file_path: Union[str, Path]) -> LoadedTextDocument:
    """Load a Markdown file."""
    loader = TextLoader()
    return loader.load(file_path)


def load_csv(file_path: Union[str, Path]) -> LoadedTextDocument:
    """Load a CSV file."""
    loader = TextLoader()
    return loader.load(file_path)