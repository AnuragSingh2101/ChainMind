"""
Text Chunking Module for SupplyChain Copilot.
Implements multiple chunking strategies with metadata preservation.
"""
import hashlib
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any, Iterator
from pathlib import Path

from ..config import get_settings
from ..utils.logging_config import LoggerMixin


class ChunkingStrategy(str, Enum):
    """Supported chunking strategies."""
    FIXED = "fixed"
    RECURSIVE = "recursive"
    SENTENCE = "sentence"


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata."""
    chunk_id: str
    document_id: str
    filename: str
    text: str
    char_count: int
    word_count: int
    token_count: int
    # Position metadata
    page_number: Optional[int] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    section: Optional[str] = None
    section_level: int = 0
    char_start: int = 0
    char_end: int = 0
    chunk_index: int = 0
    # Content hash for deduplication
    content_hash: str = ""
    # Overlap info
    overlap_prev: int = 0
    overlap_next: int = 0


@dataclass
class ChunkingResult:
    """Result of chunking operation."""
    chunks: List[TextChunk]
    strategy: ChunkingStrategy
    chunk_size: int
    chunk_overlap: int
    total_chunks: int
    total_chars: int
    stats: Dict[str, Any]


class BaseChunker(LoggerMixin):
    """Base class for chunkers."""
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        max_chunk_length: int = 1024,
        min_chunk_length: int = 50,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_chunk_length = max_chunk_length
        self.min_chunk_length = min_chunk_length
        self.logger.info(f"Initialized {self.__class__.__name__}: size={chunk_size}, overlap={chunk_overlap}")
    
    def _generate_chunk_id(self, document_id: str, index: int, text: str) -> str:
        """Generate unique chunk ID."""
        content_hash = hashlib.sha256(text.encode()).hexdigest()[:8]
        return f"{document_id}_chunk{index}_{content_hash}"
    
    def _count_tokens(self, text: str) -> int:
        """Estimate token count (rough approximation: 1 token ≈ 4 chars)."""
        return max(1, len(text) // 4)
    
    def _create_chunk(
        self,
        document_id: str,
        filename: str,
        text: str,
        index: int,
        char_start: int,
        char_end: int,
        page_number: Optional[int] = None,
        section: Optional[str] = None,
        section_level: int = 0,
        overlap_prev: int = 0,
        overlap_next: int = 0,
    ) -> TextChunk:
        """Create a TextChunk with metadata."""
        content_hash = hashlib.sha256(text.encode()).hexdigest()[:16]
        return TextChunk(
            chunk_id=self._generate_chunk_id(document_id, index, text),
            document_id=document_id,
            filename=filename,
            text=text,
            char_count=len(text),
            word_count=len(text.split()),
            token_count=self._count_tokens(text),
            page_number=page_number,
            section=section,
            section_level=section_level,
            char_start=char_start,
            char_end=char_end,
            chunk_index=index,
            content_hash=content_hash,
            overlap_prev=overlap_prev,
            overlap_next=overlap_next,
        )


class FixedSizeChunker(BaseChunker):
    """Fixed-size character-based chunking with overlap."""
    
    def chunk(self, text: str, document_id: str, filename: str, 
              page_number: Optional[int] = None,
              section: Optional[str] = None,
              section_level: int = 0) -> ChunkingResult:
        """Chunk text into fixed-size pieces."""
        if not text or not text.strip():
            return ChunkingResult(
                chunks=[],
                strategy=ChunkingStrategy.FIXED,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                total_chunks=0,
                total_chars=0,
                stats={},
            )
        
        chunks = []
        step = self.chunk_size - self.chunk_overlap
        index = 0
        
        for start in range(0, len(text), step):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]
            
            # Skip chunks that are too small (except possibly the last one)
            if len(chunk_text) < self.min_chunk_length and end < len(text):
                continue
            
            # Calculate overlap
            overlap_prev = min(self.chunk_overlap, start) if index > 0 else 0
            overlap_next = self.chunk_overlap if end < len(text) else 0
            
            chunk = self._create_chunk(
                document_id=document_id,
                filename=filename,
                text=chunk_text,
                index=index,
                char_start=start,
                char_end=end,
                page_number=page_number,
                section=section,
                section_level=section_level,
                overlap_prev=overlap_prev,
                overlap_next=overlap_next,
            )
            chunks.append(chunk)
            index += 1
            
            if end >= len(text):
                break
        
        total_chars = sum(c.char_count for c in chunks)
        
        return ChunkingResult(
            chunks=chunks,
            strategy=ChunkingStrategy.FIXED,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            total_chunks=len(chunks),
            total_chars=total_chars,
            stats={
                "avg_chunk_size": total_chars / len(chunks) if chunks else 0,
                "min_chunk_size": min((c.char_count for c in chunks), default=0),
                "max_chunk_size": max((c.char_count for c in chunks), default=0),
            }
        )


class RecursiveChunker(BaseChunker):
    """
    Recursive chunking that respects document structure.
    Splits by: paragraphs → sentences → tokens
    """
    
    # Separators in order of preference
    SEPARATORS = [
        "\n\n",      # Paragraphs
        "\n",        # Lines
        ". ",        # Sentences
        "? ",        # Questions
        "! ",        # Exclamations
        "; ",        # Semicolons
        ", ",        # Commas
        " ",         # Words
        "",          # Characters
    ]
    
    def chunk(self, text: str, document_id: str, filename: str,
              page_number: Optional[int] = None,
              section: Optional[str] = None,
              section_level: int = 0) -> ChunkingResult:
        """Chunk text recursively respecting structure."""
        if not text or not text.strip():
            return ChunkingResult(
                chunks=[],
                strategy=ChunkingStrategy.RECURSIVE,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                total_chunks=0,
                total_chars=0,
                stats={},
            )
        
        # Split text into initial chunks using recursive splitting
        splits = self._split_text(text)
        
        # Merge splits into chunks of target size
        chunks = self._merge_splits(splits, document_id, filename, page_number, section, section_level)
        
        total_chars = sum(c.char_count for c in chunks)
        
        return ChunkingResult(
            chunks=chunks,
            strategy=ChunkingStrategy.RECURSIVE,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            total_chunks=len(chunks),
            total_chars=total_chars,
            stats={
                "avg_chunk_size": total_chars / len(chunks) if chunks else 0,
                "min_chunk_size": min((c.char_count for c in chunks), default=0),
                "max_chunk_size": max((c.char_count for c in chunks), default=0),
                "initial_splits": len(splits),
            }
        )
    
    def _split_text(self, text: str) -> List[str]:
        """Recursively split text using separators."""
        return self._split_recursive(text, self.SEPARATORS)
    
    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text by separators."""
        if not separators:
            return [text]
        
        separator = separators[0]
        remaining_separators = separators[1:]
        
        if separator == "":
            # Character-level split
            return list(text)
        
        splits = text.split(separator)
        
        # If splitting didn't reduce size enough, try next separator
        if len(splits) == 1 and remaining_separators:
            return self._split_recursive(text, remaining_separators)
        
        # Process each split
        result = []
        for i, split in enumerate(splits):
            if i > 0:
                # Add separator back (except for last)
                split = separator + split
            
            if len(split) > self.chunk_size and remaining_separators:
                # Recursively split large pieces
                result.extend(self._split_recursive(split, remaining_separators))
            else:
                result.append(split)
        
        return result
    
    def _merge_splits(
        self,
        splits: List[str],
        document_id: str,
        filename: str,
        page_number: Optional[int],
        section: Optional[str],
        section_level: int,
    ) -> List[TextChunk]:
        """Merge splits into chunks of target size with overlap."""
        chunks = []
        current_chunk = ""
        current_start = 0
        index = 0
        
        for split in splits:
            # If adding this split would exceed max size, finalize current chunk
            if current_chunk and len(current_chunk) + len(split) > self.max_chunk_length:
                if len(current_chunk) >= self.min_chunk_length:
                    chunk = self._create_chunk(
                        document_id=document_id,
                        filename=filename,
                        text=current_chunk,
                        index=index,
                        char_start=current_start,
                        char_end=current_start + len(current_chunk),
                        page_number=page_number,
                        section=section,
                        section_level=section_level,
                        overlap_prev=self.chunk_overlap if index > 0 else 0,
                        overlap_next=self.chunk_overlap,
                    )
                    chunks.append(chunk)
                    index += 1
                
                # Start new chunk with overlap
                overlap_text = current_chunk[-self.chunk_overlap:] if self.chunk_overlap < len(current_chunk) else current_chunk
                current_chunk = overlap_text + split
                current_start = current_start + len(current_chunk) - len(overlap_text) - len(split)
            else:
                if not current_chunk:
                    current_start = len("".join(splits[:splits.index(split)])) if split in splits else 0
                current_chunk += split
        
        # Don't forget the last chunk
        if current_chunk and len(current_chunk) >= self.min_chunk_length:
            chunk = self._create_chunk(
                document_id=document_id,
                filename=filename,
                text=current_chunk,
                index=index,
                char_start=current_start,
                char_end=current_start + len(current_chunk),
                page_number=page_number,
                section=section,
                section_level=section_level,
                overlap_prev=self.chunk_overlap if index > 0 else 0,
                overlap_next=0,
            )
            chunks.append(chunk)
        
        return chunks


class SentenceChunker(BaseChunker):
    """Sentence-based chunking using regex (no external dependencies)."""
    
    # Simple sentence boundary regex (works for English)
    SENTENCE_PATTERN = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    
    def chunk(self, text: str, document_id: str, filename: str,
              page_number: Optional[int] = None,
              section: Optional[str] = None,
              section_level: int = 0) -> ChunkingResult:
        """Chunk text by sentences, grouping into target-size chunks."""
        if not text or not text.strip():
            return ChunkingResult(
                chunks=[],
                strategy=ChunkingStrategy.SENTENCE,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                total_chunks=0,
                total_chars=0,
                stats={},
            )
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        # Group sentences into chunks
        chunks = self._group_sentences(
            sentences, document_id, filename, page_number, section, section_level
        )
        
        total_chars = sum(c.char_count for c in chunks)
        
        return ChunkingResult(
            chunks=chunks,
            strategy=ChunkingStrategy.SENTENCE,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            total_chunks=len(chunks),
            total_chars=total_chars,
            stats={
                "avg_chunk_size": total_chars / len(chunks) if chunks else 0,
                "total_sentences": len(sentences),
                "avg_sentences_per_chunk": len(sentences) / len(chunks) if chunks else 0,
            }
        )
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Split by sentence boundaries
        parts = self.SENTENCE_PATTERN.split(text)
        
        # Clean up
        sentences = []
        for part in parts:
            part = part.strip()
            if part:
                sentences.append(part)
        
        return sentences
    
    def _group_sentences(
        self,
        sentences: List[str],
        document_id: str,
        filename: str,
        page_number: Optional[int],
        section: Optional[str],
        section_level: int,
    ) -> List[TextChunk]:
        """Group sentences into chunks of target size."""
        chunks = []
        current_chunk = ""
        current_sentences = []
        current_start = 0
        index = 0
        
        for sentence in sentences:
            # Estimate size if we add this sentence
            new_size = len(current_chunk) + len(sentence) + (1 if current_chunk else 0)
            
            if current_chunk and new_size > self.chunk_size:
                # Finalize current chunk
                if len(current_chunk) >= self.min_chunk_length:
                    chunk = self._create_chunk(
                        document_id=document_id,
                        filename=filename,
                        text=current_chunk,
                        index=index,
                        char_start=current_start,
                        char_end=current_start + len(current_chunk),
                        page_number=page_number,
                        section=section,
                        section_level=section_level,
                        overlap_prev=self.chunk_overlap if index > 0 else 0,
                        overlap_next=self.chunk_overlap,
                    )
                    chunks.append(chunk)
                    index += 1
                
                # Start new chunk with overlap sentences
                overlap_chars = 0
                overlap_sentences = []
                for s in reversed(current_sentences):
                    if overlap_chars + len(s) <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_chars += len(s) + 1
                    else:
                        break
                
                current_chunk = " ".join(overlap_sentences + [sentence])
                current_sentences = overlap_sentences + [sentence]
                current_start = current_start + len(current_chunk) - overlap_chars - len(sentence) - 1
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
                    current_start = text.index(sentence) if sentence in text else 0
                current_sentences.append(sentence)
        
        # Last chunk
        if current_chunk and len(current_chunk) >= self.min_chunk_length:
            chunk = self._create_chunk(
                document_id=document_id,
                filename=filename,
                text=current_chunk,
                index=index,
                char_start=current_start,
                char_end=current_start + len(current_chunk),
                page_number=page_number,
                section=section,
                section_level=section_level,
                overlap_prev=self.chunk_overlap if index > 0 else 0,
                overlap_next=0,
            )
            chunks.append(chunk)
        
        return chunks


class Chunker(LoggerMixin):
    """
    Main chunking interface that selects strategy and processes documents.
    """
    
    def __init__(self):
        """Initialize chunker with configuration."""
        settings = get_settings()
        cfg = settings.processing.chunking
        
        self.strategy = ChunkingStrategy(cfg.strategy)
        self.chunk_size = cfg.chunk_size
        self.chunk_overlap = cfg.chunk_overlap
        self.max_chunk_length = cfg.max_chunk_length
        self.min_chunk_length = cfg.min_chunk_length
        self.preserve_sentences = cfg.preserve_sentences
        self.preserve_paragraphs = cfg.preserve_paragraphs
        
        # Initialize strategy-specific chunkers
        self._chunkers = {
            ChunkingStrategy.FIXED: FixedSizeChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                max_chunk_length=self.max_chunk_length,
                min_chunk_length=self.min_chunk_length,
            ),
            ChunkingStrategy.RECURSIVE: RecursiveChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                max_chunk_length=self.max_chunk_length,
                min_chunk_length=self.min_chunk_length,
            ),
            ChunkingStrategy.SENTENCE: SentenceChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                max_chunk_length=self.max_chunk_length,
                min_chunk_length=self.min_chunk_length,
            ),
        }
        
        self.logger.info(f"Chunker initialized with strategy={self.strategy.value}")
    
    def chunk_document(
        self,
        text: str,
        document_id: str,
        filename: str,
        page_number: Optional[int] = None,
        section: Optional[str] = None,
        section_level: int = 0,
    ) -> ChunkingResult:
        """
        Chunk a single document/text.
        
        Args:
            text: Text to chunk
            document_id: Source document ID
            filename: Source filename
            page_number: Page number (if applicable)
            section: Section heading (if applicable)
            section_level: Heading level (if applicable)
            
        Returns:
            ChunkingResult with chunks and metadata
        """
        chunker = self._chunkers[self.strategy]
        return chunker.chunk(
            text=text,
            document_id=document_id,
            filename=filename,
            page_number=page_number,
            section=section,
            section_level=section_level,
        )
    
    def chunk_pages(
        self,
        page_texts: List[str],
        document_id: str,
        filename: str,
        sections: Optional[List[Dict[str, Any]]] = None,
    ) -> List[TextChunk]:
        """
        Chunk multiple pages with page-level metadata.
        
        Args:
            page_texts: List of page texts
            document_id: Source document ID
            filename: Source filename
            sections: Optional list of section info per page
            
        Returns:
            List of all chunks across pages
        """
        all_chunks = []
        global_index = 0
        
        for page_idx, page_text in enumerate(page_texts):
            page_num = page_idx + 1
            
            # Get section info for this page
            page_section = None
            page_section_level = 0
            if sections and page_idx < len(sections):
                page_section = sections[page_idx].get("heading")
                page_section_level = sections[page_idx].get("level", 0)
            
            result = self.chunk_document(
                text=page_text,
                document_id=document_id,
                filename=filename,
                page_number=page_num,
                section=page_section,
                section_level=page_section_level,
            )
            
            # Update global chunk indices
            for chunk in result.chunks:
                chunk.chunk_index = global_index
                all_chunks.append(chunk)
                global_index += 1
        
        self.logger.info(f"Chunked {len(page_texts)} pages into {len(all_chunks)} chunks")
        return all_chunks
    
    def chunk_loaded_document(self, loaded_doc: Any) -> List[TextChunk]:
        """
        Chunk a loaded document (from ingestion loaders).
        
        Args:
            loaded_doc: LoadedDocument, LoadedDOCXDocument, or LoadedTextDocument
            
        Returns:
            List of TextChunk objects
        """
        # Determine document type and extract pages/sections
        if hasattr(loaded_doc, 'pages'):  # PDF
            page_texts = [p.text for p in loaded_doc.pages]
            sections = [{"heading": f"Page {p.page_number}", "level": 1} for p in loaded_doc.pages]
            return self.chunk_pages(page_texts, loaded_doc.document_id, loaded_doc.filename, sections)
        
        elif hasattr(loaded_doc, 'sections'):  # DOCX or Text
            all_chunks = []
            global_index = 0
            
            for section in loaded_doc.sections:
                result = self.chunk_document(
                    text=section.text,
                    document_id=loaded_doc.document_id,
                    filename=loaded_doc.filename,
                    section=section.heading,
                    section_level=section.level,
                )
                
                for chunk in result.chunks:
                    chunk.chunk_index = global_index
                    all_chunks.append(chunk)
                    global_index += 1
            
            self.logger.info(f"Chunked {loaded_doc.total_sections} sections into {len(all_chunks)} chunks")
            return all_chunks
        
        else:
            # Fallback: treat as single text
            result = self.chunk_document(
                text=getattr(loaded_doc, 'text', str(loaded_doc)),
                document_id=getattr(loaded_doc, 'document_id', 'unknown'),
                filename=getattr(loaded_doc, 'filename', 'unknown'),
            )
            return result.chunks


def create_chunker() -> Chunker:
    """Create a Chunker instance with configuration."""
    return Chunker()


def chunk_text(
    text: str,
    document_id: str,
    filename: str,
    strategy: Optional[ChunkingStrategy] = None,
    **kwargs
) -> ChunkingResult:
    """Convenience function to chunk text."""
    chunker = create_chunker()
    if strategy:
        chunker.strategy = strategy
    return chunker.chunk_document(text, document_id, filename, **kwargs)