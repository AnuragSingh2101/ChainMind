"""
Text Processing Module for SupplyChain Copilot.
Provides text cleaning and chunking functionality.
"""
from .text_cleaner import TextCleaner, CleaningResult, clean_text, clean_pages
from .chunking import (
    ChunkingStrategy,
    TextChunk,
    ChunkingResult,
    FixedSizeChunker,
    RecursiveChunker,
    SentenceChunker,
    Chunker,
    create_chunker,
    chunk_text,
)

__all__ = [
    # Text cleaning
    "TextCleaner",
    "CleaningResult",
    "clean_text",
    "clean_pages",
    # Chunking
    "ChunkingStrategy",
    "TextChunk",
    "ChunkingResult",
    "FixedSizeChunker",
    "RecursiveChunker",
    "SentenceChunker",
    "Chunker",
    "create_chunker",
    "chunk_text",
]