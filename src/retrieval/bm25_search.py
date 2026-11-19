"""
BM25 Keyword Search Module for SupplyChain Copilot.
Implements BM25 ranking for keyword-based retrieval.
"""
import logging
import math
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Set
from collections import Counter

import numpy as np

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..vectorstore.chroma_store import ChromaVectorStore, SearchResult, TextChunk


@dataclass
class BM25Config:
    """Configuration for BM25 search."""
    top_k: int = 10
    k1: float = 1.2
    b: float = 0.75
    filter_metadata: Optional[Dict[str, Any]] = None


class BM25Index(LoggerMixin):
    """
    BM25 Index for keyword-based search.
    
    Features:
    - Inverted index construction
    - BM25 scoring (TF-IDF variant)
    - Configurable k1 and b parameters
    - Incremental updates
    - Metadata filtering
    """
    
    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        config: Optional[BM25Config] = None,
    ):
        """
        Initialize BM25 index.
        
        Args:
            vector_store: ChromaVectorStore to index
            config: BM25 configuration
        """
        settings = get_settings()
        ret_cfg = settings.retrieval.bm25
        
        self.vector_store = vector_store
        self.config = config or BM25Config(
            top_k=ret_cfg.top_k,
            k1=ret_cfg.k1,
            b=ret_cfg.b,
        )
        
        # Index data structures
        self._documents: List[TextChunk] = []
        self._doc_freqs: Dict[str, int] = {}  # term -> doc frequency
        self._term_freqs: List[Dict[str, int]] = []  # per-doc term frequencies
        self._doc_lengths: List[int] = []  # per-doc length (in tokens)
        self._avg_doc_length: float = 0.0
        self._total_docs: int = 0
        self._built: bool = False
        
        self.logger.info(
            f"BM25Index initialized: k1={self.config.k1}, b={self.config.b}"
        )
    
    def build(self, chunks: Optional[List[TextChunk]] = None) -> None:
        """
        Build BM25 index from chunks.
        
        Args:
            chunks: List of TextChunk objects (if None, loads from vector store)
        """
        if chunks is None:
            if self.vector_store is None:
                from ..vectorstore import create_vector_store
                self.vector_store = create_vector_store()
            
            # Get all chunks from vector store
            stats = self.vector_store.get_stats()
            if stats.total_chunks == 0:
                self.logger.warning("No chunks in vector store to index")
                return
            
            # Load all documents (we need to iterate)
            # For now, we'll load from the collection directly
            result = self.vector_store.collection.get(include=["documents", "metadatas"])
            chunks = []
            if result["ids"]:
                for chunk_id, document, metadata in zip(
                    result["ids"], result["documents"], result["metadatas"]
                ):
                    chunks.append(TextChunk(
                        chunk_id=chunk_id,
                        document_id=metadata.get("document_id", ""),
                        filename=metadata.get("filename", ""),
                        text=document,
                        char_count=int(metadata.get("char_count", 0)),
                        word_count=int(metadata.get("word_count", 0)),
                        token_count=int(metadata.get("token_count", 0)),
                        page_number=int(metadata["page_number"]) if metadata.get("page_number") else None,
                        section=metadata.get("section") or None,
                        section_level=int(metadata.get("section_level", 0)),
                        char_start=int(metadata.get("char_start", 0)),
                        char_end=int(metadata.get("char_end", 0)),
                        chunk_index=int(metadata.get("chunk_index", 0)),
                        content_hash=metadata.get("content_hash", ""),
                    ))
        
        self._documents = chunks
        self._total_docs = len(chunks)
        
        if self._total_docs == 0:
            self.logger.warning("No documents to index")
            return
        
        # Build index
        self._doc_freqs = {}
        self._term_freqs = []
        self._doc_lengths = []
        
        for chunk in chunks:
            # Tokenize
            tokens = self._tokenize(chunk.text)
            doc_length = len(tokens)
            self._doc_lengths.append(doc_length)
            
            # Count term frequencies
            tf = Counter(tokens)
            self._term_freqs.append(dict(tf))
            
            # Update document frequencies
            for term in set(tokens):
                self._doc_freqs[term] = self._doc_freqs.get(term, 0) + 1
        
        # Compute average document length
        self._avg_doc_length = sum(self._doc_lengths) / self._total_docs if self._total_docs > 0 else 0
        
        self._built = True
        self.logger.info(f"BM25 index built: {self._total_docs} docs, "
                        f"{len(self._doc_freqs)} unique terms, "
                        f"avg doc length: {self._avg_doc_length:.1f}")
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for BM25."""
        # Lowercase and split on non-alphanumeric
        import re
        tokens = re.findall(r'\b\w+\b', text.lower())
        # Filter out very short tokens
        return [t for t in tokens if len(t) > 1]
    
    def _compute_idf(self, term: str) -> float:
        """Compute IDF for a term."""
        df = self._doc_freqs.get(term, 0)
        if df == 0:
            return 0.0
        # BM25 IDF formula
        return math.log((self._total_docs - df + 0.5) / (df + 0.5) + 1.0)
    
    def _compute_bm25_score(self, query_tokens: List[str], doc_idx: int) -> float:
        """Compute BM25 score for a document."""
        if doc_idx >= self._total_docs:
            return 0.0
        
        tf_dict = self._term_freqs[doc_idx]
        doc_length = self._doc_lengths[doc_idx]
        
        score = 0.0
        k1 = self.config.k1
        b = self.config.b
        
        for term in query_tokens:
            tf = tf_dict.get(term, 0)
            if tf == 0:
                continue
            
            idf = self._compute_idf(term)
            
            # BM25 formula
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * (doc_length / self._avg_doc_length))
            score += idf * (numerator / denominator)
        
        return score
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Search using BM25.
        
        Args:
            query: Search query
            top_k: Number of results
            filter_metadata: Metadata filter
            
        Returns:
            List of SearchResult objects
        """
        if not self._built:
            self.build()
        
        if not query or not query.strip() or self._total_docs == 0:
            return []
        
        top_k = top_k or self.config.top_k
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        
        if not query_tokens:
            return []
        
        # Score all documents
        scores = []
        for i in range(self._total_docs):
            # Apply metadata filter
            if filter_metadata:
                chunk = self._documents[i]
                match = True
                for key, value in filter_metadata.items():
                    chunk_value = getattr(chunk, key, None)
                    if chunk_value != value:
                        match = False
                        break
                if not match:
                    continue
            
            score = self._compute_bm25_score(query_tokens, i)
            if score > 0:
                scores.append((i, score))
        
        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        
        # Create results
        results = []
        for rank, (doc_idx, score) in enumerate(scores[:top_k]):
            chunk = self._documents[doc_idx]
            results.append(SearchResult(
                chunk=chunk,
                score=score,
                rank=rank + 1,
            ))
        
        self.logger.debug(f"BM25 search for '{query[:50]}...' returned {len(results)} results")
        return results
    
    def add_documents(self, chunks: List[TextChunk]) -> None:
        """Incrementally add documents to index."""
        if not self._built:
            self.build(chunks)
            return
        
        # Add new documents
        start_idx = self._total_docs
        
        for chunk in chunks:
            tokens = self._tokenize(chunk.text)
            doc_length = len(tokens)
            
            self._documents.append(chunk)
            self._doc_lengths.append(doc_length)
            
            tf = Counter(tokens)
            self._term_freqs.append(dict(tf))
            
            for term in set(tokens):
                self._doc_freqs[term] = self._doc_freqs.get(term, 0) + 1
        
        self._total_docs = len(self._documents)
        self._avg_doc_length = sum(self._doc_lengths) / self._total_docs
        
        self.logger.info(f"Added {len(chunks)} documents to BM25 index. Total: {self._total_docs}")
    
    def remove_document(self, document_id: str) -> int:
        """Remove all chunks for a document from index."""
        # Find indices to remove
        indices_to_remove = [
            i for i, chunk in enumerate(self._documents)
            if chunk.document_id == document_id
        ]
        
        if not indices_to_remove:
            return 0
        
        # Remove in reverse order to maintain indices
        for idx in reversed(indices_to_remove):
            # Update document frequencies
            tf_dict = self._term_freqs[idx]
            for term in tf_dict:
                self._doc_freqs[term] -= 1
                if self._doc_freqs[term] <= 0:
                    del self._doc_freqs[term]
            
            # Remove from lists
            del self._documents[idx]
            del self._term_freqs[idx]
            del self._doc_lengths[idx]
        
        self._total_docs = len(self._documents)
        self._avg_doc_length = sum(self._doc_lengths) / self._total_docs if self._total_docs > 0 else 0
        
        self.logger.info(f"Removed {len(indices_to_remove)} chunks for document {document_id}")
        return len(indices_to_remove)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        return {
            "total_documents": self._total_docs,
            "unique_terms": len(self._doc_freqs),
            "avg_doc_length": self._avg_doc_length,
            "built": self._built,
            "k1": self.config.k1,
            "b": self.config.b,
        }


class BM25Search(LoggerMixin):
    """High-level BM25 search interface."""
    
    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        config: Optional[BM25Config] = None,
    ):
        """Initialize BM25 search."""
        self.index = BM25Index(vector_store=vector_store, config=config)
        self.logger.info("BM25Search initialized")
    
    def build_index(self, chunks: Optional[List[TextChunk]] = None) -> None:
        """Build or rebuild the BM25 index."""
        self.index.build(chunks)
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Search using BM25."""
        return self.index.search(query, top_k, filter_metadata)
    
    def add_chunks(self, chunks: List[TextChunk]) -> None:
        """Add chunks to index."""
        self.index.add_documents(chunks)
    
    def remove_document(self, document_id: str) -> int:
        """Remove document from index."""
        return self.index.remove_document(document_id)


def create_bm25_search(
    vector_store: Optional[ChromaVectorStore] = None,
    top_k: int = 10,
    k1: float = 1.2,
    b: float = 0.75,
) -> BM25Search:
    """Create a BM25Search instance."""
    config = BM25Config(top_k=top_k, k1=k1, b=b)
    return BM25Search(vector_store=vector_store, config=config)