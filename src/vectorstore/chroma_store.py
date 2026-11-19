"""
Vector Database Module for SupplyChain Copilot.
Uses ChromaDB for persistent vector storage with metadata.
"""
import logging
import uuid
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any, Union, Tuple
from pathlib import Path

import numpy as np

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from ..processing.chunking import TextChunk


@dataclass
class VectorStoreStats:
    """Statistics about the vector store."""
    collection_name: str
    total_chunks: int
    total_documents: int
    embedding_dimension: int
    persist_directory: str
    distance_metric: str


@dataclass
class SearchResult:
    """Result from vector search."""
    chunk: TextChunk
    score: float
    rank: int


class ChromaVectorStore(LoggerMixin):
    """
    ChromaDB-based vector store for document chunks.
    
    Features:
    - Persistent storage
    - Metadata filtering
    - Semantic similarity search
    - Document/chunk management
    - Duplicate prevention
    - Collection statistics
    """
    
    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        distance_metric: Optional[str] = None,
    ):
        """
        Initialize ChromaDB vector store.
        
        Args:
            persist_directory: Directory for persistent storage
            collection_name: Collection name
            distance_metric: Distance metric (cosine, l2, ip)
        """
        settings = get_settings()
        vs_cfg = settings.vectorstore
        
        self.persist_directory = persist_directory or vs_cfg.persist_directory
        self.collection_name = collection_name or vs_cfg.collection_name
        self.distance_metric = distance_metric or vs_cfg.distance_metric
        
        # ChromaDB settings
        self.hnsw_space = vs_cfg.hnsw_space
        self.hnsw_construction_ef = vs_cfg.hnsw_construction_ef
        self.hnsw_search_ef = vs_cfg.hnsw_search_ef
        self.hnsw_m = vs_cfg.hnsw_m
        
        # Initialize client and collection
        self._client = None
        self._collection = None
        
        # Ensure persist directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        
        self.logger.info(
            f"ChromaVectorStore initialized: "
            f"persist_dir={self.persist_directory}, "
            f"collection={self.collection_name}, "
            f"metric={self.distance_metric}"
        )
    
    @property
    def client(self):
        """Lazy load ChromaDB client."""
        if self._client is None:
            self._init_client()
        return self._client
    
    @property
    def collection(self):
        """Lazy load/get collection."""
        if self._collection is None:
            self._init_collection()
        return self._collection
    
    def _init_client(self) -> None:
        """Initialize ChromaDB persistent client."""
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            
            self._client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                ),
            )
            self.logger.info("ChromaDB client initialized")
        except ImportError:
            self.logger.error("chromadb not installed. Run: pip install chromadb")
            raise
        except Exception as e:
            self.logger.error(f"Failed to initialize ChromaDB client: {e}")
            raise
    
    def _init_collection(self) -> None:
        """Get or create collection."""
        try:
            # Try to get existing collection
            self._collection = self.client.get_collection(name=self.collection_name)
            self.logger.info(f"Loaded existing collection: {self.collection_name}")
        except Exception:
            # Create new collection
            self._collection = self.client.create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": self.hnsw_space,
                    "hnsw:construction_ef": self.hnsw_construction_ef,
                    "hnsw:search_ef": self.hnsw_search_ef,
                    "hnsw:m": self.hnsw_m,
                },
            )
            self.logger.info(f"Created new collection: {self.collection_name}")
    
    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray) -> List[str]:
        """
        Add chunks with embeddings to the vector store.
        
        Args:
            chunks: List of TextChunk objects
            embeddings: Numpy array of embeddings (n_chunks, dim)
            
        Returns:
            List of chunk IDs that were added
        """
        if not chunks:
            return []
        
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(f"Chunk count ({len(chunks)}) != embedding count ({embeddings.shape[0]})")
        
        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        embedding_list = embeddings.tolist()
        
        for i, chunk in enumerate(chunks):
            # Use chunk_id as ID
            chunk_id = chunk.chunk_id
            ids.append(chunk_id)
            documents.append(chunk.text)
            
            # Prepare metadata (ChromaDB requires string values)
            metadata = {
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "page_number": str(chunk.page_number) if chunk.page_number else "",
                "section": chunk.section or "",
                "section_level": str(chunk.section_level),
                "char_start": str(chunk.char_start),
                "char_end": str(chunk.char_end),
                "chunk_index": str(chunk.chunk_index),
                "content_hash": chunk.content_hash,
                "char_count": str(chunk.char_count),
                "word_count": str(chunk.word_count),
                "token_count": str(chunk.token_count),
            }
            metadatas.append(metadata)
        
        # Add to collection (upsert to handle duplicates)
        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embedding_list,
        )
        
        self.logger.info(f"Added/updated {len(chunks)} chunks to vector store")
        return ids
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        """
        Search for similar chunks.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filter_metadata: Metadata filter (e.g., {"filename": "doc.pdf"})
            score_threshold: Minimum similarity score
            
        Returns:
            List of SearchResult objects
        """
        # Prepare where filter for ChromaDB
        where = None
        if filter_metadata:
            where = {}
            for key, value in filter_metadata.items():
                where[key] = {"$eq": value}
        
        # Query collection
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        
        # Convert to SearchResult objects
        search_results = []
        
        if results["ids"] and results["ids"][0]:
            for rank, (chunk_id, document, metadata, distance) in enumerate(zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )):
                # Convert distance to similarity score
                # For cosine: similarity = 1 - distance
                # For L2: similarity = 1 / (1 + distance)
                if self.distance_metric == "cosine":
                    score = 1.0 - distance
                elif self.distance_metric == "l2":
                    score = 1.0 / (1.0 + distance)
                else:  # ip (inner product)
                    score = distance
                
                # Apply score threshold
                if score_threshold is not None and score < score_threshold:
                    continue
                
                # Reconstruct TextChunk from metadata
                chunk = TextChunk(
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
                )
                
                search_results.append(SearchResult(
                    chunk=chunk,
                    score=score,
                    rank=rank + 1,
                ))
        
        self.logger.debug(f"Vector search returned {len(search_results)} results")
        return search_results
    
    def search_by_text(
        self,
        query_text: str,
        embedder: Any,
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        """
        Search by text (embeds query internally).
        
        Args:
            query_text: Query text
            embedder: Embedder instance
            top_k: Number of results
            filter_metadata: Metadata filter
            score_threshold: Minimum score
            
        Returns:
            List of SearchResult objects
        """
        query_embedding = embedder.encode_single(query_text)
        return self.search(query_embedding, top_k, filter_metadata, score_threshold)
    
    def get_chunk(self, chunk_id: str) -> Optional[TextChunk]:
        """Get a specific chunk by ID."""
        try:
            result = self.collection.get(
                ids=[chunk_id],
                include=["documents", "metadatas"],
            )
            
            if result["ids"]:
                metadata = result["metadatas"][0]
                document = result["documents"][0]
                
                return TextChunk(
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
                )
        except Exception as e:
            self.logger.error(f"Failed to get chunk {chunk_id}: {e}")
        
        return None
    
    def delete_document(self, document_id: str) -> int:
        """
        Delete all chunks for a document.
        
        Args:
            document_id: Document ID to delete
            
        Returns:
            Number of chunks deleted
        """
        try:
            # Find all chunks for this document
            result = self.collection.get(
                where={"document_id": {"$eq": document_id}},
                include=["metadatas"],
            )
            
            if result["ids"]:
                chunk_ids = result["ids"]
                self.collection.delete(ids=chunk_ids)
                self.logger.info(f"Deleted {len(chunk_ids)} chunks for document {document_id}")
                return len(chunk_ids)
        except Exception as e:
            self.logger.error(f"Failed to delete document {document_id}: {e}")
        
        return 0
    
    def delete_chunks(self, chunk_ids: List[str]) -> int:
        """Delete specific chunks by IDs."""
        if not chunk_ids:
            return 0
        
        try:
            self.collection.delete(ids=chunk_ids)
            self.logger.info(f"Deleted {len(chunk_ids)} chunks")
            return len(chunk_ids)
        except Exception as e:
            self.logger.error(f"Failed to delete chunks: {e}")
            return 0
    
    def get_document_chunks(self, document_id: str) -> List[TextChunk]:
        """Get all chunks for a document."""
        try:
            result = self.collection.get(
                where={"document_id": {"$eq": document_id}},
                include=["documents", "metadatas"],
            )
            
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
            
            return chunks
        except Exception as e:
            self.logger.error(f"Failed to get chunks for document {document_id}: {e}")
            return []
    
    def get_stats(self) -> VectorStoreStats:
        """Get collection statistics."""
        try:
            count = self.collection.count()
            
            # Get unique document IDs
            result = self.collection.get(include=["metadatas"])
            document_ids = set()
            if result["metadatas"]:
                for metadata in result["metadatas"]:
                    document_ids.add(metadata.get("document_id", ""))
            
            return VectorStoreStats(
                collection_name=self.collection_name,
                total_chunks=count,
                total_documents=len(document_ids),
                embedding_dimension=self.client.get_collection(self.collection_name).metadata.get("embedding_dim", 384),
                persist_directory=self.persist_directory,
                distance_metric=self.distance_metric,
            )
        except Exception as e:
            self.logger.error(f"Failed to get stats: {e}")
            return VectorStoreStats(
                collection_name=self.collection_name,
                total_chunks=0,
                total_documents=0,
                embedding_dimension=0,
                persist_directory=self.persist_directory,
                distance_metric=self.distance_metric,
            )
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """List all unique documents in the store."""
        try:
            result = self.collection.get(include=["metadatas"])
            
            doc_map = {}
            if result["metadatas"]:
                for metadata in result["metadatas"]:
                    doc_id = metadata.get("document_id", "")
                    if doc_id and doc_id not in doc_map:
                        doc_map[doc_id] = {
                            "document_id": doc_id,
                            "filename": metadata.get("filename", ""),
                            "chunk_count": 0,
                        }
                    if doc_id in doc_map:
                        doc_map[doc_id]["chunk_count"] += 1
            
            return list(doc_map.values())
        except Exception as e:
            self.logger.error(f"Failed to list documents: {e}")
            return []
    
    def reset(self) -> None:
        """Reset the collection (delete all data)."""
        try:
            self.client.delete_collection(name=self.collection_name)
            self._collection = None
            self._init_collection()
            self.logger.warning(f"Collection {self.collection_name} reset")
        except Exception as e:
            self.logger.error(f"Failed to reset collection: {e}")
    
    def health_check(self) -> bool:
        """Check if vector store is healthy."""
        try:
            count = self.collection.count()
            self.logger.debug(f"Health check passed: {count} chunks in collection")
            return True
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return False


def create_vector_store(
    persist_directory: Optional[str] = None,
    collection_name: Optional[str] = None,
    distance_metric: Optional[str] = None,
) -> ChromaVectorStore:
    """Create a ChromaVectorStore instance."""
    return ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
        distance_metric=distance_metric,
    )