"""
Vector Store Module for SupplyChain Copilot.
Provides ChromaDB-based persistent vector storage.
"""
from .chroma_store import ChromaVectorStore, VectorStoreStats, SearchResult, create_vector_store

__all__ = [
    "ChromaVectorStore",
    "VectorStoreStats",
    "SearchResult",
    "create_vector_store",
]