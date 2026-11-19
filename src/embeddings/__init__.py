"""
Embeddings Module for SupplyChain Copilot.
Provides embedding generation using Sentence Transformers.
"""
from .embedder import Embedder, EmbeddingResult, get_embedder, set_embedder, embed_texts, embed_single

__all__ = [
    "Embedder",
    "EmbeddingResult",
    "get_embedder",
    "set_embedder",
    "embed_texts",
    "embed_single",
]