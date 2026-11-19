"""
Embedding Generation Module for SupplyChain Copilot.
Uses Sentence Transformers for generating text embeddings.
"""
import hashlib
import logging
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any, Union

import numpy as np

from ..config import get_settings
from ..utils.logging_config import LoggerMixin


@dataclass
class EmbeddingResult:
    """Result of embedding generation."""
    embeddings: np.ndarray  # Shape: (n_texts, embedding_dim)
    texts: List[str]
    model_name: str
    embedding_dim: int
    normalized: bool
    stats: Dict[str, Any]


class Embedder(LoggerMixin):
    """
    Generates embeddings using Sentence Transformers.
    
    Features:
    - Batch processing for efficiency
    - Embedding normalization (L2)
    - Embedding caching
    - Dimension validation
    - CPU/GPU device selection
    - Reproducible configuration
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
        normalize: bool = True,
        cache_dir: Optional[str] = None,
        max_seq_length: Optional[int] = None,
    ):
        """
        Initialize embedder.
        
        Args:
            model_name: Sentence Transformer model name
            device: Device to use (cpu, cuda, mps)
            batch_size: Batch size for encoding
            normalize: Whether to L2-normalize embeddings
            cache_dir: Directory for model cache
            max_seq_length: Maximum sequence length
        """
        settings = get_settings()
        emb_cfg = settings.embeddings
        
        self.model_name = model_name or emb_cfg.model_name
        self.device = device or emb_cfg.device
        self.batch_size = batch_size or emb_cfg.batch_size
        self.normalize = normalize if normalize is not None else emb_cfg.normalize_embeddings
        self.cache_dir = cache_dir or emb_cfg.model_cache_dir
        self.max_seq_length = max_seq_length or emb_cfg.max_seq_length
        self.expected_dim = emb_cfg.embedding_dimension
        
        # Embedding cache (in-memory + disk)
        self._cache: Dict[str, np.ndarray] = {}
        self._cache_path = Path(self.cache_dir) / "embedding_cache.pkl"
        self._load_cache()
        
        # Lazy model loading
        self._model = None
        
        self.logger.info(
            f"Embedder initialized: model={self.model_name}, "
            f"device={self.device}, batch_size={self.batch_size}, "
            f"normalize={self.normalize}, expected_dim={self.expected_dim}"
        )
    
    @property
    def model(self):
        """Lazy load the Sentence Transformer model."""
        if self._model is None:
            self._load_model()
        return self._model
    
    def _load_model(self) -> None:
        """Load the Sentence Transformer model."""
        try:
            from sentence_transformers import SentenceTransformer
            
            self.logger.info(f"Loading model: {self.model_name}")
            
            # Create cache directory
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            
            # Load model
            self._model = SentenceTransformer(
                self.model_name,
                cache_folder=self.cache_dir,
                device=self.device,
            )
            
            # Set max sequence length
            if self.max_seq_length:
                self._model.max_seq_length = self.max_seq_length
            
            # Validate embedding dimension
            actual_dim = self._model.get_sentence_embedding_dimension()
            if actual_dim != self.expected_dim:
                self.logger.warning(
                    f"Embedding dimension mismatch: expected {self.expected_dim}, "
                    f"got {actual_dim}. Updating expected_dim."
                )
                self.expected_dim = actual_dim
            
            self.logger.info(f"Model loaded successfully: {actual_dim} dimensions")
            
        except ImportError:
            self.logger.error("sentence-transformers not installed. Run: pip install sentence-transformers")
            raise
        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_name}: {e}")
            raise
    
    def _load_cache(self) -> None:
        """Load embedding cache from disk."""
        if self._cache_path.exists():
            try:
                with open(self._cache_path, "rb") as f:
                    self._cache = pickle.load(f)
                self.logger.debug(f"Loaded embedding cache: {len(self._cache)} entries")
            except Exception as e:
                self.logger.warning(f"Failed to load embedding cache: {e}")
                self._cache = {}
    
    def _save_cache(self) -> None:
        """Save embedding cache to disk."""
        try:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            with open(self._cache_path, "wb") as f:
                pickle.dump(self._cache, f)
            self.logger.debug(f"Saved embedding cache: {len(self._cache)} entries")
        except Exception as e:
            self.logger.warning(f"Failed to save embedding cache: {e}")
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        return hashlib.sha256(f"{self.model_name}:{text}".encode()).hexdigest()
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: Optional[int] = None,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize: Optional[bool] = None,
    ) -> EmbeddingResult:
        """
        Encode texts into embeddings.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size (overrides default)
            show_progress_bar: Show progress bar
            convert_to_numpy: Return numpy array
            normalize: Override normalization setting
            
        Returns:
            EmbeddingResult with embeddings and metadata
        """
        # Normalize input
        if isinstance(texts, str):
            texts = [texts]
        
        texts = [t for t in texts if t and t.strip()]
        
        if not texts:
            return EmbeddingResult(
                embeddings=np.array([]).reshape(0, self.expected_dim),
                texts=[],
                model_name=self.model_name,
                embedding_dim=self.expected_dim,
                normalized=self.normalize,
                stats={"input_count": 0, "cached": 0, "computed": 0},
            )
        
        # Check cache
        cached_embeddings = {}
        texts_to_compute = []
        compute_indices = []
        
        for i, text in enumerate(texts):
            cache_key = self._get_cache_key(text)
            if cache_key in self._cache:
                cached_embeddings[i] = self._cache[cache_key]
            else:
                texts_to_compute.append(text)
                compute_indices.append(i)
        
        # Compute embeddings for non-cached texts
        computed_embeddings = []
        if texts_to_compute:
            batch_size = batch_size or self.batch_size
            normalize = normalize if normalize is not None else self.normalize
            
            self.logger.debug(f"Computing embeddings for {len(texts_to_compute)} texts")
            
            embeddings = self.model.encode(
                texts_to_compute,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=convert_to_numpy,
                normalize_embeddings=normalize,
            )
            
            # Cache new embeddings
            for text, emb in zip(texts_to_compute, embeddings):
                cache_key = self._get_cache_key(text)
                self._cache[cache_key] = emb
            
            computed_embeddings = embeddings
            self._save_cache()
        
        # Combine cached and computed
        all_embeddings = np.zeros((len(texts), self.expected_dim), dtype=np.float32)
        
        # Fill cached
        for idx, emb in cached_embeddings.items():
            all_embeddings[idx] = emb
        
        # Fill computed
        for idx, emb in zip(compute_indices, computed_embeddings):
            all_embeddings[idx] = emb
        
        # Validate dimensions
        if all_embeddings.shape[1] != self.expected_dim:
            self.logger.warning(
                f"Output dimension {all_embeddings.shape[1]} != expected {self.expected_dim}"
            )
        
        stats = {
            "input_count": len(texts),
            "cached": len(cached_embeddings),
            "computed": len(computed_embeddings),
            "cache_hit_rate": len(cached_embeddings) / len(texts) if texts else 0,
        }
        
        return EmbeddingResult(
            embeddings=all_embeddings,
            texts=texts,
            model_name=self.model_name,
            embedding_dim=self.expected_dim,
            normalized=self.normalize,
            stats=stats,
        )
    
    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text and return 1D embedding."""
        result = self.encode([text])
        return result.embeddings[0]
    
    def similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings."""
        # Assume embeddings are normalized
        return float(np.dot(emb1, emb2))
    
    def similarities(self, query_emb: np.ndarray, doc_embs: np.ndarray) -> np.ndarray:
        """Compute cosine similarities between query and documents."""
        # query_emb: (dim,), doc_embs: (n_docs, dim)
        return doc_embs @ query_emb
    
    def get_embedding_dimension(self) -> int:
        """Get embedding dimension."""
        return self.expected_dim
    
    def validate_embeddings(self, embeddings: np.ndarray) -> bool:
        """Validate embedding array shape and values."""
        if embeddings.ndim != 2:
            self.logger.error(f"Embeddings must be 2D, got {embeddings.ndim}D")
            return False
        
        if embeddings.shape[1] != self.expected_dim:
            self.logger.error(f"Wrong dimension: {embeddings.shape[1]} != {self.expected_dim}")
            return False
        
        if np.any(np.isnan(embeddings)) or np.any(np.isinf(embeddings)):
            self.logger.error("Embeddings contain NaN or Inf")
            return False
        
        return True
    
    def clear_cache(self) -> None:
        """Clear embedding cache."""
        self._cache.clear()
        if self._cache_path.exists():
            self._cache_path.unlink()
        self.logger.info("Embedding cache cleared")


# Global embedder instance
_embedder: Optional[Embedder] = None


def get_embedder() -> Embedder:
    """Get global embedder instance (singleton)."""
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def set_embedder(embedder: Embedder) -> None:
    """Set global embedder instance (for testing)."""
    global _embedder
    _embedder = embedder


def embed_texts(texts: Union[str, List[str]], **kwargs) -> EmbeddingResult:
    """Convenience function to embed texts."""
    return get_embedder().encode(texts, **kwargs)


def embed_single(text: str, **kwargs) -> np.ndarray:
    """Convenience function to embed single text."""
    return get_embedder().encode_single(text)