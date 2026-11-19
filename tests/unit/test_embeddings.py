"""
Unit tests for embeddings module.
"""
import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.embeddings import Embedder, EmbeddingResult, get_embedder, set_embedder


class TestEmbedder:
    """Tests for Embedder."""
    
    def test_embedder_initialization(self):
        """Test embedder initializes with correct config."""
        embedder = Embedder(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
            batch_size=2,
            cache_dir="./test_models",
        )
        assert embedder.model_name == "sentence-transformers/all-MiniLM-L6-v2"
        assert embedder.device == "cpu"
        assert embedder.batch_size == 2
        assert embedder.normalize is True
    
    def test_encode_single_string(self):
        """Test encoding a single string."""
        embedder = Embedder(device="cpu", batch_size=2)
        # Mock the model loading to avoid downloading
        # In real tests, this would use a small test model
        pass  # Skipped - requires model download
    
    def test_encode_list(self):
        """Test encoding a list of strings."""
        embedder = Embedder(device="cpu", batch_size=2)
        pass  # Skipped - requires model download
    
    def test_similarity(self):
        """Test similarity computation."""
        embedder = Embedder(device="cpu")
        emb1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        emb2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        emb3 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        
        # Orthogonal vectors
        sim = embedder.similarity(emb1, emb2)
        assert abs(sim) < 0.01
        
        # Identical vectors
        sim = embedder.similarity(emb1, emb3)
        assert abs(sim - 1.0) < 0.01
    
    def test_similarities_batch(self):
        """Test batch similarity computation."""
        embedder = Embedder(device="cpu")
        query_emb = np.array([1.0, 0.0], dtype=np.float32)
        doc_embs = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.707, 0.707],
        ], dtype=np.float32)
        
        sims = embedder.similarities(query_emb, doc_embs)
        assert len(sims) == 3
        assert abs(sims[0] - 1.0) < 0.01
        assert abs(sims[1]) < 0.01
    
    def test_validate_embeddings(self):
        """Test embedding validation."""
        embedder = Embedder(device="cpu")
        
        # Valid embeddings
        valid = np.random.rand(10, 384).astype(np.float32)
        assert embedder.validate_embeddings(valid) is True
        
        # Wrong dimension
        wrong_dim = np.random.rand(10, 100).astype(np.float32)
        assert embedder.validate_embeddings(wrong_dim) is False
        
        # NaN values
        nan_emb = valid.copy()
        nan_emb[0, 0] = np.nan
        assert embedder.validate_embeddings(nan_emb) is False
        
        # Inf values
        inf_emb = valid.copy()
        inf_emb[0, 0] = np.inf
        assert embedder.validate_embeddings(inf_emb) is False
    
    def test_get_dimension(self):
        """Test getting embedding dimension."""
        embedder = Embedder(device="cpu")
        assert embedder.get_embedding_dimension() == 384


class TestEmbeddingResult:
    """Tests for EmbeddingResult dataclass."""
    
    def test_result_structure(self):
        """Test EmbeddingResult structure."""
        embeddings = np.random.rand(3, 384).astype(np.float32)
        result = EmbeddingResult(
            embeddings=embeddings,
            texts=["text1", "text2", "text3"],
            model_name="test-model",
            embedding_dim=384,
            normalized=True,
            stats={"input_count": 3, "cached": 0, "computed": 3},
        )
        
        assert result.embeddings.shape == (3, 384)
        assert len(result.texts) == 3
        assert result.embedding_dim == 384
        assert result.normalized is True


class TestGlobalEmbedder:
    """Tests for global embedder functions."""
    
    def test_get_embedder_singleton(self):
        """Test get_embedder returns singleton."""
        set_embedder(None)  # Reset
        e1 = get_embedder()
        e2 = get_embedder()
        assert e1 is e2
    
    def test_set_embedder(self):
        """Test setting custom embedder."""
        custom = Embedder(device="cpu")
        set_embedder(custom)
        assert get_embedder() is custom


if __name__ == "__main__":
    pytest.main([__file__, "-v"])