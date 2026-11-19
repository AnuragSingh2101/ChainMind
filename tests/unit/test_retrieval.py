"""
Unit tests for retrieval module.
"""
import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.retrieval import (
    SemanticSearch,
    BM25Search,
    HybridSearch,
    SemanticSearchConfig,
    BM25Config,
    HybridSearchConfig,
    create_semantic_search,
    create_bm25_search,
    create_hybrid_search,
)
from src.vectorstore import ChromaVectorStore, TextChunk, SearchResult
from src.embeddings import Embedder


class TestSemanticSearch:
    """Tests for SemanticSearch."""
    
    def setup_method(self):
        """Setup test components."""
        import tempfile
        self.temp_dir = tempfile.mkdtemp()
        self.vector_store = ChromaVectorStore(
            persist_directory=self.temp_dir,
            collection_name="test_semantic",
        )
        self.embedder = Embedder(device="cpu", batch_size=2)
    
    def teardown_method(self):
        """Cleanup."""
        import shutil
        try:
            self.vector_store.reset()
            shutil.rmtree(self.temp_dir)
        except:
            pass
    
    def test_initialization(self):
        """Test semantic search initialization."""
        config = SemanticSearchConfig(top_k=5, score_threshold=0.5)
        search = SemanticSearch(
            vector_store=self.vector_store,
            embedder=self.embedder,
            config=config,
        )
        
        assert search.config.top_k == 5
        assert search.config.score_threshold == 0.5
    
    def test_search_empty(self):
        """Test search with empty index."""
        search = SemanticSearch(vector_store=self.vector_store, embedder=self.embedder)
        results = search.search("test query")
        assert results == []


class TestBM25Search:
    """Tests for BM25Search."""
    
    def setup_method(self):
        """Setup test components."""
        import tempfile
        self.temp_dir = tempfile.mkdtemp()
        self.vector_store = ChromaVectorStore(
            persist_directory=self.temp_dir,
            collection_name="test_bm25",
        )
        
        # Add test documents
        chunks = [
            TextChunk(
                chunk_id=f"chunk_{i}",
                document_id=f"doc{i}",
                filename=f"doc{i}.pdf",
                text=f"This is document {i} about supply chain management and logistics",
                char_count=60,
                word_count=10,
                token_count=15,
                page_number=1,
                chunk_index=0,
                content_hash=f"hash{i}",
            )
            for i in range(5)
        ]
        
        self.vector_store.add_chunks(chunks, np.random.rand(5, 384).astype(np.float32))
        self.bm25 = BM25Search(vector_store=self.vector_store)
        self.bm25.build_index()
    
    def teardown_method(self):
        """Cleanup."""
        import shutil
        try:
            self.vector_store.reset()
            shutil.rmtree(self.temp_dir)
        except:
            pass
    
    def test_initialization(self):
        """Test BM25 initialization."""
        config = BM25Config(top_k=5, k1=1.5, b=0.8)
        search = BM25Search(vector_store=self.vector_store, config=config)
        
        assert search.config.top_k == 5
        assert search.config.k1 == 1.5
        assert search.config.b == 0.8
    
    def test_build_index(self):
        """Test index building."""
        stats = self.bm25.index.get_stats()
        assert stats["total_documents"] == 5
        assert stats["unique_terms"] > 0
        assert stats["built"] is True
    
    def test_search(self):
        """Test BM25 search."""
        results = self.bm25.search("supply chain", top_k=3)
        
        assert len(results) <= 3
        for r in results:
            assert isinstance(r, SearchResult)
            assert "supply" in r.chunk.text.lower() or "chain" in r.chunk.text.lower()
    
    def test_search_with_filter(self):
        """Test BM25 search with filter."""
        results = self.bm25.search(
            "supply chain", top_k=3, filter_metadata={"document_id": "doc0"}
        )
        
        for r in results:
            assert r.chunk.document_id == "doc0"
    
    def test_tokenize(self):
        """Test tokenization."""
        tokens = self.bm25.index._tokenize("Supply Chain Management!")
        assert "supply" in tokens
        assert "chain" in tokens
        assert "management" in tokens
        assert "!" not in tokens
    
    def test_add_remove_documents(self):
        """Test incremental add/remove."""
        initial_count = self.bm25.index._total_docs
        
        # Add new document
        new_chunk = TextChunk(
            chunk_id="new_chunk",
            document_id="new_doc",
            filename="new.pdf",
            text="New document about inventory control",
            char_count=35,
            word_count=6,
            token_count=8,
            chunk_index=0,
            content_hash="newhash",
        )
        
        self.bm25.add_chunks([new_chunk])
        assert self.bm25.index._total_docs == initial_count + 1
        
        # Remove document
        removed = self.bm25.remove_document("new_doc")
        assert removed == 1
        assert self.bm25.index._total_docs == initial_count


class TestHybridSearch:
    """Tests for HybridSearch."""
    
    def setup_method(self):
        """Setup test components."""
        import tempfile
        self.temp_dir = tempfile.mkdtemp()
        self.vector_store = ChromaVectorStore(
            persist_directory=self.temp_dir,
            collection_name="test_hybrid",
        )
        self.embedder = Embedder(device="cpu", batch_size=2)
        
        # Add test documents
        chunks = [
            TextChunk(
                chunk_id=f"chunk_{i}",
                document_id=f"doc{i}",
                filename=f"doc{i}.pdf",
                text=f"Document {i} about supply chain logistics and inventory management",
                char_count=65,
                word_count=11,
                token_count=16,
                page_number=1,
                chunk_index=0,
                content_hash=f"hash{i}",
            )
            for i in range(5)
        ]
        
        embeddings = np.random.rand(5, 384).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.vector_store.add_chunks(chunks, embeddings)
        
        self.semantic = SemanticSearch(vector_store=self.vector_store, embedder=self.embedder)
        self.bm25 = BM25Search(vector_store=self.vector_store)
        self.bm25.build_index()
    
    def teardown_method(self):
        """Cleanup."""
        import shutil
        try:
            self.vector_store.reset()
            shutil.rmtree(self.temp_dir)
        except:
            pass
    
    def test_rrf_fusion(self):
        """Test RRF fusion."""
        config = HybridSearchConfig(fusion_method="rrf", top_k=3)
        hybrid = HybridSearch(
            semantic_search=self.semantic,
            bm25_search=self.bm25,
            config=config,
        )
        
        results = hybrid.search("supply chain", top_k=3)
        
        assert len(results) <= 3
        for r in results:
            assert isinstance(r, SearchResult)
            assert r.rank > 0
    
    def test_weighted_fusion(self):
        """Test weighted fusion."""
        config = HybridSearchConfig(
            fusion_method="weighted",
            top_k=3,
            semantic_weight=0.7,
            bm25_weight=0.3,
        )
        hybrid = HybridSearch(
            semantic_search=self.semantic,
            bm25_search=self.bm25,
            config=config,
        )
        
        results = hybrid.search("supply chain", top_k=3)
        assert len(results) <= 3
    
    def test_search_with_details(self):
        """Test search with component details."""
        hybrid = HybridSearch(
            semantic_search=self.semantic,
            bm25_search=self.bm25,
        )
        
        details = hybrid.search_with_details("supply chain", top_k=3)
        
        assert "fused_results" in details
        assert "semantic_results" in details
        assert "bm25_results" in details
        assert "fusion_method" in details


class TestRetrievalFactories:
    """Tests for factory functions."""
    
    def test_create_semantic_search(self):
        """Test semantic search factory."""
        search = create_semantic_search(top_k=5, score_threshold=0.3)
        assert isinstance(search, SemanticSearch)
        assert search.config.top_k == 5
    
    def test_create_bm25_search(self):
        """Test BM25 search factory."""
        search = create_bm25_search(top_k=5, k1=1.5, b=0.8)
        assert isinstance(search, BM25Search)
        assert search.config.top_k == 5
    
    def test_create_hybrid_search(self):
        """Test hybrid search factory."""
        search = create_hybrid_search(
            top_k=5,
            fusion_method="rrf",
            rrf_k=60,
            semantic_weight=0.6,
            bm25_weight=0.4,
        )
        assert isinstance(search, HybridSearch)
        assert search.config.fusion_method == "rrf"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])