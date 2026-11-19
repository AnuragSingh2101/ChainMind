"""
Unit tests for vector store module.
"""
import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.vectorstore import ChromaVectorStore, SearchResult, TextChunk, create_vector_store


class TestChromaVectorStore:
    """Tests for ChromaVectorStore."""
    
    def setup_method(self):
        """Setup test vector store."""
        import tempfile
        self.temp_dir = tempfile.mkdtemp()
        self.store = ChromaVectorStore(
            persist_directory=self.temp_dir,
            collection_name="test_collection",
        )
    
    def teardown_method(self):
        """Cleanup."""
        import shutil
        try:
            self.store.reset()
            shutil.rmtree(self.temp_dir)
        except:
            pass
    
    def test_initialization(self):
        """Test vector store initialization."""
        assert self.store.collection is not None
        assert self.store.collection_name == "test_collection"
    
    def test_add_chunks(self):
        """Test adding chunks to vector store."""
        chunks = [
            TextChunk(
                chunk_id="chunk_1",
                document_id="doc1",
                filename="test.pdf",
                text="This is test content for chunk 1",
                char_count=32,
                word_count=6,
                token_count=8,
                page_number=1,
                section="Introduction",
                section_level=1,
                char_start=0,
                char_end=32,
                chunk_index=0,
                content_hash="abc123",
            ),
            TextChunk(
                chunk_id="chunk_2",
                document_id="doc1",
                filename="test.pdf",
                text="This is test content for chunk 2",
                char_count=32,
                word_count=6,
                token_count=8,
                page_number=1,
                section="Introduction",
                section_level=1,
                char_start=32,
                char_end=64,
                chunk_index=1,
                content_hash="def456",
            ),
        ]
        
        embeddings = np.random.rand(2, 384).astype(np.float32)
        # Normalize
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        ids = self.store.add_chunks(chunks, embeddings)
        assert len(ids) == 2
        assert "chunk_1" in ids
        assert "chunk_2" in ids
    
    def test_search(self):
        """Test vector search."""
        # Add some chunks
        chunks = [
            TextChunk(
                chunk_id=f"chunk_{i}",
                document_id="doc1",
                filename="test.pdf",
                text=f"Test content number {i} about supply chain",
                char_count=40,
                word_count=7,
                token_count=10,
                page_number=1,
                section="Section 1",
                section_level=1,
                char_start=i*40,
                char_end=(i+1)*40,
                chunk_index=i,
                content_hash=f"hash{i}",
            )
            for i in range(5)
        ]
        
        embeddings = np.random.rand(5, 384).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.store.add_chunks(chunks, embeddings)
        
        # Search
        query_emb = np.random.rand(384).astype(np.float32)
        query_emb = query_emb / np.linalg.norm(query_emb)
        
        results = self.store.search(query_emb, top_k=3)
        
        assert len(results) <= 3
        for r in results:
            assert isinstance(r, SearchResult)
            assert isinstance(r.chunk, TextChunk)
            assert isinstance(r.score, float)
            assert r.rank > 0
    
    def test_search_with_filter(self):
        """Test search with metadata filter."""
        chunks = [
            TextChunk(
                chunk_id="chunk_a",
                document_id="doc1",
                filename="doc1.pdf",
                text="Content from doc1",
                char_count=17,
                word_count=3,
                token_count=4,
                page_number=1,
                chunk_index=0,
                content_hash="hash_a",
            ),
            TextChunk(
                chunk_id="chunk_b",
                document_id="doc2",
                filename="doc2.pdf",
                text="Content from doc2",
                char_count=17,
                word_count=3,
                token_count=4,
                page_number=1,
                chunk_index=0,
                content_hash="hash_b",
            ),
        ]
        
        embeddings = np.random.rand(2, 384).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.store.add_chunks(chunks, embeddings)
        
        query_emb = np.random.rand(384).astype(np.float32)
        query_emb = query_emb / np.linalg.norm(query_emb)
        
        # Filter by document
        results = self.store.search(
            query_emb, top_k=5, filter_metadata={"document_id": "doc1"}
        )
        
        assert len(results) == 1
        assert results[0].chunk.document_id == "doc1"
    
    def test_get_chunk(self):
        """Test getting a specific chunk."""
        chunk = TextChunk(
            chunk_id="test_chunk",
            document_id="doc1",
            filename="test.pdf",
            text="Test content",
            char_count=12,
            word_count=2,
            token_count=3,
            page_number=1,
            chunk_index=0,
            content_hash="abc123",
        )
        
        embeddings = np.random.rand(1, 384).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.store.add_chunks([chunk], embeddings)
        
        retrieved = self.store.get_chunk("test_chunk")
        assert retrieved is not None
        assert retrieved.chunk_id == "test_chunk"
        assert retrieved.text == "Test content"
    
    def test_delete_document(self):
        """Test deleting a document."""
        chunks = [
            TextChunk(
                chunk_id=f"chunk_{i}",
                document_id="doc1",
                filename="test.pdf",
                text=f"Content {i}",
                char_count=10,
                word_count=2,
                token_count=3,
                chunk_index=i,
                content_hash=f"hash{i}",
            )
            for i in range(3)
        ]
        
        embeddings = np.random.rand(3, 384).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.store.add_chunks(chunks, embeddings)
        
        # Delete
        deleted = self.store.delete_document("doc1")
        assert deleted == 3
        
        # Verify deleted
        results = self.store.get_document_chunks("doc1")
        assert len(results) == 0
    
    def test_get_stats(self):
        """Test getting collection statistics."""
        stats = self.store.get_stats()
        assert stats.collection_name == "test_collection"
        assert stats.total_chunks == 0
        assert stats.total_documents == 0
    
    def test_list_documents(self):
        """Test listing documents."""
        chunks = [
            TextChunk(
                chunk_id="chunk_1",
                document_id="doc1",
                filename="doc1.pdf",
                text="Content",
                char_count=7,
                word_count=1,
                token_count=2,
                chunk_index=0,
                content_hash="hash1",
            ),
            TextChunk(
                chunk_id="chunk_2",
                document_id="doc2",
                filename="doc2.pdf",
                text="Content",
                char_count=7,
                word_count=1,
                token_count=2,
                chunk_index=0,
                content_hash="hash2",
            ),
        ]
        
        embeddings = np.random.rand(2, 384).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.store.add_chunks(chunks, embeddings)
        
        docs = self.store.list_documents()
        assert len(docs) == 2
        filenames = {d["filename"] for d in docs}
        assert "doc1.pdf" in filenames
        assert "doc2.pdf" in filenames
    
    def test_health_check(self):
        """Test health check."""
        healthy = self.store.health_check()
        assert healthy is True
    
    def test_reset(self):
        """Test resetting collection."""
        chunk = TextChunk(
            chunk_id="chunk_1",
            document_id="doc1",
            filename="test.pdf",
            text="Content",
            char_count=7,
            word_count=1,
            token_count=2,
            chunk_index=0,
            content_hash="hash1",
        )
        
        embeddings = np.random.rand(1, 384).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.store.add_chunks([chunk], embeddings)
        
        self.store.reset()
        
        stats = self.store.get_stats()
        assert stats.total_chunks == 0


class TestCreateVectorStore:
    """Test factory function."""
    
    def test_create_vector_store(self):
        """Test create_vector_store factory."""
        import tempfile
        temp_dir = tempfile.mkdtemp()
        
        store = create_vector_store(
            persist_directory=temp_dir,
            collection_name="factory_test",
            distance_metric="cosine",
        )
        
        assert store.collection_name == "factory_test"
        assert store.persist_directory == temp_dir
        
        # Cleanup
        import shutil
        store.reset()
        shutil.rmtree(temp_dir)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])