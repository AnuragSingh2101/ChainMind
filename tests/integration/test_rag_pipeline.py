"""
Integration tests for the complete RAG pipeline.
"""
import pytest
import tempfile
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.ingestion import (
    DocumentManager,
    TextLoader,
    create_document_manager,
    load_txt,
)
from src.processing import create_chunker, Chunker
from src.embeddings import Embedder, get_embedder
from src.vectorstore import create_vector_store, ChromaVectorStore
from src.retrieval import create_hybrid_search, HybridSearch
from src.generation import (
    create_answer_generator,
    create_context_builder,
    ContextBuilder,
    AnswerGenerator,
)
from src.evaluation import create_evaluation_dataset, EvaluationDataset


class TestFullRAGPipeline:
    """Integration tests for the complete RAG pipeline."""
    
    def setup_method(self):
        """Setup test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = Path(self.temp_dir) / "data"
        self.data_dir.mkdir()
        
        # Create test documents
        self._create_test_documents()
    
    def teardown_method(self):
        """Cleanup."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def _create_test_documents(self):
        """Create sample test documents."""
        docs = {
            "inventory.txt": """Inventory Management Policy

Safety Stock Calculation
Safety stock is calculated as 1.5 * average daily usage * lead time in days.
This ensures we have enough buffer stock to handle demand variability.

Reorder Point Formula
Reorder point = (Average daily usage * Lead time in days) + Safety stock
When inventory reaches this level, a new order should be placed.

ABC Classification
Items are classified as A (high value), B (medium value), or C (low value)
based on annual consumption value. A items get more frequent cycle counts.""",
            
            "warehouse.txt": """Warehouse Standard Operating Procedures

Receiving Procedures
1. Verify shipment against purchase order
2. Inspect for visible damage
3. Count quantities and compare to PO
4. Record in WMS within 24 hours
5. Move to putaway staging area

Put-away Procedures
1. Retrieve putaway instructions from WMS
2. Transport to designated location
3. Scan location and item barcodes
4. Confirm putaway in WMS

Shipping Procedures
1. Pick items per pick list
2. Pack in appropriate containers
3. Label with shipping documents
4. Stage for carrier pickup""",
            
            "procurement.txt": """Procurement Guidelines

Approval Thresholds
- Orders under $1,000: Manager approval
- Orders $1,000-$10,000: Director approval
- Orders over $10,000: VP approval

Supplier Selection
Evaluate suppliers on: price, quality, delivery reliability, financial stability
Minimum 3 quotes required for orders over $5,000

Contract Management
All contracts must include: delivery terms, quality specs, penalty clauses
Review contracts annually for renewal or renegotiation""",
        }
        
        for filename, content in docs.items():
            (self.data_dir / filename).write_text(content, encoding="utf-8")
    
    def test_document_ingestion(self):
        """Test document ingestion pipeline."""
        doc_manager = create_document_manager(
            raw_data_dir=self.data_dir / "raw",
            registry_path=self.data_dir / "processed" / "registry.json",
        )
        
        # Ingest all documents
        records = doc_manager.ingest_directory(self.data_dir)
        
        assert len(records) == 3
        for record in records:
            assert record.error is None
            assert record.document_id != ""
            assert record.total_chars > 0
            assert record.total_words > 0
    
    def test_text_processing_and_chunking(self):
        """Test text cleaning and chunking."""
        doc_manager = create_document_manager()
        records = doc_manager.ingest_directory(self.data_dir)
        
        chunker = create_chunker()
        chunker.strategy = "recursive"
        chunker.chunk_size = 200
        chunker.chunk_overlap = 30
        
        all_chunks = []
        for record in records:
            loaded = doc_manager.load_document_content(record.document_id)
            chunks = chunker.chunk_loaded_document(loaded)
            all_chunks.extend(chunks)
        
        assert len(all_chunks) > 0
        for chunk in all_chunks:
            assert chunk.chunk_id != ""
            assert chunk.document_id != ""
            assert chunk.text != ""
            assert chunk.char_count > 0
            assert chunk.content_hash != ""
    
    def test_embedding_generation(self):
        """Test embedding generation."""
        # Use small batch for testing
        embedder = Embedder(device="cpu", batch_size=2, cache_dir="./test_emb_cache")
        
        texts = [
            "Safety stock calculation formula",
            "Warehouse receiving procedures",
            "Procurement approval thresholds",
        ]
        
        result = embedder.encode(texts)
        
        assert result.embeddings.shape == (3, 384)
        assert len(result.texts) == 3
        assert result.embedding_dim == 384
        assert result.normalized is True
        assert result.stats["computed"] == 3
        
        # Test caching - second call should use cache
        result2 = embedder.encode(texts)
        assert result2.stats["cached"] == 3
        assert np.allclose(result.embeddings, result2.embeddings)
    
    def test_vector_store_operations(self):
        """Test vector store add, search, delete."""
        vector_store = create_vector_store(
            persist_directory=self.data_dir / "vectorstore",
            collection_name="test_integration",
        )
        
        # Create test chunks and embeddings
        chunks = [
            TextChunk(
                chunk_id=f"chunk_{i}",
                document_id="doc1",
                filename="test.pdf",
                text=f"Test content {i} about supply chain",
                char_count=35,
                word_count=6,
                token_count=8,
                page_number=1,
                chunk_index=i,
                content_hash=f"hash{i}",
            )
            for i in range(5)
        ]
        
        embeddings = np.random.rand(5, 384).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        # Add chunks
        ids = vector_store.add_chunks(chunks, embeddings)
        assert len(ids) == 5
        
        # Search
        query_emb = np.random.rand(384).astype(np.float32)
        query_emb = query_emb / np.linalg.norm(query_emb)
        
        results = vector_store.search(query_emb, top_k=3)
        assert len(results) == 3
        for r in results:
            assert r.score >= 0
            assert r.rank > 0
        
        # Get document chunks
        doc_chunks = vector_store.get_document_chunks("doc1")
        assert len(doc_chunks) == 5
        
        # Delete document
        deleted = vector_store.delete_document("doc1")
        assert deleted == 5
        
        # Verify deleted
        doc_chunks = vector_store.get_document_chunks("doc1")
        assert len(doc_chunks) == 0
    
    def test_hybrid_retrieval(self):
        """Test hybrid search pipeline."""
        vector_store = create_vector_store(
            persist_directory=self.data_dir / "vectorstore",
            collection_name="test_retrieval",
        )
        
        # Add test data
        chunks = [
            TextChunk(
                chunk_id=f"chunk_{i}",
                document_id="doc1",
                filename="inventory.txt",
                text=f"Supply chain content {i}: safety stock reorder point inventory",
                char_count=55,
                word_count=9,
                token_count=12,
                page_number=1,
                chunk_index=i,
                content_hash=f"hash{i}",
            )
            for i in range(10)
        ]
        
        embeddings = np.random.rand(10, 384).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        vector_store.add_chunks(chunks, embeddings)
        
        # Create hybrid search
        hybrid = create_hybrid_search()
        hybrid.semantic_search.vector_store = vector_store
        hybrid.bm25_search.vector_store = vector_store
        hybrid.bm25_search.build_index()
        
        # Search
        results = hybrid.search("safety stock calculation", top_k=5)
        
        assert len(results) <= 5
        for r in results:
            assert isinstance(r.chunk, TextChunk)
            assert r.score >= 0
    
    def test_context_building(self):
        """Test context construction from retrieval results."""
        from src.vectorstore import SearchResult
        
        # Create mock retrieval results
        chunks = [
            TextChunk(
                chunk_id=f"chunk_{i}",
                document_id="doc1",
                filename="inventory.txt",
                text=f"Content {i} about safety stock calculation and reorder points",
                char_count=55,
                word_count=10,
                token_count=12,
                page_number=i + 1,
                section="Calculations" if i < 2 else "Examples",
                section_level=1,
                chunk_index=i,
                content_hash=f"hash{i}",
            )
            for i in range(5)
        ]
        
        results = [
            SearchResult(chunk=c, score=0.9 - i * 0.1, rank=i + 1)
            for i, c in enumerate(chunks)
        ]
        
        builder = create_context_builder(
            max_context_length=500,
            max_chunks=3,
        )
        
        context_result = builder.build_context(results)
        
        assert len(context_result.chunks_used) <= 3
        assert context_result.total_chars > 0
        assert len(context_result.citations) == len(context_result.chunks_used)
        assert "Document:" in context_result.citations[0]
        assert "Page:" in context_result.citations[0]
    
    def test_answer_generation_extractive(self):
        """Test extractive answer generation (no LLM required)."""
        vector_store = create_vector_store(
            persist_directory=self.data_dir / "vectorstore",
            collection_name="test_generation",
        )
        
        # Add test data
        chunks = [
            TextChunk(
                chunk_id="chunk_1",
                document_id="doc1",
                filename="inventory.txt",
                text="Safety stock is calculated as 1.5 * average daily usage * lead time in days.",
                char_count=70,
                word_count=13,
                token_count=16,
                page_number=1,
                chunk_index=0,
                content_hash="hash1",
            ),
        ]
        
        embeddings = np.random.rand(1, 384).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        vector_store.add_chunks(chunks, embeddings)
        
        # Create answer generator with extractive backend
        generator = create_answer_generator(backend="extractive")
        generator.hybrid_search.semantic_search.vector_store = vector_store
        generator.hybrid_search.bm25_search.vector_store = vector_store
        generator.hybrid_search.bm25_search.build_index()
        
        # Generate answer
        result = generator.generate_answer("How is safety stock calculated?")
        
        assert result.mode == "extractive"
        assert result.answer != ""
        assert len(result.source_chunks) > 0
        assert result.confidence >= 0
    
    def test_citation_validation(self):
        """Test citation validation pipeline."""
        from src.generation import CitationValidator, validate_citations
        from src.vectorstore import SearchResult
        
        # Create test data
        chunks = [
            TextChunk(
                chunk_id="chunk_1",
                document_id="doc1",
                filename="inventory.txt",
                text="Safety stock is calculated as 1.5 * average daily usage * lead time in days.",
                char_count=70,
                word_count=13,
                token_count=16,
                page_number=5,
                section="Calculations",
                section_level=1,
                chunk_index=0,
                content_hash="hash1",
            ),
        ]
        
        results = [
            SearchResult(chunk=c, score=0.9, rank=1)
            for c in chunks
        ]
        
        # Answer with valid citation
        answer = "Safety stock = 1.5 * daily usage * lead time [Document: inventory.txt, Page: 5]."
        
        validator = CitationValidator()
        result = validator.validate_answer(answer, results)
        
        assert result.is_valid is True
        assert len(result.validated_citations) == 1
        assert len(result.invalid_citations) == 0
        assert result.groundedness_score > 0
        
        # Test convenience function
        val_result = validate_citations(answer, results)
        assert val_result.is_valid is True
    
    def test_evaluation_pipeline(self):
        """Test evaluation dataset and metrics."""
        # Create test dataset
        dataset = create_evaluation_dataset()
        
        assert len(dataset.examples) > 0
        stats = dataset.get_stats()
        assert stats["total"] > 0
        
        # Test retrieval metrics
        from src.evaluation import RetrievalMetrics
        
        metrics_calc = RetrievalMetrics(k_values=[1, 3, 5])
        
        # Create mock results
        test_chunks = [
            TextChunk(
                chunk_id=f"chunk_{i}",
                document_id=f"doc{i}",
                filename=f"doc{i}.pdf",
                text=f"Content {i}",
                char_count=10,
                word_count=2,
                token_count=3,
                chunk_index=i,
                content_hash=f"hash{i}",
            )
            for i in range(5)
        ]
        
        retrieved = [
            [SearchResult(chunk=test_chunks[i], score=0.9, rank=i+1) for i in range(2)],
            [SearchResult(chunk=test_chunks[i], score=0.8, rank=i+1) for i in range(2, 4)],
        ]
        
        relevant = [{"doc0", "doc1"}, {"doc2", "doc3"}]
        
        result = metrics_calc.compute(retrieved, relevant)
        
        assert result.mrr >= 0
        assert result.map >= 0
        assert len(result.precision_at_k) == 3


class TestErrorHandling:
    """Tests for error handling in pipeline."""
    
    def test_invalid_file_handling(self):
        """Test handling of invalid files."""
        doc_manager = create_document_manager()
        
        # Try to ingest non-existent file
        record = doc_manager.ingest_file("nonexistent.pdf")
        assert record.error is not None
        assert "does not exist" in record.error
    
    def test_empty_document(self):
        """Test handling of empty document."""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"")
            empty_path = f.name
        
        try:
            loader = TextLoader()
            doc = loader.load(empty_path)
            # Should handle empty file gracefully
            assert doc.total_chars == 0
        finally:
            import os
            os.unlink(empty_path)
    
    def test_chunking_empty_text(self):
        """Test chunking empty text."""
        chunker = create_chunker()
        result = chunker.chunk_document("", "doc1", "test.txt")
        
        assert result.total_chunks == 0
        assert result.chunks == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])