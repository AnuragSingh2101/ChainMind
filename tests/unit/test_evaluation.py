"""
Unit tests for evaluation module.
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.evaluation import (
    EvaluationDataset,
    EvaluationExample,
    RetrievalMetrics,
    RetrievalMetricsResult,
    GenerationMetrics,
    GenerationMetricsResult,
    create_evaluation_dataset,
    compute_retrieval_metrics,
    compute_generation_metrics,
)
from src.vectorstore import SearchResult, TextChunk


class TestEvaluationDataset:
    """Tests for EvaluationDataset."""
    
    def setup_method(self):
        """Setup test dataset."""
        import tempfile
        self.temp_dir = tempfile.mkdtemp()
        self.dataset_path = Path(self.temp_dir) / "test_dataset.jsonl"
        self.dataset = EvaluationDataset(dataset_path=self.dataset_path)
    
    def teardown_method(self):
        """Cleanup."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_sample_dataset_created(self):
        """Test sample dataset is created."""
        assert len(self.dataset.examples) > 0
        assert self.dataset_path.exists()
    
    def test_example_structure(self):
        """Test example structure."""
        ex = self.dataset.examples[0]
        assert isinstance(ex, EvaluationExample)
        assert ex.id != ""
        assert ex.question != ""
        assert ex.expected_answer != ""
        assert isinstance(ex.relevant_doc_ids, list)
        assert ex.category != ""
        assert ex.difficulty in ["easy", "medium", "hard"]
    
    def test_add_example(self):
        """Test adding example."""
        initial_count = len(self.dataset.examples)
        
        new_ex = EvaluationExample(
            id="test_new",
            question="Test question?",
            expected_answer="Test answer.",
            relevant_doc_ids=["doc1"],
            category="test",
            difficulty="easy",
        )
        
        self.dataset.add_example(new_ex)
        assert len(self.dataset.examples) == initial_count + 1
        
        # Verify saved
        loaded = EvaluationDataset(dataset_path=self.dataset_path)
        assert len(loaded.examples) == initial_count + 1
    
    def test_get_example(self):
        """Test getting example by ID."""
        ex = self.dataset.get_example(self.dataset.examples[0].id)
        assert ex is not None
        assert ex.id == self.dataset.examples[0].id
        
        # Non-existent
        assert self.dataset.get_example("nonexistent") is None
    
    def test_filter(self):
        """Test filtering examples."""
        # Filter by category
        cat_examples = self.dataset.filter(category="inventory")
        for ex in cat_examples:
            assert ex.category == "inventory"
        
        # Filter by difficulty
        diff_examples = self.dataset.filter(difficulty="easy")
        for ex in diff_examples:
            assert ex.difficulty == "easy"
        
        # Filter by both
        both = self.dataset.filter(category="inventory", difficulty="easy")
        for ex in both:
            assert ex.category == "inventory"
            assert ex.difficulty == "easy"
    
    def test_get_categories(self):
        """Test getting categories."""
        cats = self.dataset.get_categories()
        assert isinstance(cats, list)
        assert len(cats) > 0
        assert "inventory" in cats
    
    def test_get_difficulties(self):
        """Test getting difficulties."""
        diffs = self.dataset.get_difficulties()
        assert isinstance(diffs, list)
        assert "easy" in diffs
        assert "medium" in diffs
        assert "hard" in diffs
    
    def test_get_stats(self):
        """Test dataset statistics."""
        stats = self.dataset.get_stats()
        
        assert stats["total"] == len(self.dataset.examples)
        assert "categories" in stats
        assert "difficulties" in stats
        assert stats["avg_question_length"] > 0
        assert stats["avg_answer_length"] > 0
    
    def test_split(self):
        """Test train/test split."""
        train, test = self.dataset.split(train_ratio=0.8)
        
        assert len(train.examples) + len(test.examples) == len(self.dataset.examples)
        assert len(train.examples) > 0
        assert len(test.examples) > 0
    
    def test_to_dict(self):
        """Test example serialization."""
        ex = self.dataset.examples[0]
        data = ex.to_dict()
        
        assert isinstance(data, dict)
        assert data["id"] == ex.id
        assert data["question"] == ex.question
    
    def test_from_dict(self):
        """Test example deserialization."""
        data = {
            "id": "test_123",
            "question": "Test?",
            "expected_answer": "Answer.",
            "relevant_doc_ids": ["doc1"],
            "relevant_chunk_ids": [],
            "relevant_pages": {},
            "category": "test",
            "difficulty": "easy",
            "metadata": {},
        }
        
        ex = EvaluationExample.from_dict(data)
        assert ex.id == "test_123"
        assert ex.category == "test"


class TestRetrievalMetrics:
    """Tests for RetrievalMetrics."""
    
    def setup_method(self):
        """Setup test data."""
        self.metrics = RetrievalMetrics(k_values=[1, 3, 5, 10])
        
        # Create test chunks
        self.chunks = [
            TextChunk(
                chunk_id=f"chunk_{i}",
                document_id=f"doc{i % 3}",
                filename=f"doc{i % 3}.pdf",
                text=f"Content {i}",
                char_count=10,
                word_count=2,
                token_count=3,
                chunk_index=i,
                content_hash=f"hash{i}",
            )
            for i in range(10)
        ]
        
        # Retrieved results for 3 queries
        self.retrieved_results = [
            [SearchResult(chunk=self.chunks[i], score=0.9-i*0.1, rank=i+1) for i in range(3)],
            [SearchResult(chunk=self.chunks[i], score=0.8-i*0.1, rank=i+1) for i in range(3, 6)],
            [SearchResult(chunk=self.chunks[i], score=0.7-i*0.1, rank=i+1) for i in range(6, 9)],
        ]
        
        # Relevant documents per query
        self.relevant_docs = [
            {"doc0", "doc1"},
            {"doc3", "doc4"},
            {"doc6"},
        ]
    
    def test_compute_metrics(self):
        """Test computing retrieval metrics."""
        result = self.metrics.compute(
            self.retrieved_results,
            self.relevant_docs,
        )
        
        assert isinstance(result, RetrievalMetricsResult)
        assert len(result.precision_at_k) == 4
        assert len(result.recall_at_k) == 4
        assert len(result.hit_rate_at_k) == 4
        assert len(result.ndcg_at_k) == 4
        assert result.mrr >= 0
        assert result.map >= 0
        assert len(result.per_query) == 3
    
    def test_precision_recall(self):
        """Test precision and recall values are valid."""
        result = self.metrics.compute(self.retrieved_results, self.relevant_docs)
        
        for k in [1, 3, 5, 10]:
            assert 0 <= result.precision_at_k[k] <= 1
            assert 0 <= result.recall_at_k[k] <= 1
            assert 0 <= result.hit_rate_at_k[k] <= 1
            assert 0 <= result.ndcg_at_k[k] <= 1
    
    def test_mrr_range(self):
        """Test MRR is in valid range."""
        result = self.metrics.compute(self.retrieved_results, self.relevant_docs)
        assert 0 <= result.mrr <= 1
    
    def test_map_range(self):
        """Test MAP is in valid range."""
        result = self.metrics.compute(self.retrieved_results, self.relevant_docs)
        assert 0 <= result.map <= 1
    
    def test_empty_relevant(self):
        """Test with empty relevant set."""
        empty_relevant = [set(), set(), set()]
        result = self.metrics.compute(self.retrieved_results, empty_relevant)
        
        assert result.mrr == 0
        assert result.map == 0
        for k in [1, 3, 5, 10]:
            assert result.precision_at_k[k] == 0
            assert result.recall_at_k[k] == 0
    
    def test_perfect_retrieval(self):
        """Test perfect retrieval."""
        perfect_results = []
        for rel_docs in self.relevant_docs:
            chunks = [self.chunks[i] for i, d in enumerate(self.relevant_docs) if list(d)[0] == self.chunks[i].document_id]
            perfect_results.append([
                SearchResult(chunk=c, score=1.0, rank=i+1) 
                for i, c in enumerate(chunks[:2])
            ])
        
        result = self.metrics.compute(perfect_results, self.relevant_docs)
        assert result.mrr == 1.0
        assert result.hit_rate_at_k[1] == 1.0


class TestGenerationMetrics:
    """Tests for GenerationMetrics."""
    
    def setup_method(self):
        """Setup test data."""
        self.metrics = GenerationMetrics()
        
        self.questions = [
            "What is safety stock?",
            "How is reorder point calculated?",
        ]
        
        self.generated_answers = [
            "Safety stock is extra inventory calculated as 1.5 * daily usage * lead time [Document: inventory.pdf, Page: 5].",
            "Reorder point = daily usage * lead time + safety stock [Document: inventory.pdf, Page: 6].",
        ]
        
        # Create source chunks
        chunks = [
            TextChunk(
                chunk_id="chunk_1",
                document_id="doc1",
                filename="inventory.pdf",
                text="Safety stock is extra inventory calculated as 1.5 * daily usage * lead time.",
                char_count=70,
                word_count=13,
                token_count=16,
                page_number=5,
                chunk_index=0,
                content_hash="hash1",
            ),
            TextChunk(
                chunk_id="chunk_2",
                document_id="doc1",
                filename="inventory.pdf",
                text="Reorder point = daily usage * lead time + safety stock.",
                char_count=55,
                word_count=10,
                token_count=12,
                page_number=6,
                chunk_index=1,
                content_hash="hash2",
            ),
        ]
        
        self.source_chunks_list = [
            [SearchResult(chunk=chunks[0], score=0.9, rank=1)],
            [SearchResult(chunk=chunks[1], score=0.85, rank=1)],
        ]
        
        self.expected_answers = [
            "Safety stock is calculated as 1.5 * daily usage * lead time.",
            "Reorder point equals daily usage times lead time plus safety stock.",
        ]
    
    def test_compute_metrics(self):
        """Test computing generation metrics."""
        result = self.metrics.compute(
            self.questions,
            self.generated_answers,
            self.source_chunks_list,
            self.expected_answers,
        )
        
        assert isinstance(result, GenerationMetricsResult)
        assert 0 <= result.faithfulness <= 1
        assert 0 <= result.answer_relevance <= 1
        assert 0 <= result.context_relevance <= 1
        assert 0 <= result.citation_correctness <= 1
        assert 0 <= result.answer_completeness <= 1
        assert len(result.per_query) == 2
    
    def test_faithfulness_with_citations(self):
        """Test faithfulness when citations match."""
        # Answers have valid citations
        result = self.metrics.compute(
            self.questions,
            self.generated_answers,
            self.source_chunks_list,
            self.expected_answers,
        )
        # Should have decent faithfulness due to matching citations
        assert result.faithfulness > 0
    
    def test_answer_relevance(self):
        """Test answer relevance calculation."""
        result = self.metrics.compute(
            self.questions,
            self.generated_answers,
            self.source_chunks_list,
            self.expected_answers,
        )
        assert 0 <= result.answer_relevance <= 1
    
    def test_context_relevance(self):
        """Test context relevance."""
        result = self.metrics.compute(
            self.questions,
            self.generated_answers,
            self.source_chunks_list,
            self.expected_answers,
        )
        assert 0 <= result.context_relevance <= 1
    
    def test_citation_correctness(self):
        """Test citation correctness."""
        result = self.metrics.compute(
            self.questions,
            self.generated_answers,
            self.source_chunks_list,
            self.expected_answers,
        )
        assert 0 <= result.citation_correctness <= 1
    
    def test_answer_completeness(self):
        """Test answer completeness."""
        result = self.metrics.compute(
            self.questions,
            self.generated_answers,
            self.source_chunks_list,
            self.expected_answers,
        )
        assert 0 <= result.answer_completeness <= 1
    
    def test_no_expected_answers(self):
        """Test without expected answers."""
        result = self.metrics.compute(
            self.questions,
            self.generated_answers,
            self.source_chunks_list,
            expected_answers=None,
        )
        
        assert result.answer_completeness == 1.0  # Default when no expected
    
    def test_mismatched_lengths(self):
        """Test error on mismatched input lengths."""
        with pytest.raises(ValueError):
            self.metrics.compute(
                ["q1", "q2"],
                ["a1"],
                self.source_chunks_list,
            )


class TestEvaluationFactories:
    """Tests for factory functions."""
    
    def test_create_evaluation_dataset(self):
        """Test dataset factory."""
        import tempfile
        temp_path = Path(tempfile.mkdtemp()) / "test.jsonl"
        dataset = create_evaluation_dataset(temp_path)
        
        assert isinstance(dataset, EvaluationDataset)
        assert len(dataset.examples) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])