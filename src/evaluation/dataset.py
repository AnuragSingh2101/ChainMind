"""
Evaluation Dataset Module for SupplyChain Copilot.
Manages evaluation datasets with questions, expected answers, and relevant documents.
"""
import json
import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Optional, Dict, Any, Union

from ..config import get_settings
from ..utils.logging_config import LoggerMixin


@dataclass
class EvaluationExample:
    """Single evaluation example."""
    id: str
    question: str
    expected_answer: str
    relevant_doc_ids: List[str] = field(default_factory=list)
    relevant_chunk_ids: List[str] = field(default_factory=list)
    relevant_pages: Dict[str, List[int]] = field(default_factory=dict)  # doc_id -> pages
    category: str = "general"
    difficulty: str = "medium"  # easy, medium, hard
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationExample":
        return cls(**data)


class EvaluationDataset(LoggerMixin):
    """
    Manages evaluation dataset for RAG system.
    
    Features:
    - JSONL storage format
    - Category and difficulty filtering
    - Train/test splits
    - Dataset statistics
    - Example validation
    """
    
    def __init__(self, dataset_path: Optional[Union[str, Path]] = None):
        """
        Initialize evaluation dataset.
        
        Args:
            dataset_path: Path to dataset file (JSONL)
        """
        settings = get_settings()
        self.dataset_path = Path(dataset_path) if dataset_path else Path(settings.evaluation.dataset_path)
        self.examples: List[EvaluationExample] = []
        self._load()
    
    def _load(self) -> None:
        """Load dataset from JSONL file."""
        if self.dataset_path.exists():
            try:
                with open(self.dataset_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            data = json.loads(line)
                            self.examples.append(EvaluationExample.from_dict(data))
                self.logger.info(f"Loaded {len(self.examples)} examples from {self.dataset_path}")
            except Exception as e:
                self.logger.error(f"Failed to load dataset: {e}")
        else:
            self.logger.info(f"Dataset file not found: {self.dataset_path}, creating empty dataset")
            self._create_sample_dataset()
    
    def _create_sample_dataset(self) -> None:
        """Create a sample evaluation dataset for supply-chain domain."""
        sample_examples = [
            EvaluationExample(
                id="eval_001",
                question="What is safety stock and how is it calculated?",
                expected_answer="Safety stock is extra inventory kept to prevent stockouts. It's calculated as 1.5 * average daily usage * lead time in days.",
                relevant_doc_ids=["inventory_guide"],
                category="inventory",
                difficulty="easy",
            ),
            EvaluationExample(
                id="eval_002",
                question="What is the reorder point formula?",
                expected_answer="Reorder point = (Average daily usage * Lead time in days) + Safety stock",
                relevant_doc_ids=["inventory_guide"],
                category="inventory",
                difficulty="easy",
            ),
            EvaluationExample(
                id="eval_003",
                question="What procedures should be followed when a shipment is delayed?",
                expected_answer="When a shipment is delayed, notify the procurement team, update the expected delivery date in the system, and communicate with the customer if the delay affects their order.",
                relevant_doc_ids=["warehouse_sop", "transport_policy"],
                category="operations",
                difficulty="medium",
            ),
            EvaluationExample(
                id="eval_004",
                question="Explain the difference between FIFO and FEFO inventory management.",
                expected_answer="FIFO (First In, First Out) uses the oldest stock first. FEFO (First Expired, First Out) uses stock with the earliest expiration date first. FEFO is critical for perishable goods.",
                relevant_doc_ids=["inventory_guide", "warehouse_sop"],
                category="inventory",
                difficulty="medium",
            ),
            EvaluationExample(
                id="eval_005",
                question="What are the documented warehouse receiving procedures?",
                expected_answer="1. Verify shipment against purchase order. 2. Inspect for damage. 3. Count quantities. 4. Record in WMS. 5. Move to putaway staging area.",
                relevant_doc_ids=["warehouse_sop"],
                category="operations",
                difficulty="medium",
            ),
            EvaluationExample(
                id="eval_006",
                question="What does the supplier agreement say about delivery penalties?",
                expected_answer="The supplier agreement specifies a 2% penalty per week of delay, up to a maximum of 10% of order value.",
                relevant_doc_ids=["supplier_agreement"],
                category="procurement",
                difficulty="hard",
            ),
            EvaluationExample(
                id="eval_007",
                question="What are the transportation requirements for temperature-controlled shipments?",
                expected_answer="Temperature-controlled shipments must maintain 2-8°C throughout transit with continuous monitoring and data logging.",
                relevant_doc_ids=["transport_policy", "cold_chain_sop"],
                category="transport",
                difficulty="medium",
            ),
            EvaluationExample(
                id="eval_008",
                question="Summarize the inventory management policy.",
                expected_answer="The inventory management policy covers safety stock calculation, reorder points, cycle counting procedures, ABC classification, and expiration management using FEFO for perishables.",
                relevant_doc_ids=["inventory_policy", "inventory_guide"],
                category="inventory",
                difficulty="medium",
            ),
            EvaluationExample(
                id="eval_009",
                question="Compare the two uploaded procurement policies.",
                expected_answer="Policy A requires manager approval for orders over $5,000 while Policy B requires director approval for orders over $10,000. Policy A uses 3-way matching, Policy B uses 2-way matching for trusted vendors.",
                relevant_doc_ids=["procurement_policy_v1", "procurement_policy_v2"],
                category="procurement",
                difficulty="hard",
            ),
            EvaluationExample(
                id="eval_010",
                question="Which document contains the delivery escalation procedure?",
                expected_answer="The delivery escalation procedure is documented in the Transport Policy document, Section 4.2.",
                relevant_doc_ids=["transport_policy"],
                category="operations",
                difficulty="medium",
            ),
        ]
        
        self.examples = sample_examples
        self.save()
        self.logger.info(f"Created sample dataset with {len(sample_examples)} examples")
    
    def save(self, path: Optional[Union[str, Path]] = None) -> None:
        """Save dataset to JSONL file."""
        save_path = Path(path) if path else self.dataset_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(save_path, "w", encoding="utf-8") as f:
                for example in self.examples:
                    f.write(json.dumps(example.to_dict(), ensure_ascii=False) + "\n")
            self.logger.info(f"Saved {len(self.examples)} examples to {save_path}")
        except Exception as e:
            self.logger.error(f"Failed to save dataset: {e}")
    
    def add_example(self, example: EvaluationExample) -> None:
        """Add an example to the dataset."""
        # Check for duplicate ID
        if any(e.id == example.id for e in self.examples):
            raise ValueError(f"Example with ID {example.id} already exists")
        
        self.examples.append(example)
        self.save()
    
    def get_example(self, example_id: str) -> Optional[EvaluationExample]:
        """Get example by ID."""
        for example in self.examples:
            if example.id == example_id:
                return example
        return None
    
    def filter(
        self,
        category: Optional[str] = None,
        difficulty: Optional[str] = None,
    ) -> List[EvaluationExample]:
        """Filter examples by category and/or difficulty."""
        filtered = self.examples
        
        if category:
            filtered = [e for e in filtered if e.category == category]
        
        if difficulty:
            filtered = [e for e in filtered if e.difficulty == difficulty]
        
        return filtered
    
    def get_categories(self) -> List[str]:
        """Get unique categories."""
        return sorted(set(e.category for e in self.examples))
    
    def get_difficulties(self) -> List[str]:
        """Get unique difficulties."""
        return sorted(set(e.difficulty for e in self.examples))
    
    def get_stats(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        if not self.examples:
            return {"total": 0}
        
        categories = {}
        difficulties = {}
        
        for example in self.examples:
            categories[example.category] = categories.get(example.category, 0) + 1
            difficulties[example.difficulty] = difficulties.get(example.difficulty, 0) + 1
        
        avg_question_len = sum(len(e.question) for e in self.examples) / len(self.examples)
        avg_answer_len = sum(len(e.expected_answer) for e in self.examples) / len(self.examples)
        
        return {
            "total": len(self.examples),
            "categories": categories,
            "difficulties": difficulties,
            "avg_question_length": round(avg_question_len, 1),
            "avg_answer_length": round(avg_answer_len, 1),
        }
    
    def split(
        self,
        train_ratio: float = 0.8,
        stratify_by: str = "category",
    ) -> Tuple["EvaluationDataset", "EvaluationDataset"]:
        """
        Split dataset into train and test sets.
        
        Args:
            train_ratio: Ratio for training set
            stratify_by: Field to stratify by (category, difficulty)
            
        Returns:
            Tuple of (train_dataset, test_dataset)
        """
        import random
        
        # Group by stratification field
        groups = {}
        for example in self.examples:
            key = getattr(example, stratify_by, "unknown")
            if key not in groups:
                groups[key] = []
            groups[key].append(example)
        
        train_examples = []
        test_examples = []
        
        for group_examples in groups.values():
            random.shuffle(group_examples)
            split_idx = int(len(group_examples) * train_ratio)
            train_examples.extend(group_examples[:split_idx])
            test_examples.extend(group_examples[split_idx:])
        
        train_dataset = EvaluationDataset()
        train_dataset.examples = train_examples
        
        test_dataset = EvaluationDataset()
        test_dataset.examples = test_examples
        
        return train_dataset, test_dataset


def create_evaluation_dataset(
    dataset_path: Optional[Union[str, Path]] = None,
) -> EvaluationDataset:
    """Create an EvaluationDataset instance."""
    return EvaluationDataset(dataset_path)