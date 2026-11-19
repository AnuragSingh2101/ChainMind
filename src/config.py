"""
Configuration management for SupplyChain Copilot.
Uses Pydantic Settings for type-safe configuration with YAML and environment variable support.
"""
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml


class AppConfig(BaseSettings):
    """Application configuration."""
    name: str = "SupplyChain Copilot"
    version: str = "1.0.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000


class IngestionConfig(BaseSettings):
    """Document ingestion configuration."""
    supported_extensions: List[str] = [".pdf", ".docx", ".txt", ".md", ".csv"]
    max_file_size_mb: int = 50
    max_pages_per_pdf: int = 1000
    ocr_enabled: bool = False
    ocr_language: str = "eng"
    chunk_on_upload: bool = True


class ChunkingConfig(BaseSettings):
    """Text chunking configuration."""
    strategy: str = "recursive"  # fixed, recursive, sentence
    chunk_size: int = 512
    chunk_overlap: int = 50
    max_chunk_length: int = 1024
    min_chunk_length: int = 50
    preserve_sentences: bool = True
    preserve_paragraphs: bool = True


class CleaningConfig(BaseSettings):
    """Text cleaning configuration."""
    normalize_whitespace: bool = True
    remove_headers_footers: bool = True
    header_footer_threshold: float = 0.8
    remove_page_numbers: bool = True
    fix_encoding: bool = True
    remove_extra_newlines: bool = True


class ProcessingConfig(BaseSettings):
    """Text processing configuration."""
    chunking: ChunkingConfig = ChunkingConfig()
    cleaning: CleaningConfig = CleaningConfig()


class EmbeddingsConfig(BaseSettings):
    """Embedding model configuration."""
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_cache_dir: str = "./models/embeddings"
    batch_size: int = 32
    normalize_embeddings: bool = True
    device: str = "cpu"
    max_seq_length: int = 512
    embedding_dimension: int = 384


class VectorStoreConfig(BaseSettings):
    """Vector database configuration."""
    type: str = "chromadb"
    persist_directory: str = "./data/vectorstore"
    collection_name: str = "supplychain_documents"
    distance_metric: str = "cosine"
    hnsw_space: str = "cosine"
    hnsw_construction_ef: int = 100
    hnsw_search_ef: int = 50
    hnsw_m: int = 16


class SemanticRetrievalConfig(BaseSettings):
    """Semantic retrieval configuration."""
    top_k: int = 10
    score_threshold: float = 0.3


class BM25RetrievalConfig(BaseSettings):
    """BM25 retrieval configuration."""
    top_k: int = 10
    k1: float = 1.2
    b: float = 0.75


class HybridRetrievalConfig(BaseSettings):
    """Hybrid retrieval configuration."""
    top_k: int = 10
    fusion_method: str = "rrf"  # rrf, weighted
    rrf_k: int = 60
    semantic_weight: float = 0.6
    bm25_weight: float = 0.4
    score_threshold: float = 0.2


class RerankingConfig(BaseSettings):
    """Reranking configuration."""
    enabled: bool = True
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 5
    batch_size: int = 16
    device: str = "cpu"


class RetrievalConfig(BaseSettings):
    """Retrieval configuration."""
    semantic: SemanticRetrievalConfig = SemanticRetrievalConfig()
    bm25: BM25RetrievalConfig = BM25RetrievalConfig()
    hybrid: HybridRetrievalConfig = HybridRetrievalConfig()
    reranking: RerankingConfig = RerankingConfig()


class ContextConfig(BaseSettings):
    """Context construction configuration."""
    max_context_length: int = 4096
    max_chunks: int = 5
    prioritize_by_score: bool = True
    deduplicate_threshold: float = 0.9
    include_metadata: bool = True
    citation_format: str = "[Document: {filename}, Page: {page}]"


class OllamaConfig(BaseSettings):
    """Ollama LLM configuration."""
    base_url: str = "http://localhost:11434"
    model: str = "llama3.2:3b"
    temperature: float = 0.1
    top_p: float = 0.9
    num_ctx: int = 4096
    num_predict: int = 1024
    timeout: int = 60


class GeminiConfig(BaseSettings):
    """Gemini API configuration."""
    model: str = "gemini-1.5-flash"
    temperature: float = 0.1
    top_p: float = 0.9
    max_output_tokens: int = 2048
    safety_settings: List[Dict[str, str]] = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    ]


class ExtractiveConfig(BaseSettings):
    """Extractive fallback configuration."""
    max_sentences: int = 5
    min_relevance_score: float = 0.4


class GenerationConfig(BaseSettings):
    """Generation configuration."""
    backend: str = "gemini"  # ollama, gemini, extractive
    ollama: OllamaConfig = OllamaConfig()
    gemini: GeminiConfig = GeminiConfig()
    extractive: ExtractiveConfig = ExtractiveConfig()
    system_prompt: str = """
You are a supply-chain knowledge assistant. Answer questions using only the supplied document context. 
Every factual claim that relies on the uploaded documents must be supported by a citation. 
If the supplied context does not answer the question, explicitly state that the available documents 
do not provide enough information. Never invent document contents, figures, policies, or citations.

Format your response as:
Answer: [your answer with citations]
Sources: [list of cited documents with page numbers]
"""
    user_prompt_template: str = """
Context from uploaded documents:
{context}

Question: {question}

Answer using only the provided context. Cite sources using the format [Document: filename, Page: page_number].
"""


class CitationConfig(BaseSettings):
    """Citation validation configuration."""
    enabled: bool = True
    verify_document_exists: bool = True
    verify_page_exists: bool = True
    verify_context_match: bool = True
    strict_mode: bool = False


class EvaluationConfig(BaseSettings):
    """Evaluation configuration."""
    dataset_path: str = "./data/evaluation/dataset.jsonl"
    retrieval_metrics: List[str] = [
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "hit_rate_at_k",
        "ndcg_at_k",
    ]
    generation_metrics: List[str] = [
        "faithfulness",
        "answer_relevance",
        "context_relevance",
        "citation_correctness",
        "answer_completeness",
    ]
    k_values: List[int] = [1, 3, 5, 10]
    comparison_strategies: List[str] = [
        "semantic_only",
        "bm25_only",
        "hybrid",
        "hybrid_reranked",
    ]


class UIConfig(BaseSettings):
    """Streamlit UI configuration."""
    page_title: str = "SupplyChain Copilot"
    page_icon: str = "📦"
    layout: str = "wide"
    sidebar_state: str = "expanded"
    theme: Dict[str, str] = {
        "primary_color": "#1f77b4",
        "background_color": "#ffffff",
        "secondary_background_color": "#f0f2f6",
        "text_color": "#262730",
    }


class SecurityConfig(BaseSettings):
    """Security configuration."""
    max_file_size_mb: int = 50
    allowed_mime_types: List[str] = [
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
        "text/markdown",
        "text/csv",
    ]
    max_query_length: int = 1000
    rate_limit_requests: int = 30
    rate_limit_window_seconds: int = 60
    sanitize_filenames: bool = True
    block_executable_uploads: bool = True


class LoggingConfig(BaseSettings):
    """Logging configuration."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "./logs/supplychain_copilot.log"
    max_bytes: int = 10_485_760
    backup_count: int = 5
    console: bool = True


class Settings(BaseSettings):
    """Main settings class combining all configuration sections."""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )
    
    app: AppConfig = AppConfig()
    ingestion: IngestionConfig = IngestionConfig()
    processing: ProcessingConfig = ProcessingConfig()
    embeddings: EmbeddingsConfig = EmbeddingsConfig()
    vectorstore: VectorStoreConfig = VectorStoreConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    context: ContextConfig = ContextConfig()
    generation: GenerationConfig = GenerationConfig()
    citation: CitationConfig = CitationConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    ui: UIConfig = UIConfig()
    security: SecurityConfig = SecurityConfig()
    logging: LoggingConfig = LoggingConfig()
    
    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "Settings":
        """Load settings from YAML file."""
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)
    
    def to_yaml(self, yaml_path: Union[str, Path]) -> None:
        """Save settings to YAML file."""
        data = self.model_dump()
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get the global settings instance, loading from YAML if available."""
    global _settings
    if _settings is None:
        yaml_path = Path("config.yaml")
        if yaml_path.exists():
            _settings = Settings.from_yaml(yaml_path)
        else:
            _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    """Reload settings from configuration sources."""
    global _settings
    _settings = None
    return get_settings()


def set_settings(settings: Settings) -> None:
    """Set the global settings instance (useful for testing)."""
    global _settings
    _settings = settings