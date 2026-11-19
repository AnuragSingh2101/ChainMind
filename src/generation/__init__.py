"""
Generation Module for SupplyChain Copilot.
Provides LLM clients, prompt templates, answer generation, and citation validation.
"""
from .llm_client import (
    BaseLLMClient,
    GenerationConfig,
    GenerationResult,
    GeminiClient,
    OllamaClient,
    ExtractiveClient,
    LLMClientManager,
    create_llm_client,
)
from .prompt_templates import (
    SYSTEM_PROMPT_GROUNDED,
    SYSTEM_PROMPT_EXTRACTIVE,
    SYSTEM_PROMPT_COMPARISON,
    SYSTEM_PROMPT_SUMMARIZATION,
    USER_PROMPT_QA,
    USER_PROMPT_EXTRACTIVE,
    USER_PROMPT_COMPARISON,
    USER_PROMPT_SUMMARIZATION,
    CITATION_FORMAT,
    PromptBuilder,
    get_prompt_builder,
    build_few_shot_prompt,
    FEW_SHOT_EXAMPLES,
)
from .context_builder import (
    ContextConfig,
    ContextResult,
    ContextBuilder,
    create_context_builder,
)
from .answer_generator import (
    GenerationConfig as AnswerGenConfig,
    AnswerResult,
    AnswerGenerator,
    create_answer_generator,
)
from .citation_validator import (
    CitationValidationConfig,
    Citation,
    ValidationResult,
    CitationValidator,
    validate_citations,
    extract_citations,
)

__all__ = [
    # LLM Clients
    "BaseLLMClient",
    "GenerationConfig",
    "GenerationResult",
    "GeminiClient",
    "OllamaClient",
    "ExtractiveClient",
    "LLMClientManager",
    "create_llm_client",
    # Prompt Templates
    "SYSTEM_PROMPT_GROUNDED",
    "SYSTEM_PROMPT_EXTRACTIVE",
    "SYSTEM_PROMPT_COMPARISON",
    "SYSTEM_PROMPT_SUMMARIZATION",
    "USER_PROMPT_QA",
    "USER_PROMPT_EXTRACTIVE",
    "USER_PROMPT_COMPARISON",
    "USER_PROMPT_SUMMARIZATION",
    "CITATION_FORMAT",
    "PromptBuilder",
    "get_prompt_builder",
    "build_few_shot_prompt",
    "FEW_SHOT_EXAMPLES",
    # Context Builder
    "ContextConfig",
    "ContextResult",
    "ContextBuilder",
    "create_context_builder",
    # Answer Generator
    "GenerationConfig",
    "AnswerResult",
    "AnswerGenerator",
    "create_answer_generator",
    # Citation Validator
    "CitationValidationConfig",
    "Citation",
    "ValidationResult",
    "CitationValidator",
    "validate_citations",
    "extract_citations",
]