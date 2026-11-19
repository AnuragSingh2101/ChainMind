"""
LLM Client Module for SupplyChain Copilot.
Provides unified interface for multiple LLM backends.
"""
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, AsyncGenerator

from ..config import get_settings
from ..utils.logging_config import LoggerMixin


@dataclass
class GenerationConfig:
    """Configuration for LLM generation."""
    temperature: float = 0.1
    top_p: float = 0.9
    max_tokens: int = 1024
    stop_sequences: List[str] = None


@dataclass
class GenerationResult:
    """Result of LLM generation."""
    text: str
    model: str
    usage: Dict[str, int]
    metadata: Dict[str, Any]


class BaseLLMClient(ABC, LoggerMixin):
    """Abstract base class for LLM clients."""
    
    def __init__(self, config: Optional[GenerationConfig] = None):
        self.config = config or GenerationConfig()
        self.logger.info(f"{self.__class__.__name__} initialized")
    
    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> GenerationResult:
        """Generate text from prompt."""
        pass
    
    @abstractmethod
    def generate_stream(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> AsyncGenerator[str, None]:
        """Generate text stream from prompt."""
        pass
    
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return model name."""
        pass
    
    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Check if client is available."""
        pass


class GeminiClient(BaseLLMClient):
    """Google Gemini API client."""
    
    def __init__(self, config: Optional[GenerationConfig] = None):
        settings = get_settings()
        gemini_cfg = settings.generation.gemini
        
        super().__init__(config)
        
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.model_name = gemini_cfg.model
        self.generation_config = {
            "temperature": gemini_cfg.temperature,
            "top_p": gemini_cfg.top_p,
            "max_output_tokens": gemini_cfg.max_output_tokens,
        }
        self.safety_settings = gemini_cfg.safety_settings
        self._model = None
        
        if self.api_key:
            self._init_model()
        else:
            self.logger.warning("GEMINI_API_KEY not set, Gemini client unavailable")
    
    def _init_model(self) -> None:
        """Initialize Gemini model."""
        try:
            import google.generativeai as genai
            
            genai.configure(api_key=self.api_key)
            self._model = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config=self.generation_config,
                safety_settings=self.safety_settings,
            )
            self.logger.info(f"Gemini model initialized: {self.model_name}")
        except ImportError:
            self.logger.error("google-generativeai not installed. Run: pip install google-generativeai")
        except Exception as e:
            self.logger.error(f"Failed to initialize Gemini: {e}")
    
    @property
    def is_available(self) -> bool:
        return self._model is not None
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> GenerationResult:
        """Generate text using Gemini."""
        if not self.is_available:
            raise RuntimeError("Gemini client not available. Check API key and installation.")
        
        try:
            # Combine system prompt and user prompt
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"
            
            response = self._model.generate_content(full_prompt)
            
            text = response.text if response.text else ""
            
            # Extract usage if available
            usage = {}
            if hasattr(response, 'usage_metadata'):
                usage = {
                    "prompt_tokens": getattr(response.usage_metadata, 'prompt_token_count', 0),
                    "completion_tokens": getattr(response.usage_metadata, 'candidates_token_count', 0),
                    "total_tokens": getattr(response.usage_metadata, 'total_token_count', 0),
                }
            
            return GenerationResult(
                text=text,
                model=self.model_name,
                usage=usage,
                metadata={"finish_reason": getattr(response, 'finish_reason', None)},
            )
            
        except Exception as e:
            self.logger.error(f"Gemini generation failed: {e}")
            raise
    
    async def generate_stream(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> AsyncGenerator[str, None]:
        """Generate streaming response from Gemini."""
        if not self.is_available:
            raise RuntimeError("Gemini client not available")
        
        try:
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"
            
            response = self._model.generate_content(full_prompt, stream=True)
            
            for chunk in response:
                if chunk.text:
                    yield chunk.text
                    
        except Exception as e:
            self.logger.error(f"Gemini streaming failed: {e}")
            raise


class OllamaClient(BaseLLMClient):
    """Ollama local LLM client."""
    
    def __init__(self, config: Optional[GenerationConfig] = None):
        settings = get_settings()
        ollama_cfg = settings.generation.ollama
        
        super().__init__(config)
        
        self.base_url = ollama_cfg.base_url
        self.model_name = ollama_cfg.model
        self.default_options = {
            "temperature": ollama_cfg.temperature,
            "top_p": ollama_cfg.top_p,
            "num_ctx": ollama_cfg.num_ctx,
            "num_predict": ollama_cfg.num_predict,
        }
        self._client = None
        self._init_client()
    
    def _init_client(self) -> None:
        """Initialize Ollama client."""
        try:
            import ollama
            
            self._client = ollama.Client(host=self.base_url)
            # Test connection
            self._client.list()
            self.logger.info(f"Ollama client initialized: {self.base_url}, model={self.model_name}")
        except ImportError:
            self.logger.warning("ollama not installed. Run: pip install ollama")
        except Exception as e:
            self.logger.warning(f"Ollama not available at {self.base_url}: {e}")
    
    @property
    def is_available(self) -> bool:
        return self._client is not None
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> GenerationResult:
        """Generate text using Ollama."""
        if not self.is_available:
            raise RuntimeError("Ollama client not available. Check if Ollama is running.")
        
        try:
            import ollama
            
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            options = {**self.default_options, **kwargs}
            
            response = self._client.chat(
                model=self.model_name,
                messages=messages,
                options=options,
            )
            
            text = response.get("message", {}).get("content", "")
            
            usage = {
                "prompt_tokens": response.get("prompt_eval_count", 0),
                "completion_tokens": response.get("eval_count", 0),
                "total_tokens": response.get("prompt_eval_count", 0) + response.get("eval_count", 0),
            }
            
            return GenerationResult(
                text=text,
                model=self.model_name,
                usage=usage,
                metadata={"done": response.get("done", True)},
            )
            
        except Exception as e:
            self.logger.error(f"Ollama generation failed: {e}")
            raise
    
    async def generate_stream(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> AsyncGenerator[str, None]:
        """Generate streaming response from Ollama."""
        if not self.is_available:
            raise RuntimeError("Ollama client not available")
        
        try:
            import ollama
            
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            options = {**self.default_options, **kwargs}
            
            stream = self._client.chat(
                model=self.model_name,
                messages=messages,
                options=options,
                stream=True,
            )
            
            for chunk in stream:
                if "message" in chunk and "content" in chunk["message"]:
                    content = chunk["message"]["content"]
                    if content:
                        yield content
                        
        except Exception as e:
            self.logger.error(f"Ollama streaming failed: {e}")
            raise


class ExtractiveClient(BaseLLMClient):
    """Extractive fallback client - returns relevant passages directly."""
    
    def __init__(self, config: Optional[GenerationConfig] = None):
        settings = get_settings()
        ext_cfg = settings.generation.extractive
        
        super().__init__(config)
        
        self.max_sentences = ext_cfg.max_sentences
        self.min_relevance_score = ext_cfg.min_relevance_score
        self.model_name = "extractive-fallback"
    
    @property
    def is_available(self) -> bool:
        return True  # Always available
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> GenerationResult:
        """
        Extractive generation - returns relevant passages from context.
        Expects context to be in the prompt.
        """
        # This is a fallback - in practice, the AnswerGenerator handles extraction
        # This client just returns a message indicating extractive mode
        text = (
            "[Extractive Mode] The answer is based on the retrieved document passages below. "
            "Please refer to the cited sources for detailed information.\n\n"
            "Note: No generative LLM is configured. The system returns relevant passages directly."
        )
        
        return GenerationResult(
            text=text,
            model=self.model_name,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            metadata={"mode": "extractive"},
        )
    
    async def generate_stream(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> AsyncGenerator[str, None]:
        """Stream extractive response."""
        result = self.generate(prompt, system_prompt, **kwargs)
        yield result.text


def create_llm_client(backend: Optional[str] = None, config: Optional[GenerationConfig] = None) -> BaseLLMClient:
    """
    Factory function to create LLM client based on backend.
    
    Args:
        backend: Backend name (gemini, ollama, extractive)
        config: Generation configuration
        
    Returns:
        LLM client instance
    """
    settings = get_settings()
    backend = backend or settings.generation.backend
    
    if backend == "gemini":
        return GeminiClient(config)
    elif backend == "ollama":
        return OllamaClient(config)
    elif backend == "extractive":
        return ExtractiveClient(config)
    else:
        raise ValueError(f"Unknown LLM backend: {backend}")


class LLMClientManager(LoggerMixin):
    """Manages multiple LLM clients with fallback."""
    
    def __init__(self):
        settings = get_settings()
        self.primary_backend = settings.generation.backend
        self.clients = {}
        self._init_clients()
    
    def _init_clients(self) -> None:
        """Initialize all available clients."""
        # Try to create each client
        for backend in ["gemini", "ollama", "extractive"]:
            try:
                client = create_llm_client(backend)
                if client.is_available:
                    self.clients[backend] = client
                    self.logger.info(f"LLM client available: {backend}")
                else:
                    self.logger.info(f"LLM client not available: {backend}")
            except Exception as e:
                self.logger.debug(f"Failed to init {backend} client: {e}")
        
        # Ensure extractive is always available as last resort
        if "extractive" not in self.clients:
            self.clients["extractive"] = ExtractiveClient()
    
    def get_client(self, backend: Optional[str] = None) -> BaseLLMClient:
        """Get client for backend (with fallback)."""
        backend = backend or self.primary_backend
        
        if backend in self.clients:
            return self.clients[backend]
        
        # Fallback priority
        for fallback in ["gemini", "ollama", "extractive"]:
            if fallback in self.clients:
                self.logger.warning(f"Falling back to {fallback} backend")
                return self.clients[fallback]
        
        raise RuntimeError("No LLM clients available")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        backend: Optional[str] = None,
        **kwargs
    ) -> GenerationResult:
        """Generate with automatic fallback."""
        client = self.get_client(backend)
        try:
            return client.generate(prompt, system_prompt, **kwargs)
        except Exception as e:
            self.logger.error(f"Generation failed with {client.model_name}: {e}")
            # Try fallback
            for fallback_name, fallback_client in self.clients.items():
                if fallback_client != client:
                    try:
                        self.logger.info(f"Trying fallback: {fallback_name}")
                        return fallback_client.generate(prompt, system_prompt, **kwargs)
                    except Exception:
                        continue
            raise RuntimeError("All LLM backends failed")