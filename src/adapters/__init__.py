"""Runtime adapter implementations for external service boundaries."""

from adapters.ollama_model import OllamaChatModelAdapter, ollama_chat_model

__all__ = ["OllamaChatModelAdapter", "ollama_chat_model"]
