"""LangChain Ollama embedding adapter with stable application error semantics."""

import os
from typing import NoReturn

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from config import EMBEDDING_MODEL


class OllamaEmbeddingsAdapter(Embeddings):
    """Expose local LangChain Ollama embeddings to the retrieval boundary."""

    def __init__(self, *, model: str = EMBEDDING_MODEL, base_url: str | None = None) -> None:
        resolved_base_url = base_url or os.environ.get("OLLAMA_HOST")
        model_kwargs = {"model": model}
        if resolved_base_url:
            model_kwargs["base_url"] = resolved_base_url
        self.model = model
        self.backend = OllamaEmbeddings(**model_kwargs)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed one document batch through the local Ollama backend."""
        try:
            return self.backend.embed_documents(texts)
        except Exception as exc:
            self._raise_embedding_error(exc)

    def embed_query(self, text: str) -> list[float]:
        """Embed one retrieval query through the local Ollama backend."""
        try:
            return self.backend.embed_query(text)
        except Exception as exc:
            self._raise_embedding_error(exc)

    def _raise_embedding_error(self, exc: Exception) -> NoReturn:
        """Raise the historical sanitized embedding boundary error."""
        raise RuntimeError(
            f"Ollama Embedding Error: Failed to generate vector. "
            f"Ensure Ollama is running and '{self.model}' is pulled.\n"
            f"Details: {exc}"
        ) from exc


ollama_embeddings = OllamaEmbeddingsAdapter()


__all__ = ["OllamaEmbeddingsAdapter", "ollama_embeddings"]
