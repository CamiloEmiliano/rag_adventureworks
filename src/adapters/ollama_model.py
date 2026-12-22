"""LangChain Ollama adapter for the application chat-model protocol."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from langchain_core.messages import convert_to_messages
from langchain_ollama import ChatOllama
from pydantic import BaseModel

if TYPE_CHECKING:
    from protocols import ChatMessage, ChatModelClient, ChatModelResponse


class OllamaChatModelAdapter:
    """Expose ChatOllama through the legacy synchronous mapping response contract."""

    def __init__(self, *, base_url: str | None = None) -> None:
        self.base_url = base_url

    def chat(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        options: Mapping[str, Any] | None = None,
    ) -> ChatModelResponse:
        """Invoke one local Ollama chat model and preserve the existing response shape."""
        response = self._build_model(model=model, options=options).invoke(
            self._convert_messages(messages)
        )
        if not isinstance(response.content, str):
            raise TypeError("Ollama chat model returned non-text content")
        return {"message": {"content": response.content}}

    def structured(
        self,
        *,
        schema: type[BaseModel],
        model: str,
        messages: list[ChatMessage],
        options: Mapping[str, Any] | None = None,
    ) -> BaseModel:
        """Invoke one local model with validated Pydantic structured output."""
        structured_model = self._build_model(model=model, options=options).with_structured_output(
            schema,
            method="json_schema",
        )
        response = structured_model.invoke(self._convert_messages(messages))
        if not isinstance(response, schema):
            raise TypeError("Ollama chat model returned unexpected structured content")
        return response

    def _build_model(
        self,
        *,
        model: str,
        options: Mapping[str, Any] | None,
    ) -> ChatOllama:
        """Build one configured local ChatOllama client."""
        model_kwargs = dict(options or {})
        model_kwargs["model"] = model
        resolved_base_url = self.base_url or os.environ.get("OLLAMA_HOST")
        if resolved_base_url:
            model_kwargs["base_url"] = resolved_base_url
        return ChatOllama(**model_kwargs)

    @staticmethod
    def _convert_messages(messages: list[ChatMessage]) -> list[Any]:
        """Convert protocol message dictionaries to LangChain message models."""
        return convert_to_messages([(message["role"], message["content"]) for message in messages])


ollama_chat_model = OllamaChatModelAdapter()

if TYPE_CHECKING:
    _chat_model_contract: ChatModelClient = ollama_chat_model


__all__ = ["OllamaChatModelAdapter", "ollama_chat_model"]
