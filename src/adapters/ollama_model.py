"""LangChain Ollama adapter for the application chat-model protocol."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from langchain_core.messages import convert_to_messages
from langchain_ollama import ChatOllama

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
        model_kwargs = dict(options or {})
        model_kwargs["model"] = model

        resolved_base_url = self.base_url or os.environ.get("OLLAMA_HOST")
        if resolved_base_url:
            model_kwargs["base_url"] = resolved_base_url

        langchain_messages = convert_to_messages(
            [(message["role"], message["content"]) for message in messages]
        )
        response = ChatOllama(**model_kwargs).invoke(langchain_messages)
        if not isinstance(response.content, str):
            raise TypeError("Ollama chat model returned non-text content")
        return {"message": {"content": response.content}}


ollama_chat_model = OllamaChatModelAdapter()

if TYPE_CHECKING:
    _chat_model_contract: ChatModelClient = ollama_chat_model


__all__ = ["OllamaChatModelAdapter", "ollama_chat_model"]
