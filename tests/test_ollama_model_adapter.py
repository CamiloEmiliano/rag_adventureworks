import os
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from adapters.ollama_model import OllamaChatModelAdapter
from protocols import ChatModelClient


class StructuredReply(BaseModel):
    value: str


class OllamaChatModelAdapterTests(unittest.TestCase):
    @patch.dict(os.environ, {"OLLAMA_HOST": "http://ollama.internal:11434"})
    @patch("adapters.ollama_model.ChatOllama")
    def test_chat_preserves_protocol_response_and_forwards_provider_options(
        self,
        chat_model_class,
    ) -> None:
        backend = Mock()
        backend.invoke.return_value = AIMessage(content="  local reply  ")
        chat_model_class.return_value = backend
        adapter = OllamaChatModelAdapter()

        response = adapter.chat(
            model="qwen2.5-coder:7b",
            messages=[
                {"role": "system", "content": "Be precise."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Previous reply"},
                {"role": "user", "content": "Continue"},
            ],
            options={"temperature": 0.0, "num_ctx": 8192},
        )

        self.assertIsInstance(adapter, ChatModelClient)
        self.assertEqual(response, {"message": {"content": "  local reply  "}})
        chat_model_class.assert_called_once_with(
            model="qwen2.5-coder:7b",
            base_url="http://ollama.internal:11434",
            temperature=0.0,
            num_ctx=8192,
        )
        forwarded_messages = backend.invoke.call_args.args[0]
        self.assertEqual(
            [type(message) for message in forwarded_messages],
            [SystemMessage, HumanMessage, AIMessage, HumanMessage],
        )
        self.assertEqual(
            [message.content for message in forwarded_messages],
            ["Be precise.", "Hello", "Previous reply", "Continue"],
        )

    @patch.dict(os.environ, {"OLLAMA_HOST": "http://ollama.internal:11434"})
    @patch("adapters.ollama_model.ChatOllama")
    def test_structured_uses_pydantic_json_schema_and_preserves_options(
        self,
        chat_model_class,
    ) -> None:
        backend = Mock()
        runnable = backend.with_structured_output.return_value
        runnable.invoke.return_value = StructuredReply(value="planned")
        chat_model_class.return_value = backend

        response = OllamaChatModelAdapter().structured(
            schema=StructuredReply,
            model="local-model",
            messages=[{"role": "user", "content": "Plan this"}],
            options={"temperature": 0.0, "num_ctx": 8192},
        )

        self.assertEqual(response, StructuredReply(value="planned"))
        chat_model_class.assert_called_once_with(
            model="local-model",
            base_url="http://ollama.internal:11434",
            temperature=0.0,
            num_ctx=8192,
        )
        backend.with_structured_output.assert_called_once_with(
            StructuredReply,
            method="json_schema",
        )
        self.assertIsInstance(runnable.invoke.call_args.args[0][0], HumanMessage)

    @patch("adapters.ollama_model.ChatOllama")
    def test_chat_does_not_swallow_provider_failures(self, chat_model_class) -> None:
        chat_model_class.return_value.invoke.side_effect = RuntimeError("ollama unavailable")

        with self.assertRaisesRegex(RuntimeError, "ollama unavailable"):
            OllamaChatModelAdapter().chat(
                model="local-model",
                messages=[{"role": "user", "content": "Hello"}],
            )


if __name__ == "__main__":
    unittest.main()
