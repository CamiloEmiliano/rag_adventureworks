import os
import unittest
from unittest.mock import Mock, patch

from langchain_core.embeddings import Embeddings

from adapters.ollama_embeddings import OllamaEmbeddingsAdapter


class OllamaEmbeddingsAdapterTests(unittest.TestCase):
    @patch.dict(os.environ, {"OLLAMA_HOST": "http://ollama.internal:11434"})
    @patch("adapters.ollama_embeddings.OllamaEmbeddings")
    def test_forwards_query_and_document_batches(self, embeddings_class) -> None:
        backend = Mock()
        backend.embed_query.return_value = [0.1, 0.2]
        backend.embed_documents.return_value = [[0.3, 0.4], [0.5, 0.6]]
        embeddings_class.return_value = backend
        adapter = OllamaEmbeddingsAdapter(model="nomic-embed-text")

        self.assertIsInstance(adapter, Embeddings)
        self.assertEqual(adapter.embed_query("employee records"), [0.1, 0.2])
        self.assertEqual(
            adapter.embed_documents(["departments", "employees"]),
            [[0.3, 0.4], [0.5, 0.6]],
        )
        embeddings_class.assert_called_once_with(
            model="nomic-embed-text",
            base_url="http://ollama.internal:11434",
        )
        backend.embed_query.assert_called_once_with("employee records")
        backend.embed_documents.assert_called_once_with(["departments", "employees"])

    @patch("adapters.ollama_embeddings.OllamaEmbeddings")
    def test_wraps_provider_failures_with_existing_message(self, embeddings_class) -> None:
        embeddings_class.return_value.embed_query.side_effect = RuntimeError("offline")

        with self.assertRaisesRegex(RuntimeError, "Ollama Embedding Error") as error:
            OllamaEmbeddingsAdapter(model="nomic-embed-text").embed_query("schema")

        self.assertIsInstance(error.exception.__cause__, RuntimeError)
        self.assertIn("nomic-embed-text", str(error.exception))


if __name__ == "__main__":
    unittest.main()
