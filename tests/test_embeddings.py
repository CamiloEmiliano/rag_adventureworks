import unittest
from unittest.mock import patch

import embeddings


class EmbeddingGenerationTests(unittest.TestCase):
    @patch("embeddings.ollama_embeddings.embed_query")
    def test_get_embedding_uses_shared_langchain_adapter(self, embed_query) -> None:
        embed_query.return_value = [0.1, 0.2, 0.3]

        result = embeddings.get_embedding("employee records")

        self.assertEqual(result, [0.1, 0.2, 0.3])
        embed_query.assert_called_once_with("employee records")

    @patch("embeddings.ollama_embeddings.embed_query")
    def test_get_embedding_preserves_adapter_failure(self, embed_query) -> None:
        source_error = RuntimeError("Ollama Embedding Error: provider unavailable")
        embed_query.side_effect = source_error

        with self.assertRaisesRegex(RuntimeError, "Ollama Embedding Error") as error:
            embeddings.get_embedding("employee records")

        self.assertIs(error.exception, source_error)


class SimilarityTests(unittest.TestCase):
    def test_calculate_similarity_returns_expected_scores(self) -> None:
        cases = [
            ([1.0, 0.0], [1.0, 0.0], 1.0),
            ([1.0, 0.0], [0.0, 1.0], 0.0),
            ([1.0, 0.0], [-1.0, 0.0], -1.0),
        ]

        for vector_a, vector_b, expected in cases:
            with self.subTest(vector_a=vector_a, vector_b=vector_b):
                self.assertAlmostEqual(
                    embeddings.calculate_similarity(vector_a, vector_b),
                    expected,
                )

    def test_calculate_similarity_returns_zero_for_zero_vector(self) -> None:
        self.assertEqual(
            embeddings.calculate_similarity([0.0, 0.0], [1.0, 2.0]),
            0.0,
        )
        self.assertEqual(
            embeddings.calculate_similarity([1.0, 2.0], [0.0, 0.0]),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
