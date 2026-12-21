import unittest
from unittest.mock import patch

import embeddings


class EmbeddingGenerationTests(unittest.TestCase):
    @patch("embeddings.ollama.embeddings")
    def test_get_embedding_uses_configured_model_and_prompt(self, ollama_embeddings) -> None:
        ollama_embeddings.return_value = {"embedding": [0.1, 0.2, 0.3]}

        result = embeddings.get_embedding("employee records")

        self.assertEqual(result, [0.1, 0.2, 0.3])
        ollama_embeddings.assert_called_once_with(
            model=embeddings.EMBEDDING_MODEL,
            prompt="employee records",
        )

    @patch("embeddings.ollama.embeddings")
    def test_get_embedding_wraps_ollama_failures(self, ollama_embeddings) -> None:
        source_error = RuntimeError("ollama is offline")
        ollama_embeddings.side_effect = source_error

        with self.assertRaisesRegex(RuntimeError, "Ollama Embedding Error") as error:
            embeddings.get_embedding("employee records")

        self.assertIs(error.exception.__cause__, source_error)
        self.assertIn(embeddings.EMBEDDING_MODEL, str(error.exception))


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
