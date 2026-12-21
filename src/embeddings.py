from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import ollama

from config import EMBEDDING_MODEL

if TYPE_CHECKING:
    from protocols import EmbeddingProvider, SimilarityProvider


def get_embedding(text: str) -> list[float]:
    """
    Fetches a 768-dimension vector embedding for the given text
    from your local Ollama engine.
    """
    try:
        response = ollama.embeddings(model=EMBEDDING_MODEL, prompt=text)
        return response["embedding"]
    except Exception as e:
        raise RuntimeError(
            f"Ollama Embedding Error: Failed to generate vector. "
            f"Ensure Ollama is running and '{EMBEDDING_MODEL}' is pulled.\n"
            f"Details: {e}"
        ) from e


def calculate_similarity(
    vector_a: Sequence[float],
    vector_b: Sequence[float],
) -> float:
    """
    Computes the cosine similarity between two numeric vectors.
    Returns a score between -1.0 and 1.0, where higher is more similar.
    """
    array_a = np.array(vector_a)
    array_b = np.array(vector_b)
    dot_product = np.dot(array_a, array_b)
    norm_a = np.linalg.norm(array_a)
    norm_b = np.linalg.norm(array_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0  # Prevent division by zero errors on empty vectors
    return float(dot_product / (norm_a * norm_b))


if TYPE_CHECKING:
    _embedding_provider_contract: EmbeddingProvider = get_embedding
    _similarity_provider_contract: SimilarityProvider = calculate_similarity


# Quick validation routine to run embeddings.py directly
if __name__ == "__main__":
    print("Testing local Ollama connection...")
    try:
        test_phrase = "Employee records and HR departments"
        vec = get_embedding(test_phrase)
        print("Success! Generated embedding vector.")
        print(f"Vector Dimensions: {len(vec)} (Should be 768)")
        print(f"First 5 values: {vec[:5]}")
    except Exception as err:
        print(f"Test Failed: {err}")
