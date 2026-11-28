import numpy as np


def calculate_similarity(
    embedding1: np.ndarray,
    embedding2: np.ndarray
) -> float:

    if not isinstance(embedding1, np.ndarray):
        raise TypeError("First embedding must be a NumPy array")

    if not isinstance(embedding2, np.ndarray):
        raise TypeError("Second embedding must be a NumPy array")

    if embedding1.shape != (512,) or embedding2.shape != (512,):
        raise ValueError("Both embeddings must have exactly 512 values")

    if not np.isfinite(embedding1).all() or not np.isfinite(embedding2).all():
        raise ValueError("Embeddings contain invalid values")

    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)

    if norm1 == 0 or norm2 == 0:
        raise ValueError("Embedding cannot be a zero vector")

    similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)

    return float(np.clip(similarity, -1.0, 1.0))