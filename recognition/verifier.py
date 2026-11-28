import numpy as np

from recognition.embedding import extract_embedding
from recognition.matcher import calculate_similarity


def verify_driver(
    image: np.ndarray,
    reference_embedding: np.ndarray,
    threshold: float
) -> dict:

    if not isinstance(threshold, (int, float)):
        raise TypeError("Threshold must be a number")

    if not -1 <= threshold <= 1:
        raise ValueError("Threshold must be between -1 and 1")

    current_embedding = extract_embedding(image)

    similarity = calculate_similarity(
        current_embedding,
        reference_embedding
    )

    verified = similarity >= threshold

    return {
        "verified": verified,
        "similarity": similarity,
        "threshold": float(threshold)
    }