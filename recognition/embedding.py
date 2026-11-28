import numpy as np
from insightface.app import FaceAnalysis


_app = None


def get_face_app():
    global _app

    if _app is None:
        _app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )

        _app.prepare(
            ctx_id=0,
            det_size=(640, 640)
        )

    return _app


def extract_embedding(image: np.ndarray) -> np.ndarray:

    if image is None:
        raise ValueError("Image is empty or None")

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array")

    if image.size == 0:
        raise ValueError("Image contains no data")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if image.dtype != np.uint8:
        raise ValueError("Image must have uint8 data type")

    faces = get_face_app().get(image)

    if len(faces) == 0:
        raise ValueError("No face detected")

    if len(faces) > 1:
        raise ValueError("Multiple faces detected")

    embedding = faces[0].normed_embedding

    return embedding.astype(np.float32)