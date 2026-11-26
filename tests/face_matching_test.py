import cv2
import numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(ctx_id=0, det_size=(640, 640))


def get_embedding(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    faces = app.get(image)

    if len(faces) == 0:
        raise ValueError(f"No face detected in: {image_path}")

    if len(faces) > 1:
        raise ValueError(f"Multiple faces detected in: {image_path}")

    return faces[0].normed_embedding


def compare_faces(embedding1, embedding2):
    similarity = np.dot(embedding1, embedding2)
    return float(similarity)


image1 = get_embedding("test_images/test_face.jpg")
image2 = get_embedding("test_images/test_face_2.jpg")
image3 = get_embedding("test_images/different_person.jpg")

same_person = compare_faces(image1, image2)
same_image = compare_faces(image1, image1)
different_person = compare_faces(image1, image3)

print("\nSame Person Similarity:", same_person)
print("Different Person Similarity:", different_person)
print("Same Image Similarity:", same_image)