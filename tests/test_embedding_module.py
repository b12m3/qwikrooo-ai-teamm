import cv2
from recognition.embedding import extract_embedding


image = cv2.imread("test_images/test_face.jpg")

try:
    embedding = extract_embedding(image)

    print("Face Embedding Extracted Successfully!")
    print("Embedding Shape:", embedding.shape)
    print("Data Type:", embedding.dtype)
    print("Embedding Norm:", round(float((embedding ** 2).sum() ** 0.5), 4))

except (ValueError, TypeError) as error:
    print("Error:", error)