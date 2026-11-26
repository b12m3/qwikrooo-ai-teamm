import cv2

from recognition.embedding import extract_embedding
from recognition.verifier import verify_driver


reference_image = cv2.imread("test_images/test_face.jpg")
same_person_image = cv2.imread("test_images/test_face.jpg")
different_person_image = cv2.imread("test_images/different_person.jpg")


reference_embedding = extract_embedding(reference_image)

threshold = 0.5


same_person_result = verify_driver(
    same_person_image,
    reference_embedding,
    threshold
)

different_person_result = verify_driver(
    different_person_image,
    reference_embedding,
    threshold
)


print("Same Person Result:")
print(same_person_result)

print("\nDifferent Person Result:")
print(different_person_result)