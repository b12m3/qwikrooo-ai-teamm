import cv2
from recognition.embedding import extract_embedding
from recognition.matcher import calculate_similarity


image1 = cv2.imread("test_images/test_face.jpg")
image2 = cv2.imread("test_images/test_face_2.jpg")
image3 = cv2.imread("test_images/different_person.jpg")


embedding1 = extract_embedding(image1)
embedding2 = extract_embedding(image2)
embedding3 = extract_embedding(image3)


same_image_score = calculate_similarity(embedding1, embedding1)
image_comparison_score = calculate_similarity(embedding1, embedding2)
different_person_score = calculate_similarity(embedding1, embedding3)


print("Same Image Similarity:", same_image_score)
print("Image 1 vs Image 2:", image_comparison_score)
print("Image 1 vs Different Person:", different_person_score)