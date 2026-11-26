import cv2
from insightface.app import FaceAnalysis

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(ctx_id=0, det_size=(640, 640))

image = cv2.imread("test_images/test_face.jpg")

if image is None:
    print("Error: Could not load image")
    exit()

faces = app.get(image)

if len(faces) == 0:
    print("No face detected")

else:
    for face in faces:
        embedding = face.embedding

        print("Face detected successfully!")
        print("Bounding Box:", face.bbox)
        print("Embedding Shape:", embedding.shape)
        print("Embedding:", embedding)