
import cv2
import os

os.makedirs("registered_faces", exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access camera")
    exit()

print("Press S to save your face")
print("Press Q to quit")

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Cannot read camera frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Driver Face Enrollment", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        if len(faces) == 1:
            x, y, w, h = faces[0]
            face = frame[y:y+h, x:x+w]

            saved = cv2.imwrite(
                "registered_faces/driver_001.jpg",
                face
            )

            if saved:
                print("Face saved successfully!")
            else:
                print("Failed to save face")
        else:
            print("Please make sure exactly one face is visible")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
