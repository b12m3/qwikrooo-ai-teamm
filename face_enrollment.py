
import cv2
import os
import re
import argparse
import ctypes
import time

user32 = ctypes.windll.user32

VK_S = 0x53
VK_Q = 0x51
VK_ESC = 0x1B


def key_pressed(key):
    return bool(user32.GetAsyncKeyState(key) & 0x8000)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--driver-id", required=True)

    args = parser.parse_args()
    driver_id = args.driver_id.strip()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", driver_id):
        print("Invalid Driver ID")
        return

    save_dir = os.path.join("registered_faces", driver_id)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "reference.jpg")

    if os.path.exists(save_path):
        print("Reference image already exists.")
        return

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    if cascade.empty():
        print("Could not load face detection model.")
        return

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Cannot access camera.")
        return

    print("Camera started.")
    print("Press S to save.")
    print("Press Q or ESC to exit.")

    previous_s = False
    previous_q = False
    previous_esc = False

    window_name = "Driver Face Enrollment"

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while True:

            ret, frame = cap.read()

            if not ret or frame is None:
                print("Cannot read camera frame.")
                break

            original_frame = frame.copy()
            display_frame = frame.copy()

            gray = cv2.cvtColor(
                original_frame,
                cv2.COLOR_BGR2GRAY
            )

            faces = cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(100, 100)
            )

            for (x, y, w, h) in faces:
                cv2.rectangle(
                    display_frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                display_frame,
                "S: SAVE | Q: QUIT",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow(window_name, display_frame)

            # Update the OpenCV window
            cv2.waitKey(1)

            current_s = key_pressed(VK_S)
            current_q = key_pressed(VK_Q)
            current_esc = key_pressed(VK_ESC)

            if current_s and not previous_s:

                if len(faces) == 1:

                    x, y, w, h = faces[0]

                    padding = 30

                    height, width = original_frame.shape[:2]

                    x1 = max(0, x - padding)
                    y1 = max(0, y - padding)
                    x2 = min(width, x + w + padding)
                    y2 = min(height, y + h + padding)

                    face = original_frame[y1:y2, x1:x2]

                    saved = cv2.imwrite(save_path, face)

                    if saved:
                        print("Face saved successfully!")
                        print("Driver ID:", driver_id)
                        print("Saved at:", os.path.abspath(save_path))
                        break

                    print("Failed to save face.")

                else:
                    print("Exactly one face must be visible.")

            if (current_q and not previous_q) or (
                current_esc and not previous_esc
            ):
                print("Closing enrollment...")
                break

            previous_s = current_s
            previous_q = current_q
            previous_esc = current_esc

            if cv2.getWindowProperty(
                window_name,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                print("Camera window closed.")
                break

            time.sleep(0.03)

    except KeyboardInterrupt:
        print("Program interrupted.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released.")
        print("Enrollment closed.")


if __name__ == "__main__":
    main()
