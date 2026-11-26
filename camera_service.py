
import cv2
import ctypes
import time

from image_utils import validate_image


def is_key_pressed(key):
    return ctypes.windll.user32.GetAsyncKeyState(key) & 0x8000


def capture_image(camera_index=0):

    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("Error: Could not open camera.")
        return None

    captured_image = None

    print("Camera started successfully.")
    print("Press S to capture.")
    print("Press Q or ESC to cancel.")

    try:
        while True:

            ret, frame = camera.read()

            if not ret or frame is None:
                print("Error: Could not read camera frame.")
                break

            cv2.imshow("Camera Preview", frame)

            # Update camera window
            cv2.waitKey(1)

            # Capture image
            if is_key_pressed(ord("S")):

                time.sleep(0.2)

                image = frame.copy()

                is_valid, message = validate_image(image)

                if is_valid:
                    captured_image = image
                    print("\nImage captured successfully!")
                    print("Validation:", message)
                    print("Image shape:", image.shape)
                    print("Image dtype:", image.dtype)
                else:
                    print("Invalid image:", message)

                break

            # Cancel capture
            if is_key_pressed(ord("Q")) or is_key_pressed(0x1B):
                print("\nCapture cancelled.")
                break

    except Exception as error:
        print("Camera error:", error)

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camera released.")

    return captured_image
