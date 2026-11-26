
import cv2
import os
import re
import argparse
import ctypes
import time

from datetime import datetime
from image_utils import validate_image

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

    save_dir = os.path.join(
        "verification_images",
        driver_id
    )

    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Cannot access camera.")
        return

    print("Verification camera started.")
    print("Press S to capture image.")
    print("Press Q or ESC to exit.")

    previous_s = False
    previous_q = False
    previous_esc = False

    window_name = "Driver Face Verification"

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while True:

            ret, frame = cap.read()

            if not ret or frame is None:
                print("Cannot read camera frame.")
                break

            display_frame = frame.copy()

            cv2.putText(
                display_frame,
                "S: CAPTURE | Q: QUIT",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow(window_name, display_frame)
            cv2.waitKey(1)

            current_s = key_pressed(VK_S)
            current_q = key_pressed(VK_Q)
            current_esc = key_pressed(VK_ESC)

            if current_s and not previous_s:

                is_valid, message = validate_image(frame)

                if is_valid:

                    timestamp = datetime.now().strftime(
                        "%Y%m%d_%H%M%S_%f"
                    )

                    filename = f"verification_{timestamp}.jpg"

                    save_path = os.path.join(
                        save_dir,
                        filename
                    )

                    saved = cv2.imwrite(save_path, frame)

                    if saved:
                        print("Verification image saved!")
                        print("Validation:", message)
                        print("Driver ID:", driver_id)
                        print("Image shape:", frame.shape)
                        print("Image dtype:", frame.dtype)
                        print("Saved at:", os.path.abspath(save_path))
                        break

                    print("Failed to save image.")

                else:
                    print("Image validation failed:", message)

            if (current_q and not previous_q) or (
                current_esc and not previous_esc
            ):
                print("Closing verification...")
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
        print("Verification capture closed.")


if __name__ == "__main__":
    main()
