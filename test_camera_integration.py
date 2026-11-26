
import numpy as np

from camera_service import capture_image


def receive_image(image):

    print("\n--- Image Received by AI Module ---")

    if image is None:
        print("Error: No image received.")
        return

    print("Image received successfully!")
    print("Data type:", type(image))
    print("Is NumPy Array:", isinstance(image, np.ndarray))
    print("Image shape:", image.shape)
    print("Image dtype:", image.dtype)
    print("Image channels:", image.shape[2])

    print("\nImage is ready for AI processing.")


def main():

    print("Starting Camera-to-AI Integration Test...")

    image = capture_image()

    if image is not None:
        receive_image(image)
    else:
        print("Integration test cancelled or failed.")


if __name__ == "__main__":
    main()
