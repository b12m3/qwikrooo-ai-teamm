from camera_service import capture_image
from recognition import extract_embedding


def main():
    print("Starting Face Recognition Test...")

    image = capture_image()

    if image is None:
        print("No image captured.")
        return

    print("\nExtracting face embedding...")

    try:
        embedding = extract_embedding(image)

        print("\nFace detected successfully!")
        print("Embedding shape:", embedding.shape)
        print("Embedding dtype:", embedding.dtype)
        print("Embedding size:", embedding.size)

    except Exception as error:
        print("\nRecognition failed:", error)


if __name__ == "__main__":
    main()