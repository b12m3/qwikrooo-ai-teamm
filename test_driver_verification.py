
from image_utils import load_image
from camera_service import capture_image
from recognition import verify_driver


def main():
    print("Loading registered driver's image...")

    reference_image = load_image(
        "registered_faces/DR002/reference.jpg"
    )

    from recognition import extract_embedding

    reference_embedding = extract_embedding(reference_image)

    print("Reference embedding extracted successfully.")

    print("\nStarting verification camera...")

    current_image = capture_image()

    if current_image is None:
        print("Verification cancelled.")
        return

    print("\nVerifying driver...")

    try:
        result = verify_driver(
            current_image,
            reference_embedding,
            threshold=0.70
        )

        print("\n--- Driver Verification Results ---")
        print("Verified:", result["verified"])
        print("Similarity:", result["similarity"])
        print("Threshold:", result["threshold"])

    except (ValueError, TypeError) as error:
        print("Verification failed:", error)


if __name__ == "__main__":
    main()
