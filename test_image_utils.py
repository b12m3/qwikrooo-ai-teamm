
from image_utils import load_image, validate_image

image_path = "registered_faces/DR001/reference.jpg"

image = load_image(image_path)

is_valid, message = validate_image(image)

print("Validation:", message)
print("Image shape:", image.shape)
print("Image dtype:", image.dtype)
