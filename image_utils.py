
import cv2
import numpy as np


def validate_image(image):

    if image is None:
        return False, "Image is empty."

    if not isinstance(image, np.ndarray):
        return False, "Image must be a NumPy array."

    if image.size == 0:
        return False, "Image contains no data."

    if image.dtype != np.uint8:
        return False, "Image must have uint8 data type."

    if len(image.shape) != 3:
        return False, "Image must have 3 dimensions."

    height, width, channels = image.shape

    if channels != 3:
        return False, "Image must have 3 color channels."

    if width <= 0 or height <= 0:
        return False, "Invalid image dimensions."

    return True, "Image is valid."


def load_image(image_path):

    image = cv2.imread(image_path)

    is_valid, message = validate_image(image)

    if not is_valid:
        raise ValueError(message)

    return image
