import cv2
import numpy as np


def load_image(path):
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(
            f"Unable to load image: {path}"
        )

    return image
def to_rgb(image):
    return cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

def to_grayscale(image):
    return cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )
def resize_image(image, size=(224, 224)):
    height, width = image.shape[:2]

    interpolation = (
        cv2.INTER_AREA
        if size[0] <= width and size[1] <= height
        else cv2.INTER_LINEAR
    )

    return cv2.resize(
        image,
        size,
        interpolation=interpolation
    )
def normalize_image(image):
    return image.astype(np.float32) / 255.0

