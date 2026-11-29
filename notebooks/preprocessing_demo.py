from pathlib import Path
import matplotlib.pyplot as plt

from src.preprocessing.basic import (
    load_image,
    to_rgb,
    to_grayscale,
    resize_image,
    normalize_image
)

DATASET = (
    Path(__file__).resolve().parents[1]
    / "data" / "raw" / "metal_nut"
)

path = next(
    (DATASET / "test" / "scratch").glob("*.png")
)

image = load_image(path)

rgb = to_rgb(image)
gray = to_grayscale(image)
resized = resize_image(rgb)
normalized = normalize_image(resized)

print("Original shape:", image.shape)
print("Grayscale shape:", gray.shape)
print("Resized shape:", resized.shape)
print("Normalized minimum:", normalized.min())
print("Normalized maximum:", normalized.max())

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

images = [rgb, gray, resized, normalized]

titles = [
    "Original",
    "Grayscale",
    "Resized",
    "Normalized"
]

for ax, img, title in zip(axes, images, titles):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()

from src.preprocessing.filtering import (
    gaussian_filter,
    median_filter,
    bilateral_filter
)

gaussian = gaussian_filter(gray)
median = median_filter(gray)
bilateral = bilateral_filter(gray)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

images = [
    gray,
    gaussian,
    median,
    bilateral
]

titles = [
    "Original",
    "Gaussian",
    "Median",
    "Bilateral"
]

for ax, img, title in zip(axes, images, titles):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()