from pathlib import Path

DATASET = (
    Path(__file__).resolve().parents[1]
    / "data" / "raw" / "metal_nut"
)

train_dir = DATASET / "train"
test_dir = DATASET / "test"

print("Training Dataset:")

for folder in sorted(train_dir.iterdir()):
    if folder.is_dir():
        count = len(list(folder.glob("*.png")))
        print(folder.name, ":", count)

print("\nTesting Dataset:")

for folder in sorted(test_dir.iterdir()):
    if folder.is_dir():
        count = len(list(folder.glob("*.png")))
        print(folder.name, ":", count)


import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = next(
    (train_dir / "good").glob("*.png")
)

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Unable to load image")

print("\nImage Information:")
print("Shape:", image.shape)
print("Data type:", image.dtype)
print("Minimum pixel value:", image.min())
print("Maximum pixel value:", image.max())
print("Mean pixel value:", image.mean())

rgb_image = cv2.cvtColor(
    image, cv2.COLOR_BGR2RGB
)

plt.imshow(rgb_image)
plt.title("Normal Metal Nut")
plt.axis("off")
plt.show()


categories = [
    "good", "bent", "color",
    "flip", "scratch"
]

fig, axes = plt.subplots(
    1, 5, figsize=(15, 4)
)

for ax, category in zip(axes, categories):

    path = next(
        (test_dir / category).glob("*.png")
    )

    img = cv2.imread(str(path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    ax.imshow(img)
    ax.set_title(category.upper())
    ax.axis("off")

plt.tight_layout()
plt.show()


r, g, b = cv2.split(rgb_image)

gray = cv2.cvtColor(
    image, cv2.COLOR_BGR2GRAY
)

fig, axes = plt.subplots(
    1, 5, figsize=(15, 4)
)

images = [rgb_image, r, g, b, gray]
titles = ["Original", "Red", "Green",
          "Blue", "Grayscale"]

for ax, img, title in zip(
    axes, images, titles
):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))

plt.hist(
    gray.ravel(),
    bins=256,
    range=(0, 256)
)

plt.title("Grayscale Intensity Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.show()

defect_path = next(
    (test_dir / "scratch").glob("*.png")
)

mask_path = (
    DATASET / "ground_truth" / "scratch"
    / f"{defect_path.stem}_mask.png"
)

defect = cv2.imread(str(defect_path))
defect = cv2.cvtColor(defect, cv2.COLOR_BGR2RGB)

mask = cv2.imread(
    str(mask_path), cv2.IMREAD_GRAYSCALE
)

if mask is None:
    raise ValueError("Unable to load mask")

overlay = defect.copy()
overlay[mask > 0] = [255, 0, 0]

overlay = cv2.addWeighted(
    defect, 0.6, overlay, 0.4, 0
)

fig, axes = plt.subplots(
    1, 3, figsize=(12, 4)
)

axes[0].imshow(defect)
axes[0].set_title("Defective Image")

axes[1].imshow(mask, cmap="gray")
axes[1].set_title("Ground Truth Mask")

axes[2].imshow(overlay)
axes[2].set_title("Defect Overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()


# EDA Conclusions:
# The dataset contains only defect-free training images, making anomaly
# detection using PatchCore a suitable approach. Different defects require
# different analysis techniques: shape analysis for bent nuts, color analysis
# for discoloration, edge and texture analysis for scratches, and structural
# analysis for flipped nuts. RGB information must be preserved, while grayscale
# images can be used for classical image processing. Lighting, contrast and
# image resolution may affect detection accuracy, so preprocessing techniques
# must be evaluated carefully. Ground truth masks serve as reference annotations
# for evaluating defect localization using IoU, Dice score and pixel-level
# metrics, and must not be used for PatchCore training or threshold tuning.