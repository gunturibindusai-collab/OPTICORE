"""MVTec paths and the fixed normal-only development split."""

from dataclasses import asdict, dataclass
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageOps

SIZE = 192
MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 16_000_000
DEFAULT_DATA = Path("data/raw/metal_nut")


@dataclass(frozen=True)
class Sample:
    image: str
    split: str
    label: str
    mask: str | None = None


def manifest(root: Path, seed: int = 42) -> list[dict]:
    normals = sorted((root / "train/good").glob("*.png"))
    if len(normals) < 5:
        raise ValueError(f"Expected at least five training images in {root / 'train/good'}")
    random.Random(seed).shuffle(normals)
    count = max(1, round(len(normals) * 0.2))
    def relative(path):
        return path.relative_to(root).as_posix()

    rows = [
        Sample(relative(path), "calibration" if index < count else "fit", "good")
        for index, path in enumerate(normals)
    ]
    for path in sorted((root / "test").glob("*/*.png")):
        label = path.parent.name
        mask = root / "ground_truth" / label / f"{path.stem}_mask.png"
        if label != "good" and not mask.is_file():
            raise ValueError(f"Missing annotation for {path}")
        rows.append(Sample(relative(path), "test", label, relative(mask) if label != "good" else None))
    labels = {row.label for row in rows if row.split == "test"}
    if "good" not in labels or len(labels) < 2:
        raise ValueError("The official test split must contain good and defective images")
    return [asdict(row) for row in rows]


def read_image(source) -> np.ndarray:
    if isinstance(source, Path) and source.stat().st_size > MAX_BYTES:
        raise ValueError("Image exceeds the 16 MB limit")
    with Image.open(source) as image:
        if image.format not in ("PNG", "JPEG"):
            raise ValueError("Choose a PNG or JPEG image")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Image exceeds the 16 megapixel limit")
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def frame(rgb: np.ndarray) -> tuple[np.ndarray, tuple[slice, slice]]:
    """Letterbox without changing the aspect ratio; return the unpadded ROI."""
    height, width = rgb.shape[:2]
    scale = SIZE / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_LINEAR)
    y, x = (SIZE - h) // 2, (SIZE - w) // 2
    canvas = cv2.copyMakeBorder(resized, y, SIZE - h - y, x, SIZE - w - x, cv2.BORDER_REPLICATE)
    return canvas, (slice(y, y + h), slice(x, x + w))


def quality_issue(rgb: np.ndarray) -> str | None:
    if min(rgb.shape[:2]) < 64:
        return "Image is too small for inspection"
    gray = cv2.cvtColor(frame(rgb)[0], cv2.COLOR_RGB2GRAY)
    if gray.std() < 8:
        return "Image has too little contrast"
    if cv2.Laplacian(gray, cv2.CV_32F).var() < 8:
        return "Image appears out of focus"
    return None
