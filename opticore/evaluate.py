"""Evaluate frozen artifacts against the official MVTec test split."""

from collections import Counter
from dataclasses import asdict
import platform
from importlib.metadata import version
from time import perf_counter

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import SIZE, quality_issue, read_image
from .inspect import cropped_map, segment


def perturbations():
    rotation = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), 15, 1)

    def rotate(image):
        h, w = image.shape[:2]
        matrix = rotation.copy()
        matrix[:, 2] = np.asarray([w / 2, h / 2]) - matrix[:, :2] @ [w / 2, h / 2]
        return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    return {
        "brightness_75_percent": lambda img: (img * 0.75).astype(np.uint8),
        "blur_sigma_4": lambda img: cv2.GaussianBlur(img, (0, 0), 4),
        "rotation_15_degrees": rotate,
    }


def benchmark(model, thresholds, root, rows, robustness=False):
    test = [row for row in rows if row["split"] == "test"]
    cropped_map(model, read_image(root / test[0]["image"]))
    labels, scores, latency, iou, dice = [], [], [], [], []
    pixel_scores, pixel_labels = [], []
    decisions = Counter()
    by_defect = {}
    transforms = perturbations() if robustness else {}
    stressed_scores = {name: [] for name in transforms}
    for row in test:
        image = read_image(root / row["image"])
        start = perf_counter()
        heat = cropped_map(model, image)
        score = float(heat.max())
        predicted = segment(heat, thresholds.pixel).astype(bool)
        decision = "REVIEW" if quality_issue(image) else thresholds.decision(score)
        latency.append((perf_counter() - start) * 1000)

        defective = row["label"] != "good"
        labels.append(defective)
        scores.append(score)
        decisions[("defect" if defective else "good", decision)] += 1
        by_defect.setdefault(row["label"], Counter())[decision] += 1
        actual = np.zeros(heat.shape, dtype=bool)
        if defective:
            mask = read_image(root / row["mask"])[:, :, 0]
            if mask.shape != image.shape[:2]:
                raise ValueError(f"Dimensions differ for {row['image']} and its annotation")
            actual = cv2.resize(mask, heat.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            intersection = (predicted & actual).sum()
            iou.append(intersection / max(1, (predicted | actual).sum()))
            dice.append(2 * intersection / max(1, predicted.sum() + actual.sum()))
        pixel_labels.append(actual.ravel())
        pixel_scores.append(heat.ravel())
        for name, transform in transforms.items():
            stressed_scores[name].append(float(cropped_map(model, transform(image)).max()))

    pixels, maps = np.concatenate(pixel_labels), np.concatenate(pixel_scores)
    return {
        "test_images": len(test),
        "thresholds": asdict(thresholds),
        "image_auroc": roc_auc_score(labels, scores),
        "pixel_auroc": roc_auc_score(pixels, maps),
        "pixel_average_precision": average_precision_score(pixels, maps),
        "mean_defect_iou": float(np.mean(iou)),
        "mean_defect_dice": float(np.mean(dice)),
        "decisions": {
            label: {state: decisions[(label, state)] for state in ("PASS", "REVIEW", "REJECT")}
            for label in ("good", "defect")
        },
        "decisions_by_defect": by_defect,
        "defect_flagged_recall": 1 - decisions[("defect", "PASS")] / sum(labels),
        "normal_false_reject_rate": decisions[("good", "REJECT")] / (len(test) - sum(labels)),
        "review_rate": sum(decisions[(label, "REVIEW")] for label in ("good", "defect")) / len(test),
        "latency_ms": {"p50": float(np.median(latency)), "p95": float(np.quantile(latency, 0.95))},
        "frame_size": SIZE,
        "device": f"CPU ({platform.machine()})",
        "versions": {
            name: version(name)
            for name in ("numpy", "opencv-python-headless", "scikit-learn", "torch", "torchvision")
        },
        "robustness_image_auroc": {
            name: roc_auc_score(labels, values) for name, values in stressed_scores.items()
        },
    }
