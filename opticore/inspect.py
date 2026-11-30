"""Calibration, artifact loading and measurements shared by the UI and benchmark."""

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .data import frame, quality_issue
from .models import PatchReference, RadialReference

ARTIFACT_VERSION = 1
METHODS = ("radial", "patch")


@dataclass(frozen=True)
class Thresholds:
    review: float
    reject: float
    pixel: float

    def decision(self, score):
        if score >= self.reject:
            return "REJECT"
        if score >= self.review:
            return "REVIEW"
        return "PASS"


def cropped_map(model, image):
    _, roi = frame(image)
    return model.score_map(image)[roi]


def calibrate(model, images, review_q=0.85, reject_q=0.97, pixel_q=0.995):
    if not 0 < review_q < reject_q < 1 or not 0 < pixel_q < 1:
        raise ValueError("Require 0 < review quantile < reject quantile < 1 and 0 < pixel quantile < 1")
    maps = [cropped_map(model, image) for image in images]
    scores = [heat.max() for heat in maps]
    # Upper-tail normal quantiles are a starting point for operator review.
    review, reject = np.quantile(scores, [review_q, reject_q])
    return Thresholds(float(review), float(reject), float(np.quantile(np.concatenate(
        [heat.ravel() for heat in maps]
    ), pixel_q)))


def save_artifact(path, method, model, thresholds, split_id=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    parameters = ({"bank": model.bank.numpy()} if method == "patch" else
                  {"center": model.center, "spread": model.spread})
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary, version=ARTIFACT_VERSION, method=method, split_id=split_id,
                                **asdict(thresholds), **parameters)
            temporary.flush()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def load_artifact(path: Path, expected_split=None):
    with np.load(path, allow_pickle=False) as artifact:
        if int(artifact["version"]) != ARTIFACT_VERSION:
            raise ValueError(f"Unsupported artifact version in {path}")
        if expected_split is not None and str(artifact["split_id"]) != expected_split:
            raise ValueError("Artifact split differs from the current manifest. Fit it again.")
        method = str(artifact["method"])
        thresholds = Thresholds(**{key: float(artifact[key]) for key in ("review", "reject", "pixel")})
        if method == "radial":
            return RadialReference(artifact["center"], artifact["spread"]), thresholds
        if method == "patch":
            return PatchReference(artifact["bank"]), thresholds
        raise ValueError(f"Unknown method: {method}")


def segment(heat, threshold):
    mask = (heat >= threshold).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))


def measurements(mask):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    regions = [
        {"box": [int(x), int(y), int(w), int(h)], "area_px": int(area)}
        for x, y, w, h, area in stats[1:]
    ]
    return sorted(regions, key=lambda region: region["area_px"], reverse=True)


def inspect(model, thresholds, image):
    heat = cropped_map(model, image)
    score = float(heat.max())
    h, w = image.shape[:2]
    original_heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(segment(heat, thresholds.pixel), (w, h), interpolation=cv2.INTER_NEAREST)
    issue = quality_issue(image)
    decision = thresholds.decision(score)
    reason = {
        "PASS": "Score is below the review threshold",
        "REVIEW": "Score is in the review band",
        "REJECT": "Score reached the reject threshold",
    }[decision]
    return {
        "heat": original_heat, "mask": mask, "score": score,
        "decision": "REVIEW" if issue else decision, "reason": issue or reason,
        "regions": measurements(mask), "affected_fraction": float(mask.mean()),
    }
