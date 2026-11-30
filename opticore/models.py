"""Normal references for the metal nut. All scoring happens in frame coordinates."""

import cv2
import numpy as np

from src.preprocessing.filtering import gaussian_filter

from .data import SIZE, frame


class RadialReference:
    """Compare local color and edge strength with normal pixels at similar radii."""

    def __init__(self, center=None, spread=None):
        self.center = center
        self.spread = spread

    @staticmethod
    def features(rgb):
        image, _ = frame(rgb)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
        gray = lab[:, :, 0]
        smooth = gaussian_filter(gray)
        edge = np.abs(cv2.Laplacian(smooth, cv2.CV_32F))
        # The nut sits on a dark fixture. Use the largest bright contour to
        # estimate the center, including the hole inside the outer contour.
        _, binary = cv2.threshold(gray.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour = max(contours, key=cv2.contourArea)
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
        else:
            cx = cy = radius = SIZE / 2
        y, x = np.ogrid[:SIZE, :SIZE]
        rings = np.minimum((np.hypot(x - cx, y - cy) * 24 / max(radius, 1)).astype(int), 31)
        return np.dstack((lab, edge)), rings

    def fit(self, images):
        buckets = [[] for _ in range(32)]
        for image in images:
            features, rings = self.features(image)
            for index, bucket in enumerate(buckets):
                values = features[rings == index]
                if values.size:
                    bucket.append(values[::4])
        all_features = np.concatenate([np.concatenate(bucket) for bucket in buckets if bucket])
        centers, spreads = [], []
        for bucket in buckets:
            values = np.concatenate(bucket) if bucket else all_features
            low, middle, high = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
            centers.append(middle)
            spreads.append(np.maximum((high - low) / 2, [6, 3, 3, 1]))
        self.center = np.asarray(centers, dtype=np.float32)
        self.spread = np.asarray(spreads, dtype=np.float32)

    def score_map(self, image):
        features, rings = self.features(image)
        distance = np.max(np.abs(features - self.center[rings]) / self.spread[rings], axis=2)
        return gaussian_filter(distance)


class PatchReference:
    """Frozen ResNet18 mid-layer patches with exact nearest-neighbor scoring."""

    def __init__(self, bank=None):
        import torch
        from torchvision.models import ResNet18_Weights, resnet18
        from torchvision.models.feature_extraction import create_feature_extractor

        self.torch = torch
        self.nn = torch.nn.functional
        self.backbone = create_feature_extractor(
            resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval(),
            return_nodes={"layer2": "fine", "layer3": "coarse"},
        ).eval()
        self.bank = None if bank is None else torch.from_numpy(bank)
        self.mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]

    def patches(self, rgb):
        with self.torch.inference_mode():
            image, _ = frame(rgb)
            inputs = self.torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
            maps = self.backbone((inputs - self.mean) / self.std)
            fine = self.nn.avg_pool2d(maps["fine"], 3, stride=1, padding=1, count_include_pad=False)
            coarse = self.nn.avg_pool2d(maps["coarse"], 3, stride=1, padding=1, count_include_pad=False)
            shape = fine.shape[-2:]
            coarse = self.nn.interpolate(coarse, size=shape, mode="bilinear", align_corners=False)
            features = self.torch.cat((fine, coarse), dim=1).flatten(2)[0].T.contiguous()
            return features, shape

    def fit(self, images, seed=42, bank_size=8192):
        patches = self.torch.cat([self.patches(image)[0] for image in images])
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(patches), min(bank_size, len(patches)), replace=False)
        self.bank = patches[indices].contiguous()

    def score_map(self, image):
        features, shape = self.patches(image)
        with self.torch.inference_mode():
            distances = [
                self.torch.cdist(chunk, self.bank).amin(dim=1)
                for chunk in features.split(128)
            ]
            grid = self.torch.cat(distances).reshape(shape).numpy()
        resized = cv2.resize(grid, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        return gaussian_filter(resized, kernel_size=9)
