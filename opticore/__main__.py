"""Run with python -m opticore from the repository root."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .data import DEFAULT_DATA, manifest, read_image
from .inspect import METHODS, calibrate, load_artifact, save_artifact
from .models import PatchReference, RadialReference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("manifest")
    for name in ("fit", "benchmark"):
        sub = commands.add_parser(name)
        sub.add_argument("method", choices=METHODS)
        if name == "fit":
            sub.add_argument("--bank-size", type=int, default=8192)
            sub.add_argument("--review-quantile", type=float, default=0.85)
            sub.add_argument("--reject-quantile", type=float, default=0.97)
            sub.add_argument("--pixel-quantile", type=float, default=0.995)
        else:
            sub.add_argument("--output", type=Path)
            sub.add_argument("--robustness", action="store_true")
    options = parser.parse_args()
    rows = manifest(options.data, options.seed)
    split_id = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    options.artifacts.mkdir(parents=True, exist_ok=True)

    if options.command == "manifest":
        path = options.artifacts / "metal_nut.json"
        path.write_text(json.dumps(rows, indent=2) + "\n")
        print(path)
        return

    if options.method == "patch":
        import torch

        torch.set_num_threads(2)

    path = options.artifacts / f"{options.method}.npz"
    if options.command == "fit":
        if options.bank_size < 1:
            parser.error("--bank-size must be positive")

        def images(split):
            return (read_image(options.data / row["image"]) for row in rows if row["split"] == split)

        model = RadialReference() if options.method == "radial" else PatchReference()
        if options.method == "radial":
            model.fit(images("fit"))
        else:
            model.fit(images("fit"), seed=options.seed, bank_size=options.bank_size)
        thresholds = calibrate(
            model, images("calibration"), options.review_quantile,
            options.reject_quantile, options.pixel_quantile,
        )
        save_artifact(path, options.method, model, thresholds, split_id)
        print(thresholds)
        print(path)
        return

    from .evaluate import benchmark

    model, thresholds = load_artifact(path, expected_split=split_id)
    report = benchmark(model, thresholds, options.data, rows, options.robustness)
    report.update(
        method=options.method, seed=options.seed, manifest_sha256=split_id,
        artifact_bytes=path.stat().st_size,
        fit_images=sum(row["split"] == "fit" for row in rows),
        calibration_images=sum(row["split"] == "calibration" for row in rows),
    )
    if options.method == "patch":
        report["bank_patches"] = len(model.bank)
    result = json.dumps(report, indent=2) + "\n"
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
