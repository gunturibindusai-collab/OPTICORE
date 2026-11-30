# OPTICORE

Metal nut inspection using only good parts as training examples. The app scores
one image at a time, highlights suspicious regions, measures them in pixels and
saves the inspection to SQLite.

The original dataset exploration is in `notebooks/eda.py`. That work identified
different visual signals for scratches, color changes, bent nuts and flipped
nuts. The two methods below test how much of that variation can be caught
without labeled defect examples.

## Run locally

Use Python 3.11 or 3.12. The first command installs the CPU builds of PyTorch
and Torchvision.

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m opticore manifest
python -m opticore fit radial
python -m opticore fit patch
python -m streamlit run app.py
```

The default input directory is `data/raw/metal_nut`. For an external copy of
[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), extract
`metal_nut` and pass `--data /path/to/metal_nut` before the subcommand. The
expected layout is `train/good/`, `test/<label>/` and
`ground_truth/<label>/<image_stem>_mask.png`. The first patch-model run downloads
Torchvision's ImageNet ResNet18 weights. Model artifacts and inspection records
stay under `artifacts/`.

In Streamlit, select a fitted reference, upload a PNG or JPEG, and click
**Run inspection**. The heatmap shows the anomaly score across the frame. The
binary mask uses the frozen pixel threshold, followed by a small morphological
opening. Region boxes and areas are measured after mapping the mask to the
original image. The affected fraction uses the image area excluding letterbox
padding. History shows the last 200 inspections and supports filtering by
decision.

## Methods

- **Radial reference.** Use the largest bright contour to estimate the nut's
  center and approximate scale. For each radial band, learn robust Lab color
  and edge-strength statistics from good parts. Score each pixel by its
  largest scaled deviation. This handles in-plane rotation without matching
  individual corners, at the cost of losing angular structure. It assumes
  a bright nut on a darker fixture.
- **ResNet18 patches.** Extract frozen layer 2 and layer 3 feature maps, average
  each local 3×3 neighborhood, align both grids and concatenate the features.
  Each patch is scored by its Euclidean distance to its nearest normal patch
  in an 8,192-patch bank. Upsampling and smoothing give the heatmap. This
  follows the normal memory bank idea in
  [PatchCore](https://arxiv.org/abs/2106.08265). It uses ResNet18, seeded uniform
  bank sampling and the maximum smoothed map value instead of the original
  configuration's wider backbone, greedy coreset and image-score reweighting.

## Evaluation

```sh
python -m opticore benchmark radial --robustness --output reports/radial.json
python -m opticore benchmark patch --robustness --output reports/patch.json
python -m unittest discover -s tests -v
```

The split reserves 20% of `train/good` for calibration, seeded with 42. Fitting
uses the other 80%. Both methods use the official test split once the artifact
is frozen. Test masks are read only for metric computation. Image AUROC uses
the maximum anomaly score inside the unpadded frame, and pixel metrics use
the 192-pixel working frame so both methods are measured on the same grid.

Review and reject thresholds are the 85th and 97th percentiles of the normal
calibration image scores. The pixel threshold is the 99.5th percentile of
normal calibration pixel scores. The fit command exposes all three quantiles
for calibration experiments. These values are scores on each model's own
scale. Invalid uploads and low-quality images are routed to REVIEW. The
benchmark reports warm CPU latency for scoring, thresholding and quality
checks. It excludes file decoding, visualization and database writes.

Measurements are in pixels. This prototype was tested on the MVTec fixture and
lighting. An inspection station with a different background or camera setup
needs a new normal reference and threshold calibration.

## Metal nut results

The fixed split used 176 good images for reference fitting and 44 for
calibration. The official test set contained 22 good images and 93 defective
images. Both methods used a 192-pixel working frame and ran on x86-64 CPU with
one warm-up image. PyTorch used two threads.

| Metric | Radial reference | ResNet18 patches |
| --- | ---: | ---: |
| Image AUROC | 0.666 | 0.992 |
| Pixel AUROC | 0.680 | 0.979 |
| Pixel average precision | 0.289 | 0.832 |
| Mean defect IoU | 0.095 | 0.477 |
| Mean defect Dice | 0.127 | 0.620 |
| Defects sent to REVIEW or REJECT | 50/93 | 92/93 |
| Good parts rejected | 3/22 | 0/22 |
| Review rate | 11.3% | 7.0% |
| Warm CPU latency, p95 | 19 ms | 121 ms |
| Compressed reference size | 2 KiB | 10.2 MiB |

The radial baseline passed 21 of 23 scratches. Pooling by radius loses the
angular position of a scratch, which can make its local edge response look
ordinary. The patch model passed one discoloration and routed five good images
to REVIEW. Its image AUROC fell to 0.945 with Gaussian blur and 0.964 after a
15° rotation. The two measured methods are the implementations in this repo.

See [radial results](reports/radial.json) and [patch results](reports/patch.json)
for the frozen thresholds, full decision counts, versions and perturbation
results.

MVTec AD is provided by MVTec Software GmbH under CC BY-NC-SA 4.0. See
`data/raw/metal_nut/license.txt` and the official dataset page for terms.
