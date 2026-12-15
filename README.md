# SPECTRA · Surface inspection under acquisition changes

SPECTRA measures how alignment and exposure correction affect paired surface inspection and compares two normal-only patch baselines on industrial photographs.

## Run it on Windows

From the repository root in PowerShell with Python 3.12:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m spectra.demo
~~~

Open [the local demo](http://127.0.0.1:8765/). In **Paired inspection**, choose a scratch, spot, clean, lowest-IoU, or rejected example. Move the before/after slider, then inspect the detected changes and valid region. To try your own input, upload two equal-size photographs of the same textured flat surface. Compare the red overlay with the white valid region. A rejected alignment leaves the input pair visible for inspection.

[Open the GitHub Pages companion](https://rizverse.github.io/spectra-visual-inspection/) or open [docs/index.html](docs/index.html) directly from the download. Both use generated examples and aggregate results. Live scoring runs through the loopback Python server. Press Ctrl+C to stop it.

## Measured results

| Experiment | Metric | Direct | Alignment only | Alignment + exposure |
|---|---|---:|---:|---:|
| Historical PanelTrace V1, 60 pairs | Pooled pixel F1 | 0.0149 | 0.0585 | 0.9209 |
| Historical PanelTrace V1, 20 clean pairs | False alerts | 20 | 7 | 0 |
| New stress set, 10° rotation | Pooled pixel F1 | 0.0115 | 0.9244 | 0.9225 |
| New stress set, 0.6 gain | Pooled pixel F1 | 0.0054 | 0.0054 | 0.9393 |
| New stress set, noise SD 15 | Pooled pixel F1 | 0.9409 | 0.9404 | 0.9119 |

There were 210 held-out stress trials across 30 generated scenes and seven conditions. All 210 registered. Each condition has 10 clean and 20 defective scenes. The V1 CSV reproduced byte for byte.

| MVTec AD Bottle, official test | Pixel AP | Image AUROC | Pixel F1 at threshold | Clean alarms | Median / p95 CPU |
|---|---:|---:|---:|---:|---:|
| Grayscale patch statistics | 0.3233 | 0.8619 | 0.1758 | 1/20 | 16.7 / 17.7 ms |
| Frozen ResNet-18 nearest neighbors | 0.6860 | 0.9960 | 0.4977 | 1/20 | 271.0 / 327.8 ms |

The Bottle fit set contains 169 normal images, calibration uses 40 normals, and the official test contains 63 defective and 20 normal images. Read the [technical report](REPORT.md) for timing scope, counts, failure cases and provenance.

## Technical walkthrough

- **Paired inspection.** ORB matches and RANSAC estimate a similarity transform. The pipeline rejects weak feature fits and small overlap, then matches intensity percentiles in the valid region. Blurred absolute differences above 36 become candidate changes. Connected components under 16 pixels are discarded.
- **Normal-only scoring.** An independently fitted bank holds 3,042 descriptors sampled from normal training images. The two methods use either local grayscale statistics or frozen ResNet-18 layer 1 and layer 2 features. Scoring searches bounded chunks for the nearest normal patch and upsamples its distance. Each method calibrates its image and pixel alarms on development normals.
- **Failure analysis.** The paired viewer includes the lowest accepted defect IoU from the stress test and a featureless rejection example. The project saves the highest-scoring clean Bottle image for each method under `local/` during evaluation.

Pairs are synthetic, with centered rotations, global exposure changes, additive noise and controlled defects. The real-image benchmark covers one object category and one acquisition setup. Repetitive texture, perspective changes, shadows and small defects can impair localization. Scores and thresholds depend on the acquisition setup. The Bottle development set is small, so false alert rates remain uncertain. The two tasks use different data and evaluation protocols.

## Reproduce the experiments

~~~powershell
# New unit tests
.\.venv\Scripts\python -m unittest discover -s tests -v

# Five historical tests, historical benchmark, byte-level comparison and V1 CLI
.\.venv\Scripts\python -m spectra.reproduce_v1

# Fresh paired CLI inspection and stress benchmark
.\.venv\Scripts\python -m spectra docs/assets/panels/scratch/reference.png docs/assets/panels/scratch/photo.png
.\.venv\Scripts\python -m spectra.stress --demo docs/assets/panels

# Official archive retrieval, mask audit, and classical pilot / evaluation
.\.venv\Scripts\python -m spectra.data ksdd
.\.venv\Scripts\python -m spectra.data bottle
.\.venv\Scripts\python -m spectra.evaluate --method classical --pilot
.\.venv\Scripts\python -m spectra.evaluate --method classical

# Optional frozen baseline
.\.venv\Scripts\python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-frozen.txt
curl.exe -fL --retry 1 -o local/resnet18-f37072fd.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
.\.venv\Scripts\python -m spectra.evaluate --method frozen --weights local/resnet18-f37072fd.pth --pilot
.\.venv\Scripts\python -m spectra.evaluate --method frozen --weights local/resnet18-f37072fd.pth

# Optional synthetic landmark exercise and static data regeneration
.\.venv\Scripts\python -m spectra.phantom
.\.venv\Scripts\python -m spectra.site_data
~~~

For live normal-only scoring, start the app with a fitted bank. The example below requires the local Bottle evaluation. Open **Normal-only scoring** to load the local example or upload a photo.

~~~powershell
.\.venv\Scripts\python -m spectra.demo --bank local/bottle/classical-bank.npz --real-sample local/mvtec/bottle/test/good/006.png
~~~

To use frozen features, pass `--bank local/bottle/frozen-bank.npz --weights local/resnet18-f37072fd.pth`. Archive hashes are checked on retrieval, and frozen inference verifies the checkpoint SHA-256 before loading tensors. Manifests, per-image records, real images, local maps and fitted banks live under `local/`.

## Provenance

The paired code and historical results build on PanelTrace V1. The evaluation uses the Python APIs of OpenCV and NumPy, and the optional frozen baseline uses the TorchVision ResNet-18 model. No project-wide license has been assigned. The [technical report](REPORT.md) lists dataset citations, upstream versions and usage terms.
