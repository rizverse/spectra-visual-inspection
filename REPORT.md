# SPECTRA technical report

## Paired surface inspection

PanelTrace V1 used seeds 100–159 at 480 × 320. The reproduced CSV matched the historical CSV byte for byte. Pooled counts and clean alerts were:

| Method | TP | FP | FN | F1 | IoU | Clean alerts |
|---|---:|---:|---:|---:|---:|---:|
| Direct subtraction | 12,629 | 1,661,344 | 11,251 | 0.0149 | 0.0075 | 20/20 |
| Alignment only | 23,027 | 741,010 | 853 | 0.0585 | 0.0301 | 7/20 |
| Alignment and exposure | 23,804 | 4,015 | 76 | 0.9209 | 0.8533 | 0/20 |

The new stress test reused each scene across all methods and acquisition conditions. Development used seeds 200–211 and evaluation used 300–329 at the same resolution. Rotation used the image center and unit scale. Noise used a shared standard-normal field per seed, scaled by SD in 8-bit intensity levels. Gain was multiplicative, with 8-bit clipping and conversion after transformation. The operating point stayed at threshold 36 and a 16-pixel connected-component minimum. Masks use reference coordinates. Scoring used the intersection of known image support in both coordinate frames and estimated warp support, with 7 × 7 erosion before evaluating the border. Rejected trials retain the reason and raw-control counts in the per-trial CSV. Comparison metrics pool accepted trials only.

| Condition | Direct F1 | Alignment F1 | Full F1 | Clean alerts, direct / alignment / full | Mean excluded | Rejected |
|---|---:|---:|---:|---|---:|---:|
| Identity | 0.9460 | 0.9460 | 0.9391 | 0 / 0 / 0 | 0.0% | 0/30 |
| 5° rotation | 0.0203 | 0.9235 | 0.9211 | 10 / 0 / 0 | 11.7% | 0/30 |
| 10° rotation | 0.0115 | 0.9244 | 0.9225 | 10 / 0 / 0 | 17.7% | 0/30 |
| 0.8 gain | 0.8454 | 0.8454 | 0.9387 | 0 / 0 / 0 | 0.0% | 0/30 |
| 0.6 gain | 0.0054 | 0.0054 | 0.9393 | 10 / 10 / 0 | 0.0% | 0/30 |
| SD 5 noise | 0.9457 | 0.9457 | 0.9358 | 0 / 0 / 0 | 0.2% | 0/30 |
| SD 15 noise | 0.9409 | 0.9404 | 0.9119 | 0 / 0 / 0 | 1.0% | 0/30 |

The full pipeline's worst accepted defect IoU was 0.7477 for seed 313 at noise SD 15, chosen by minimum IoU across all accepted positive trials. Global percentile matching can shift segmentation when noise changes the tails of the intensity distribution. The synthetic constant-photo rejection is a separate negative control. [Stress aggregates](docs/assets/paired-results.json) · [Interactive viewer](docs/index.html)

## Real-image data and splits

The KolektorSDD fine annotation and official split archives were audited. All 399 fine masks matched their source image dimensions. There were 52 positive and 347 negative images across 50 groups. The first official fold, `split.pyb test_split[0]`, contains 18 positives and 117 negatives. Its training portion contains 34 positives and 230 negatives. Every item group contains a positive view. Eight identical image sets cross the official train/test boundary at the byte level. The planned fit criteria require defect-free groups, so the normal-only evaluation used the publisher's MVTec AD Bottle category. [KolektorSDD](https://www.vicos.si/resources/kolektorsdd/) · [MVTec Downloads](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads)

MVTec's 209 normal training images were partitioned by deterministic seed 482 into 169 fit and 40 development images. The official test was used once per method with predefined settings. It has 63 defective images and 20 normals. There are 63 nonempty masks with matching source dimensions, reviewed visually with one overlay per defect type. There are zero overlapping IDs and zero exact decoded image duplicates across the three partitions. Bottle exposes file IDs and no item grouping metadata in the category archive. Near-duplicate or physical-item identity beyond those IDs was unverified.

## Normal-only patch scoring

Both baselines work at 192 × 192 without tiling. On the 24 × 24 feature grid, the classical descriptor uses grayscale mean, local standard deviation, gradient magnitude and six unsigned orientation bins within 13 × 13 windows. The frozen method concatenates average-pooled layer 1 with layer 2 features from ResNet-18 IMAGENET1K_V1, with ImageNet RGB normalization and the full resized frame. Eighteen patches per fitting image were sampled at seed 721. The two banks each contain 3,042 standardized descriptors, with 9 or 192 channels. Means and scales came from the fitting bank. Searches compute nearest root mean squared descriptor distance in chunks of 128 queries, with a 3,072-vector cap on the bank. Pixel maps use bilinear interpolation and labels use nearest-neighbor interpolation. The image score averages the highest 1% of pixel-map values. Image alarms use the development 95th percentile and pixel alarms use the development 99.9th percentile, both with the higher observed quantile rule and a strict greater-than comparison.

| Feature bank | Pixel AP | Image AUROC | Image threshold | Pixel threshold | Clean alerts | Defective alerts |
|---|---:|---:|---:|---:|---:|---:|
| Grayscale | 0.3233 | 0.8619 | 0.3058 | 0.3166 | 1/20 | 45/63 |
| Frozen ResNet-18 | 0.6860 | 0.9960 | 1.1104 | 1.1623 | 1/20 | 61/63 |

| Feature bank | TP | FP | FN | Pooled pixel F1 | IoU |
|---|---:|---:|---:|---:|---:|
| Grayscale | 17,938 | 9,146 | 158,998 | 0.1758 | 0.0964 |
| Frozen ResNet-18 | 64,422 | 17,521 | 112,514 | 0.4977 | 0.3313 |

The frozen baseline improved ranking on this category. At its calibrated pixel threshold it still missed 112,514 annotated pixels. The failure rule selected the highest-scoring clean test image per method. The frozen example scored 1.200 against a 1.110 alarm threshold and shows a localized warm response in the central bottle interior. The heatmap alone cannot establish what produced that response. Both sets of failure images stay in the local evaluation folder.

## CPU timing

Windows and Python 3.12.2 ran on an Intel Core i5-1240P, with 15.7 GiB visible system RAM and Intel Iris Xe. All timings are batch size one. OpenCV used one thread and Torch used two. Measured warm stress runs include feature detection, matching, validation, exposure correction and segmentation. Bottle timings cover 83 test images after fitting and calibration, with the model and bank in memory. Their measured interval includes resizing, features, distance search, interpolation and top-score aggregation. Disk read, mask metrics, output encoding and browser rendering sit outside that interval. Pilot timings include disk decode.

| Task | Samples | Median | p95 |
|---|---:|---:|---:|
| Paired stress pipeline | 210 | 36.3 ms | 40.1 ms |
| Grayscale Bottle | 83 | 16.7 ms | 17.7 ms |
| Frozen Bottle | 83 | 271.0 ms | 327.8 ms |

The eight-fit/eight-development pilots took 0.300 s and 0.524 s for grayscale and frozen features respectively. Full fitting took 3.04 s and 13.82 s. Repeated timings can vary with OS load and package builds.

## Synthetic landmark experiment

An asymmetric digital phantom received known Euclidean transforms, with added blur and Gaussian noise at the three nonidentity settings. The ECC optimizer saw only intensities. Four fixed evaluation points were projected by the known transform and recovered using the inverse of the fitted reference-to-moving transform. This checks implementation and direction in a controlled scene.

| Rotation | Trials | Median before | Median after | Rejected |
|---|---:|---:|---:|---:|
| 0° identity | 8 | 0.000 px | 0.000 px | 0 |
| 5° | 8 | 8.957 px | 0.006 px | 0 |
| 10° | 8 | 10.058 px | 0.007 px | 0 |
| 15° | 8 | 11.612 px | 0.005 px | 0 |

## Scope, software and citations

This combines results in one viewer while keeping detector runs independent. The real evaluation covers one category. It uses no training from scratch, fusion, cloud execution or patient data. The evidence covers controlled synthetic scenes and one industrial benchmark category.

- PanelTrace V1 supplied the paired generator, matching, segmentation, historical tests and CSV. The V1 benchmark gained a package-compatible import, with the original standalone path preserved. The accompanying notes cited the upstream OpenCV example as background. [OpenCV 4.x feature matching example](https://github.com/opencv/opencv/blob/4.x/samples/python/find_obj.py)
- OpenCV 4.14.0 via opencv-python 4.14.0.94 and NumPy 2.5.5 were used. OpenCV's library uses Apache 2.0, the opencv-python packaging scripts use MIT, and NumPy uses BSD-3-Clause. Consult distributed wheel notices for bundled components. [OpenCV license](https://github.com/opencv/opencv/blob/4.14.0/LICENSE) · [Python wheels](https://github.com/opencv/opencv-python) · [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt)
- PyTorch 2.6.0+cpu and TorchVision 0.21.0+cpu use BSD-style software licenses. TorchVision publishes the ResNet-18 IMAGENET1K_V1 checkpoint and asks users to review model- and training-data-specific terms. The project retrieves it locally and excludes model weights and fitted banks from distribution. [PyTorch software license](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE) · [TorchVision software license](https://github.com/pytorch/vision/blob/v0.21.0/LICENSE) · [TorchVision model terms and provenance](https://docs.pytorch.org/vision/stable/models.html)
- Tabernik, Šela, Skvarč and Skočaj, *Segmentation-Based Deep-Learning Approach for Surface-Defect Detection*, Journal of Intelligent Manufacturing. The ViCoS Lab's KolektorSDD is licensed CC BY-NC-SA 4.0. [Paper](https://doi.org/10.1007/s10845-019-01476-x) · [KolektorSDD data](https://www.vicos.si/resources/kolektorsdd/)
- Bergmann, Fauser, Sattlegger and Steger, *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019. MVTec AD is licensed CC BY-NC-SA 4.0. Only aggregate results for Bottle ship. [Paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_Detection_CVPR_2019_paper.pdf) · [MVTec data and terms](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
