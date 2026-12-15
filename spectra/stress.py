"""Generate controlled acquisition changes over separate development and test seeds."""
import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from v1.benchmark import scene
from v1.panel import overlay, segment
from .io import write_image, write_json, write_table
from .metrics import mask_counts, mask_summary, timings
from .paired import inspect, render

METHODS = ("raw", "geometry", "full")
CONDITIONS = (
    ("identity", 0, 1.0, 0),
    ("rotation 5°", 5, 1.0, 0),
    ("rotation 10°", 10, 1.0, 0),
    ("gain 0.8", 0, 0.8, 0),
    ("gain 0.6", 0, 0.6, 0),
    ("noise 5", 0, 1.0, 5),
    ("noise 15", 0, 1.0, 15),
)


def transform(reference, truth, seed, angle, gain, sigma):
    height, width = reference.shape
    image = reference.copy()
    image[truth] = 29
    matrix = cv.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    size = (width, height)
    image = cv.warpAffine(image, matrix, size, borderMode=cv.BORDER_REFLECT)
    noise = np.random.default_rng(seed + 10000).standard_normal(reference.shape)
    photo = np.clip(image * gain + sigma * noise, 0, 255).astype(np.uint8)

    support = np.full(reference.shape, 255, np.uint8)
    observed = cv.warpAffine(support, matrix, size)
    back = cv.warpAffine(observed, cv.invertAffineTransform(matrix), size)
    observed = cv.erode(observed, np.ones((7, 7), np.uint8))
    back = cv.erode(back, np.ones((7, 7), np.uint8))
    common = (observed == 255) & (back == 255)
    return photo, common, matrix


def trials(seeds, partition):
    rows = []
    for seed in seeds:
        reference, _, truth, kind = scene(seed)
        for condition, angle, gain, noise in CONDITIONS:
            photo, common, matrix = transform(reference, truth, seed, angle, gain, noise)
            row = dict(partition=partition, seed=seed, kind=kind, condition=condition,
                       rotation=angle, gain=gain, noise_std=noise,
                       affine=matrix.tolist(), excluded_fraction=1 - float(common.mean()),
                       inliers=None, rejected="", latency_ms=None)
            start = perf_counter()
            try:
                result = inspect(reference, photo, evaluation_support=common)
            except ValueError as error:
                row.update(rejected=str(error), latency_ms=(perf_counter()-start)*1000)
                raw = mask_counts(segment(reference, photo), truth, common)
                row.update({f"raw_if_rejected_{key}": value for key, value in raw.items()})
            else:
                row.update(inliers=result.inliers, excluded_fraction=1-float(result.valid.mean()),
                           latency_ms=(perf_counter()-start)*1000)
            if row["rejected"]:
                for method in METHODS:
                    row.update({f"{method}_{key}": None for key in ("tp", "fp", "fn")})
            else:
                for method in METHODS:
                    counts = mask_counts(result.masks[method], truth, result.valid)
                    row.update({f"{method}_{key}": value for key, value in counts.items()})
                row.update({f"raw_if_rejected_{key}": None for key in ("tp", "fp", "fn")})
            rows.append(row)
    return rows


def summarize(rows):
    aggregates = []
    for condition, _, _, _ in CONDITIONS:
        subset = [row for row in rows if row["condition"] == condition]
        accepted = [row for row in subset if not row["rejected"]]
        clean = [row for row in accepted if row["kind"] == "clean"]
        methods = {}
        for method in METHODS:
            counts = [{key: row[f"{method}_{key}"] for key in ("tp", "fp", "fn")}
                      for row in accepted]
            methods[method] = dict(**mask_summary(counts), clean_accepted=len(clean),
                                   clean_alerts=sum(row[f"{method}_fp"] > 0 for row in clean))
        aggregates.append(dict(condition=condition, n=len(subset), rejected=len(subset)-len(accepted),
                               mean_excluded=float(np.mean([r["excluded_fraction"] for r in subset])),
                               methods=methods))
    return aggregates


def examples(rows, output):
    positive = [row for row in rows if row["kind"] != "clean" and not row["rejected"]]
    def iou(row):
        return row["full_tp"] / (row["full_tp"] + row["full_fp"] + row["full_fn"])

    weakest = min(positive, key=iou)
    cases = [(301, "scratch", None), (302, "spot", None), (300, "clean", None),
             (weakest["seed"], "lowest-iou", weakest), (300, "rejected", None)]
    catalog = []
    for seed, label, row in cases:
        ref, photo, truth, _ = scene(seed)
        common = None
        if row:
            photo, common, _ = transform(
                ref, truth, seed, row["rotation"], row["gain"], row["noise_std"]
            )
        if label == "rejected":
            photo[:] = 127
        images = dict(reference=ref, photo=photo, truth=overlay(ref, truth))
        metadata = dict(id=label, seed=seed, rejection=None)
        if row:
            metadata.update(condition=row["condition"], evaluation_iou=iou(row))
        try:
            result = inspect(ref, photo, evaluation_support=common)
        except ValueError as error:
            metadata["rejection"] = str(error)
        else:
            images.update(render(ref, result))
            images.update(raw=overlay(ref, result.masks["raw"]),
                          geometry=overlay(ref, result.masks["geometry"]))
            metadata.update(inliers=result.inliers, overlap=float(result.valid.mean()),
                            flagged=int(result.masks["full"].sum()))
        for key, image in images.items():
            write_image(output / label / f"{key}.png", image)
        catalog.append(metadata)
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("local/stress"))
    parser.add_argument("--demo", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    reference, photo, _, _ = scene(200)
    inspect(reference, photo)
    development = trials(range(200, 212), "development")
    evaluation = trials(range(300, 330), "evaluation")
    write_table(args.out / "trials.csv", development + evaluation)
    summary = dict(development=summarize(development), evaluation=summarize(evaluation),
                   latency=timings([row["latency_ms"] for row in evaluation]),
                   config=dict(threshold=36, batch_size=1, development_seeds=[200, 211],
                               evaluation_seeds=[300, 329], width=480, height=320,
                               numpy=np.__version__, opencv=cv.__version__))
    if args.demo:
        summary["examples"] = examples(evaluation, args.demo)
        write_json(args.demo.parent / "paired-results.json", summary)
    write_json(args.out / "summary.json", summary)
    print(args.out / "summary.json")


if __name__ == "__main__":
    main()
