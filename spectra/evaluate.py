"""Evaluate the same MVTec AD Bottle split for each independent feature baseline."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from .data import read_bottle
from .io import decode, write_image, write_json, write_table
from .metrics import mask_counts, mask_summary, rank_metrics, timings
from .scoring import Bank, SIZE, extractor, heatmap, image_score, prepare


def read_image(base, row):
    return decode((base / row["id"]).read_bytes())


def truth_mask(base, row):
    if row["mask"] is None:
        return np.zeros(SIZE[::-1], dtype=bool)
    mask = decode((base / row["mask"]).read_bytes(), cv.IMREAD_GRAYSCALE)
    return cv.resize(mask, SIZE, interpolation=cv.INTER_NEAREST) != 0


def inspect_masks(base, rows, out):
    """Export three local annotation overlays for human verification."""
    by_defect = {}
    for row in rows:
        if row["positive"]:
            by_defect.setdefault(row["defect"], row)
    for defect, row in by_defect.items():
        image = prepare(read_image(base, row))
        image[truth_mask(base, row)] = (40, 88, 255)
        write_image(out / f"mask-review-{defect}.png", image)


def evaluate(base, rows, counts, archive, method, weights, out, pilot):
    describe = extractor(method, weights)
    fit = [row for row in rows if row["partition"] == "fit" and not row["positive"]]
    dev = [row for row in rows if row["partition"] == "dev" and not row["positive"]]
    test = [row for row in rows if row["partition"] == "test"]
    if not fit or not dev or not test:
        raise ValueError("Fit, development and test images are required")

    first = prepare(read_image(base, fit[0]))
    t0 = perf_counter()
    first_grid = describe(first)
    first_ms = (perf_counter() - t0) * 1000
    print(f"{method}: one fit feature grid {first_grid.shape}, cold {first_ms:.2f} ms", flush=True)
    if pilot:
        t0 = perf_counter()
        bank = Bank.fit(describe(prepare(read_image(base, row))) for row in fit[:8])
        for row in dev[:8]:
            bank.score(describe(prepare(read_image(base, row))))
        print(f"Pilot: 8 fitting + 8 development examples in {perf_counter()-t0:.3f} s", flush=True)
        return

    t0 = perf_counter()
    bank = Bank.fit(describe(prepare(read_image(base, row))) for row in fit)
    fit_seconds = perf_counter() - t0
    development_maps = np.stack([bank.score(describe(prepare(read_image(base, row)))) for row in dev])
    image_threshold = float(np.quantile([image_score(s) for s in development_maps], .95, method="higher"))
    pixel_threshold = float(np.quantile(development_maps, .999, method="higher"))
    bank.save(out / f"{method}-bank.npz", method, image_threshold, pixel_threshold)

    output_rows, truth, maps = [], [], []
    for row in test:
        image = read_image(base, row)
        start = perf_counter()
        scores = bank.score(describe(prepare(image)))
        score = image_score(scores)
        latency = (perf_counter()-start)*1000
        mask = truth_mask(base, row)
        maps.append(scores)
        truth.append(mask)
        scored = mask_counts(scores > pixel_threshold, mask, np.ones_like(mask, dtype=bool))
        output_rows.append(dict(id=row["id"], defect=row["defect"], positive=row["positive"],
                                image_score=score, alerted=score > image_threshold, latency_ms=latency,
                                positive_pixels=int(mask.sum()), **scored))
    write_table(out / f"{method}-test.csv", output_rows)
    weakest = max(((entry, scores, mask) for entry, scores, mask in zip(output_rows, maps, truth)
                   if not entry["positive"]), key=lambda example: example[0]["image_score"])
    entry, failure_map, mask = weakest
    image = read_image(base, entry)
    write_image(out / f"{method}-top-clean-score.png",
                heatmap(image, failure_map, pixel_threshold))
    write_image(out / f"{method}-top-clean-input.png", prepare(image))
    # Mask interpolation is nearest neighbour, so retain even positives that resize to empty.
    pixel_ap = rank_metrics(np.concatenate([s.ravel() for s in maps]),
                            np.concatenate([m.ravel() for m in truth]), include_auc=False)["ap"]
    image_roc = rank_metrics([r["image_score"] for r in output_rows],
                             [r["positive"] for r in output_rows])["auroc"]

    summary = dict(dataset="MVTec AD Bottle", method=method, archive=archive, counts=counts,
                   image_auroc=image_roc, pixel_ap=pixel_ap, pixel_at_threshold=mask_summary(output_rows),
                   image_threshold=image_threshold, pixel_threshold=pixel_threshold,
                   clean_alerts=sum(r["alerted"] and not r["positive"] for r in output_rows),
                   positive_alerts=sum(r["alerted"] and r["positive"] for r in output_rows),
                   empty_resized_positive_masks=sum(r["positive"] and r["positive_pixels"] == 0
                                                    for r in output_rows),
                   latency=timings([r["latency_ms"] for r in output_rows]), fit_seconds=fit_seconds,
                   references=len(bank.references), channels=first_grid.shape[-1], resolution=list(SIZE),
                   batch_size=1, numpy=np.__version__, opencv=cv.__version__)
    write_json(out / f"{method}-summary.json", summary)
    write_json(out / f"{method}-failure.json", entry)
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("classical", "frozen"), default="classical")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--root", type=Path, default=Path("local"))
    parser.add_argument("--out", type=Path, default=Path("local/bottle"))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    base, rows, counts, archive = read_bottle(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.pilot:
        inspect_masks(base, rows, args.out)
    evaluate(base, rows, counts, archive, args.method, args.weights, args.out, args.pilot)


if __name__ == "__main__":
    main()
