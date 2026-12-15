"""Estimate landmark error on a synthetic asymmetric ellipse phantom."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from .io import write_image, write_json, write_table

SIZE = (256, 224)
CENTER = (128, 112)
LANDMARKS = np.array([[89, 90], [168, 100], [132, 142], [129, 80]], dtype=np.float32)


def phantom():
    image = np.full(SIZE[::-1], 19, np.uint8)
    cv.ellipse(image, CENTER, (89, 70), -20, 0, 360, 145, -1)
    cv.ellipse(image, (133, 114), (68, 53), -20, 0, 360, 110, -1)
    for point, radius, value in zip(LANDMARKS, (11, 7, 15, 4), (210, 90, 180, 230)):
        cv.circle(image, tuple(map(int, point)), radius, value, -1)
    return image


def points(matrix, positions):
    return cv.transform(positions[None], matrix)[0]


def trials(image):
    rows = []
    for angle in (0, 5, 10, 15):
        for seed in range(8):
            shift = (0, 0) if angle == 0 else (5 + seed, -5 + seed)
            known = cv.getRotationMatrix2D(CENTER, angle, 1)
            known[:, 2] += shift
            moving = cv.warpAffine(image, known, SIZE, borderValue=19)
            if angle:
                noise = np.random.default_rng(seed).normal(0, 5, image.shape)
                moving = np.clip(cv.GaussianBlur(moving, (5, 5), 1) + noise, 0, 255).astype(np.uint8)
            observed = points(known, LANDMARKS)
            before = np.linalg.norm(observed - LANDMARKS, axis=1)
            rejection, after, correlation = "", None, None
            try:
                correlation, ref_to_moving = cv.findTransformECC(
                    image, moving, np.eye(2, 3, dtype=np.float32), cv.MOTION_EUCLIDEAN,
                    (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 120, 1e-6),
                )
                if not np.isfinite(correlation) or correlation < .8 or not np.isfinite(ref_to_moving).all():
                    raise ValueError("Weak ECC fit")
                recovered = points(cv.invertAffineTransform(ref_to_moving), observed)
                after = np.linalg.norm(recovered - LANDMARKS, axis=1)
            except (cv.error, ValueError) as error:
                rejection = str(error)
            rows.append(dict(angle=angle, seed=seed, dx=shift[0], dy=shift[1],
                             noise_std=0 if angle == 0 else 5, blur_sigma=0 if angle == 0 else 1,
                             rejected=rejection, correlation=correlation,
                             before=before.tolist(), after=after.tolist() if after is not None else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("local/phantom"))
    args = parser.parse_args()
    cv.setNumThreads(1)
    image = phantom()
    rows = trials(image)
    identity = [row for row in rows if row["angle"] == 0]
    if any(row["rejected"] or max(row["after"]) > .05 for row in identity):
        raise RuntimeError("Identity landmark check failed")
    results = []
    for angle in (0, 5, 10, 15):
        subset = [row for row in rows if row["angle"] == angle]
        accepted = [row for row in subset if not row["rejected"]]
        results.append(dict(angle=angle, n=len(subset), rejected=len(subset)-len(accepted),
                            median_before_px=float(np.median([r["before"] for r in accepted])) if accepted else None,
                            median_after_px=float(np.median([r["after"] for r in accepted])) if accepted else None))
    write_table(args.out / "trials.csv", rows)
    write_json(args.out / "summary.json", results)
    write_image(args.out / "phantom.png", image)
    print(results)


if __name__ == "__main__":
    main()
