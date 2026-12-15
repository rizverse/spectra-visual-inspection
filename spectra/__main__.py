"""Inspect two new photos and export maps."""
import argparse
from pathlib import Path

import cv2 as cv

from .io import decode, write_image
from .paired import inspect, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--threshold", type=int, default=36)
    parser.add_argument("--out", type=Path, default=Path("local/inspection"))
    args = parser.parse_args()
    cv.setNumThreads(1)
    try:
        reference, photo = (decode(path.read_bytes(), cv.IMREAD_GRAYSCALE)
                            for path in (args.reference, args.photo))
        result = inspect(reference, photo, args.threshold)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for name, image in render(reference, result).items():
        write_image(args.out / (name + ".png"), image)
    print(f"{result.inliers} inliers | overlap {result.valid.mean():.1%} | "
          f"{result.masks['full'].sum()} flagged pixels")


if __name__ == "__main__":
    main()
