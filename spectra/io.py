"""Shared image and experiment export helpers."""
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def decode(data, mode=cv.IMREAD_COLOR):
    if not data:
        raise ValueError("Image input is empty")
    try:
        image = cv.imdecode(np.frombuffer(data, np.uint8), mode)
    except cv.error as error:
        raise ValueError("Unreadable image") from error
    if image is None:
        raise ValueError("Unreadable image")
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Could not encode {path}")
    path.write_bytes(encoded.tobytes())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
