"""Paired inference using the original PanelTrace detector and controls."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from v1.panel import align, overlay, segment


@dataclass
class Inspection:
    valid: np.ndarray
    corrected: np.ndarray
    masks: dict
    inliers: int


def inspect(reference, photo, threshold=36, evaluation_support=None):
    if (reference is None or photo is None or reference.ndim != 2
            or photo.ndim != 2 or not reference.size or not photo.size
            or reference.dtype != np.uint8 or photo.dtype != np.uint8):
        raise ValueError("Use nonempty 8-bit grayscale images")
    if reference.shape != photo.shape:
        raise ValueError("Use equal image dimensions")
    if not 1 <= threshold <= 255:
        raise ValueError("Threshold must be between 1 and 255")
    warped, valid, inliers = align(reference, photo)
    lo, hi = np.percentile(warped[valid], [5, 95])
    a, b = np.percentile(reference[valid], [5, 95])
    if hi - lo < 5:
        raise ValueError("Low contrast after alignment")
    corrected = np.clip((warped.astype(float) - lo) * (b - a) / (hi - lo) + a,
                        0, 255).astype(np.uint8)

    if evaluation_support is not None:
        valid = valid & evaluation_support
    warped[~valid] = reference[~valid]
    corrected[~valid] = reference[~valid]
    masks = {
        "raw": segment(reference, photo, threshold) & valid,
        "geometry": segment(reference, warped, threshold) & valid,
        "full": segment(reference, corrected, threshold) & valid,
    }
    return Inspection(valid, corrected, masks, inliers)


def render(reference, result):
    return {
        "aligned": result.corrected,
        "valid": result.valid.astype(np.uint8) * 255,
        "mask": result.masks["full"].astype(np.uint8) * 255,
        "overlay": overlay(reference, result.masks["full"]),
    }
