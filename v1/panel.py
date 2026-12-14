import argparse
from pathlib import Path
import cv2 as cv
import numpy as np


def align(ref, photo):
    """Estimate a similarity transform from the inspection image to the reference."""
    orb = cv.ORB_create(nfeatures=1600, fastThreshold=10)
    a, da = orb.detectAndCompute(photo, None)
    b, db = orb.detectAndCompute(ref, None)
    if da is None or db is None or len(db) < 2:
        raise ValueError("Too little texture for alignment")
    pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p for p, q in pairs if p.distance < .76*q.distance]
    if len(good) < 12:
        raise ValueError("Too few reliable matches")
    src = np.float32([a[p.queryIdx].pt for p in good])
    dst = np.float32([b[p.trainIdx].pt for p in good])
    matrix, ok = cv.estimateAffinePartial2D(src, dst, method=cv.RANSAC,
                                            ransacReprojThreshold=2)
    if matrix is None or ok.sum() < 10 or ok.mean() < .4:
        raise ValueError("Inconsistent feature geometry")
    size = ref.shape[::-1]
    warped = cv.warpAffine(photo, matrix, size)
    support = cv.warpAffine(np.full_like(photo, 255), matrix, size)
    valid = cv.erode(support, np.ones((7, 7), np.uint8)) == 255
    if valid.mean() < .75:
        raise ValueError("Insufficient overlap")
    return warped, valid, int(ok.sum())


def segment(ref, photo, threshold=36):
    diff = cv.absdiff(cv.GaussianBlur(ref, (3,3), 0), cv.GaussianBlur(photo, (3,3), 0))
    binary = (diff > threshold).astype('uint8')
    count, labels, stats, _ = cv.connectedComponentsWithStats(binary)
    keep = stats[:, cv.CC_STAT_AREA] >= 16
    keep[0] = False
    return keep[labels]


def inspect(ref, photo, threshold=36):
    if ref.shape != photo.shape:
        raise ValueError("Use equal image dimensions")
    warped, valid, inliers = align(ref, photo)
    # Estimate global exposure from robust intensity percentiles.
    lo, hi = np.percentile(warped[valid], [5,95])
    a, b = np.percentile(ref[valid], [5,95])
    if hi-lo < 5:
        raise ValueError("Low contrast after alignment")
    corrected = np.clip((warped.astype(float)-lo)*(b-a)/(hi-lo)+a, 0, 255).astype('uint8')
    corrected[~valid] = ref[~valid]
    return segment(ref, corrected, threshold) & valid, corrected, valid, inliers


def overlay(ref, mask):
    rgb = cv.cvtColor(ref, cv.COLOR_GRAY2BGR)
    rgb[mask] = (60, 85, 255)
    return rgb


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compare two photos of one flat panel")
    parser.add_argument('reference')
    parser.add_argument('photo')
    parser.add_argument('--threshold', type=int, default=36, choices=range(1,256), metavar='1-255')
    parser.add_argument('--out', type=Path, default=Path('inspection'))
    args = parser.parse_args()
    images = [cv.imread(p, 0) for p in (args.reference, args.photo)]
    if any(x is None for x in images):
        parser.error("Unreadable input file")
    try:
        mask, corrected, valid, n = inspect(*images, args.threshold)
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, im in [('mask',mask.astype('uint8')*255), ('aligned',corrected),
                     ('overlay',overlay(images[0],mask)), ('valid',valid.astype('uint8')*255)]:
        if not cv.imwrite(str(args.out/(name+'.png')), im):
            raise OSError(name)
    print(f'{n} inliers | overlap {valid.mean():.1%} | {mask.sum()} flagged pixels')
