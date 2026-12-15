"""Download publisher archives and verify complete inventories and data splits."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import pickle
import pickletools
import random
import re
import shutil
import tarfile
from urllib.request import urlopen
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from .io import decode, write_json

SOURCES = {
    "ksdd.zip": "https://data.vicos.si/datasets/KSDD/KolektorSDD.zip",
    "splits.zip": "https://data.vicos.si/datasets/KSDD/KolektorSDD-training-splits.zip",
    "bottle.tar.xz": "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/bottle.tar.xz",
}
HASHES = {
    "bottle.tar.xz": "726512129cb3b1f47d4f6cd7c7fc9170db7fc209132249c788fec06029cb5dc3",
    "ksdd.zip": "65dc621693418585de9c4467d1340ea7958a6181816f0dc2883a1e8b61f9d4dc",
    "splits.zip": "8ec637bf01be6d97254d9885abea9e5f32eda0387ebc356be24ab6bc0c3b0db2",
}
BOTTLE_PATTERN = re.compile(r"bottle/(train|test|ground_truth)/([a-z_]+)/(\d+(?:_mask)?\.png)")
SAFE_SPLIT_OPS = {"APPEND", "GET", "LIST", "MARK", "PUT", "STOP", "STRING", "TUPLE"}


def checksum(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def download(root, name):
    target = root / name
    temp = target.with_suffix(target.suffix + ".part")
    root.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urlopen(SOURCES[name], timeout=30) as response, temp.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if name in HASHES and checksum(temp) != HASHES[name]:
            raise ValueError(f"Publisher archive hash changed: {name}")
        temp.replace(target)
    digest = checksum(target)
    if name in HASHES and digest != HASHES[name]:
        raise ValueError(f"Local archive hash differs from recorded source: {name}")
    return dict(source=SOURCES[name], sha256=digest, bytes=target.stat().st_size)


def ksdd_audit(root):
    metadata = {name: download(root, name) for name in ("ksdd.zip", "splits.zip")}
    with ZipFile(root / "splits.zip") as archive:
        raw = archive.read("split.pyb")
        if len(raw) > 8192 or any(op.name not in SAFE_SPLIT_OPS
                                 for op, _, _ in pickletools.genops(raw)):
            raise ValueError("Unexpected split encoding")
        # Archive hash is pinned and only passive primitive pickle operations are allowed.
        train, test, groups = pickle.loads(raw)
    if set(train[0]) & set(test[0]) or set(train[0]) | set(test[0]) != set(groups):
        raise ValueError("Invalid official split")

    rows, positive_groups = [], set()
    with ZipFile(root / "ksdd.zip") as archive:
        names = archive.namelist()
        images = sorted(name for name in names if name.endswith(".jpg"))
        masks = {name for name in names if name.endswith("_label.bmp")}
        if {name[:-4] + "_label.bmp" for name in images} != masks:
            raise ValueError("Fine masks and images are not one-to-one")
        for name in images:
            group = name.split("/")[0]
            image_bytes = archive.read(name)
            image = decode(image_bytes, cv.IMREAD_GRAYSCALE)
            label = name[:-4] + "_label.bmp"
            mask = decode(archive.read(label), cv.IMREAD_GRAYSCALE)
            if image.shape != mask.shape:
                raise ValueError(f"Invalid mask dimensions: {label}")
            positive = bool(mask.any())
            if positive:
                positive_groups.add(group)
            rows.append(dict(id=name, group=group, mask=label, shape=list(mask.shape),
                             positive=positive, sha256=sha256(image_bytes).hexdigest(),
                             partition="test" if group in test[0] else "official-train"))
    if {row["group"] for row in rows} != set(groups):
        raise ValueError("Kolektor inventory does not match official groups")
    hashes = defaultdict(list)
    for row in rows:
        hashes[row["sha256"]].append(row)
    duplicates = [[row["id"] for row in matches] for matches in hashes.values()
                  if len({row["partition"] for row in matches}) > 1]
    counts = Counter((r["partition"], r["positive"]) for r in rows)
    output = dict(archives=metadata, fold="split.pyb test_split[0] (fold 1)", groups=len(groups),
                  defect_free_groups=len(set(groups)-positive_groups),
                  cross_partition_duplicate_sets=len(duplicates), duplicates=duplicates,
                  counts={p: dict(positive=counts[p, True], negative=counts[p, False])
                          for p in ("official-train", "test")}, omissions=[], rows=rows)
    write_json(root / "ksdd-manifest.json", output)
    return {key: value for key, value in output.items() if key != "rows"}


def verify_disjoint(rows):
    by_group, by_hash = {}, {}
    for row in rows:
        for key, partitions in (("group", by_group), ("sha256", by_hash)):
            value, partition = row[key], row["partition"]
            if partitions.setdefault(value, partition) != partition:
                raise ValueError(f"Split leakage by {key}: {value}")


def read_bottle(root):
    metadata = download(root, "bottle.tar.xz")
    dataset = root / "mvtec"
    marker = dataset / "archive-sha256.txt"
    if not marker.exists() or marker.read_text().strip() != metadata["sha256"]:
        seen = set()
        with tarfile.open(root / "bottle.tar.xz", mode="r|xz") as archive:
            for item in archive:
                name = item.name.removeprefix("./")
                if not BOTTLE_PATTERN.fullmatch(name):
                    continue
                if not item.isfile() or item.size > 10_000_000 or name in seen:
                    raise ValueError(f"Unexpected Bottle archive entry: {name}")
                seen.add(name)
                path = dataset / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.extractfile(item).read())
        marker.write_text(metadata["sha256"] + "\n")
    base = dataset / "bottle"
    train = sorted(base.glob("train/good/*.png"))
    test = sorted(base.glob("test/*/*.png"))
    if len(train) != 209 or len(test) != 83:
        raise ValueError("Unexpected Bottle inventory")
    development = set(random.Random(482).sample(train, 40))
    rows, expected_masks = [], set()
    for path in train + test:
        source, defect, _ = path.relative_to(base).parts
        partition = "test" if source == "test" else "dev" if path in development else "fit"
        positive = defect != "good"
        payload = path.read_bytes()
        image = decode(payload)
        label = base / "ground_truth" / defect / (path.stem + "_mask.png") if positive else None
        if label:
            expected_masks.add(label)
            mask = decode(label.read_bytes(), cv.IMREAD_GRAYSCALE)
            if mask.shape != image.shape[:2] or not mask.any():
                raise ValueError(f"Invalid mask: {label.name}")
        rows.append(dict(id=path.relative_to(base).as_posix(), group=path.relative_to(base).as_posix(),
                         sha256=sha256(image.tobytes()).hexdigest(), partition=partition,
                         source_sha256=sha256(payload).hexdigest(), defect=defect, positive=positive,
                         shape=list(image.shape[:2]), mask=label.relative_to(base).as_posix() if label else None,
                         mask_shape=list(mask.shape) if label else None))
    if expected_masks != set(base.glob("ground_truth/*/*.png")) or len(expected_masks) != 63:
        raise ValueError("Mask inventory does not match Bottle positives")
    verify_disjoint(rows)
    counts = {p: dict(positive=sum(r["partition"] == p and r["positive"] for r in rows),
                      negative=sum(r["partition"] == p and not r["positive"] for r in rows))
              for p in ("fit", "dev", "test")}
    write_json(root / "bottle-manifest.json",
               dict(archive=metadata, counts=counts, dev_seed=482, rows=rows, omissions=[]))
    return base, rows, counts, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("ksdd", "bottle"))
    parser.add_argument("--root", type=Path, default=Path("local"))
    args = parser.parse_args()
    print(ksdd_audit(args.root) if args.dataset == "ksdd" else read_bottle(args.root)[2])


if __name__ == "__main__":
    main()
