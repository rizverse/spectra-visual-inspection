"""Bounded nearest-neighbour patch scoring for unpaired industrial images."""
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

SIZE = (192, 192)
SAMPLE_SEED = 721
PER_IMAGE = 18
BANK_LIMIT = 3072
CHUNK_SIZE = 128
WEIGHT_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHT_HASH = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def prepare(image):
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Use a nonempty color image")
    interpolation = cv.INTER_AREA if min(image.shape[:2]) >= min(SIZE) else cv.INTER_LINEAR
    return cv.resize(image, SIZE, interpolation=interpolation)


def classical(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32) / 255
    smoothed = cv.GaussianBlur(gray, (3, 3), 0)
    gx = cv.Sobel(smoothed, cv.CV_32F, 1, 0, scale=0.25)
    gy = cv.Sobel(smoothed, cv.CV_32F, 0, 1, scale=0.25)
    magnitude, angle = cv.cartToPolar(gx, gy, angleInDegrees=True)
    orientation = ((angle % 180) / 30).astype(np.int32)
    mean = cv.boxFilter(gray, -1, (13, 13))
    variance = cv.boxFilter(gray**2, -1, (13, 13)) - mean**2
    fields = [mean, np.sqrt(np.maximum(variance, 0)), cv.boxFilter(magnitude, -1, (13, 13))]
    fields.extend(cv.boxFilter(magnitude * (orientation == band), -1, (13, 13)) for band in range(6))
    return np.ascontiguousarray(np.stack(fields, axis=-1)[4::8, 4::8])


class Frozen:
    def __init__(self, weights):
        import torch
        from torchvision.models import resnet18

        from .data import checksum

        weights = Path(weights)
        if not weights.is_file() or checksum(weights) != WEIGHT_HASH:
            raise ValueError("Supply the verified TorchVision ResNet-18 IMAGENET1K_V1 checkpoint")
        torch.set_num_threads(2)
        self.torch = torch
        self.model = resnet18()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval().requires_grad_(False)
        self.mean = torch.tensor((0.485, 0.456, 0.406))[None, :, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225))[None, :, None, None]

    def __call__(self, image):
        torch = self.torch
        model = self.model
        with torch.inference_mode():
            rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
            tensor = (tensor - self.mean) / self.std
            stem = model.maxpool(model.relu(model.bn1(model.conv1(tensor))))
            first = model.layer1(stem)
            second = model.layer2(first)
            first = torch.nn.functional.avg_pool2d(first, 2)
            return torch.cat((first, second), dim=1)[0].permute(1, 2, 0).contiguous().numpy()


def extractor(method, weights=None):
    if method == "classical":
        return classical
    if method == "frozen":
        if weights is None:
            raise ValueError("Provide --weights for frozen inference")
        return Frozen(weights)
    raise ValueError(f"Unknown method: {method}")


@dataclass
class Bank:
    mean: np.ndarray
    scale: np.ndarray
    references: np.ndarray

    @classmethod
    def fit(cls, feature_grids):
        rng = np.random.default_rng(SAMPLE_SEED)
        samples = []
        for grid in feature_grids:
            patches = grid.reshape(-1, grid.shape[-1])
            samples.append(patches[rng.choice(len(patches), min(PER_IMAGE, len(patches)), replace=False)])
        if not samples:
            raise ValueError("No defect-free fitting images")
        patches = np.concatenate(samples)
        if len(patches) > BANK_LIMIT:
            patches = patches[rng.choice(len(patches), BANK_LIMIT, replace=False)]
        mean = patches.mean(axis=0)
        scale = patches.std(axis=0).clip(0.001)
        return cls(mean, scale, np.ascontiguousarray((patches-mean)/scale))

    def score(self, features):
        h, w, channels = features.shape
        patches = ((features - self.mean) / self.scale).reshape(-1, channels)
        references = self.references
        norm_bank = np.einsum("ij,ij->i", references, references)
        nearest = np.empty(len(patches), np.float32)
        for start in range(0, len(patches), CHUNK_SIZE):
            query = np.ascontiguousarray(patches[start:start+CHUNK_SIZE])
            norm_query = np.einsum("ij,ij->i", query, query)
            dot = cv.gemm(query, references, 2, None, 0, flags=cv.GEMM_2_T)
            squared = norm_query[:, None] + norm_bank - dot
            best = np.sqrt(squared.min(axis=1).clip(0) / channels)
            nearest[start:start+len(query)] = best
        return cv.resize(nearest.reshape(h, w), SIZE, interpolation=cv.INTER_LINEAR)

    def save(self, path, method, image_threshold, pixel_threshold):
        np.savez_compressed(path, mean=self.mean, scale=self.scale, references=self.references,
                            method=method, image_threshold=image_threshold,
                            pixel_threshold=pixel_threshold)


def load_bank(path):
    with np.load(path, allow_pickle=False) as archive:
        return (Bank(archive["mean"], archive["scale"], archive["references"]),
                str(archive["method"].item()), float(archive["image_threshold"]),
                float(archive["pixel_threshold"]))


def image_score(score_map):
    values = score_map.ravel()
    k = max(1, int(np.ceil(0.01 * values.size)))
    return float(np.partition(values, -k)[-k:].mean())


def heatmap(image, scores, pixel_threshold):
    normalized = np.clip(scores / max(pixel_threshold * 1.5, 1e-6), 0, 1)
    colors = cv.applyColorMap((normalized * 255).astype(np.uint8), cv.COLORMAP_INFERNO)
    return cv.addWeighted(prepare(image), 0.48, colors, 0.52, 0)
