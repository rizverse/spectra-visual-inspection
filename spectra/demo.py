"""Serve the static viewer and run inference on this computer."""
import argparse
import base64
import binascii
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock

import cv2 as cv

from v1.panel import overlay
from .io import decode
from .paired import inspect, render
from .scoring import extractor, heatmap, image_score, load_bank, prepare

DOCS = Path(__file__).resolve().parents[1] / "docs"
MAX_REQUEST = 24 * 1024 * 1024
MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 8_000_000


def data_url(image):
    ok, encoded = cv.imencode(".png", image)
    if not ok:
        raise ValueError("Output image could not be encoded")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def upload(payload, key, mode):
    value = payload.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Missing image: {key}")
    data = base64.b64decode(value, validate=True)
    if len(data) > MAX_UPLOAD:
        raise ValueError("Use images under 8 MiB")
    image = decode(data, mode)
    if image.shape[0] * image.shape[1] > MAX_PIXELS:
        raise ValueError("Use images up to 8 megapixels")
    return image


def paired_response(payload):
    reference = upload(payload, "reference", cv.IMREAD_GRAYSCALE)
    photo = upload(payload, "photo", cv.IMREAD_GRAYSCALE)
    if reference.shape != photo.shape:
        raise ValueError("Use equal image dimensions")
    response = dict(images={"reference": data_url(reference), "photo": data_url(photo)}, rejection=None)
    try:
        result = inspect(reference, photo)
    except ValueError as error:
        response["rejection"] = str(error)
        return response
    pictures = render(reference, result)
    pictures.update(raw=overlay(reference, result.masks["raw"]),
                    geometry=overlay(reference, result.masks["geometry"]))
    response["images"].update({name: data_url(image) for name, image in pictures.items() if name != "mask"})
    response.update(inliers=result.inliers, overlap=float(result.valid.mean()),
                    flagged=int(result.masks["full"].sum()))
    return response


class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, scorer=None, example=None, lock=None, **kwargs):
        self.scorer = scorer
        self.example = example
        self.lock = lock
        super().__init__(*args, directory=str(DOCS), **kwargs)

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def authorized(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return host in (f"127.0.0.1:{port}", f"localhost:{port}") and (
            origin is None or origin == f"http://{host}"
        )

    def send_json(self, data, status=200):
        body = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def list_directory(self, path):
        self.send_error(404)

    def do_HEAD(self):
        if self.authorized():
            super().do_HEAD()
        else:
            self.send_error(403)

    def do_GET(self):
        if not self.authorized():
            self.send_error(403)
        elif self.path == "/api/status":
            self.send_json(dict(live=True, real=self.scorer is not None,
                                example=self.scorer is not None and self.example is not None))
        else:
            super().do_GET()

    def do_POST(self):
        if not self.authorized():
            self.send_error(403)
            return
        if self.path not in ("/api/paired", "/api/score"):
            self.send_json({"error": "Unknown endpoint"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST or self.headers.get_content_type() != "application/json":
                raise ValueError("Use a JSON request within the upload limit")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Use a JSON object")
            with self.lock:
                result = paired_response(payload) if self.path == "/api/paired" else self.score(payload)
        except (ValueError, binascii.Error, cv.error) as error:
            self.send_json({"error": str(error)}, 400)
        else:
            self.send_json(result)

    def score(self, payload):
        if self.scorer is None:
            raise ValueError("Start the local app with a fitted normal bank")
        if payload.get("example") is True and self.example is not None:
            image = self.example
        else:
            image = upload(payload, "image", cv.IMREAD_COLOR)
        bank, method, threshold, pixel_threshold, features = self.scorer
        scores = bank.score(features(prepare(image)))
        score = image_score(scores)
        return dict(method=method, score=score, threshold=threshold, alert=score > threshold,
                    map=data_url(heatmap(image, scores, pixel_threshold)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--real-sample", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    scorer = None
    example = None
    if args.bank:
        bank, method, threshold, pixel_threshold = load_bank(args.bank)
        scorer = bank, method, threshold, pixel_threshold, extractor(method, args.weights)
    if args.real_sample:
        example = decode(args.real_sample.read_bytes())
    handler = partial(DemoHandler, scorer=scorer, example=example, lock=Lock())
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
