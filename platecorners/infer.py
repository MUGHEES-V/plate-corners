"""Running the exported network (ONNX Runtime, CPU) on a photo, and the shared photo preparation."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .decode import decode, tidy

PAD_VALUE = 0.5
MULTIPLE = 32


def frozen() -> dict:
    return json.loads((Path(__file__).with_name("frozen.json")).read_text(encoding="utf-8"))


def letterbox(rgb: np.ndarray, size: int):
    """Scale so that the longer side is `size` pixels, pad the right and bottom with grey to a multiple of 32.

    Returns the float image (1, 3, h, w) in 0..1 and the scale used."""
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    ph, pw = -(-nh // MULTIPLE) * MULTIPLE, -(-nw // MULTIPLE) * MULTIPLE
    canvas = np.full((ph, pw, 3), PAD_VALUE, np.float32)
    canvas[:nh, :nw] = small.astype(np.float32) / 255.0
    return canvas.transpose(2, 0, 1)[None], scale


class OnnxPlates:
    """The plate network from an ONNX file. `__call__` takes an RGB uint8 photo and returns [(score, quad)] in
    the photo's own pixels."""

    def __init__(self, path, size: int | None = None, threads: int | None = None):
        import onnxruntime as ort
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.size = size or frozen()["size"]

    def maps(self, rgb: np.ndarray, size: int | None = None):
        x, scale = letterbox(rgb, size or self.size)
        heat, offsets = self.session.run(None, {"image": x})
        return heat[0, 0], offsets[0], scale

    def __call__(self, rgb: np.ndarray, size: int | None = None, threshold: float | None = None):
        heat, offsets, scale = self.maps(rgb, size)
        t = frozen()["threshold"] if threshold is None else threshold
        return [(s, q / scale) for s, q in tidy(decode(heat, offsets, t))]
