"""Blurring the found plates."""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import bbox, height, region

SIGMA_OF_HEIGHT = 0.4          # blur width, as a fraction of the plate's height
MIN_SIGMA = 3.0


def blur_plates(rgb: np.ndarray, quads, grow: float, as_box: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Blur every grown quad (or box) heavily. Returns the new photo and the boolean mask of what was blurred.
    Nothing outside the mask changes."""
    mask = region(quads, rgb.shape, grow, as_box=as_box)
    out = rgb.copy()
    h, w = rgb.shape[:2]
    for q in quads:
        sigma = max(MIN_SIGMA, SIGMA_OF_HEIGHT * height(q))
        pad = int(np.ceil(grow * height(q) + 3 * sigma)) + 3
        x0, y0, x1, y1 = bbox(q)
        a, b = max(0, int(x0) - pad), max(0, int(y0) - pad)
        c, d = min(w, int(x1) + pad + 1), min(h, int(y1) + pad + 1)
        blurred = cv2.GaussianBlur(rgb[b:d, a:c], (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        keep = mask[b:d, a:c, None]
        out[b:d, a:c] = np.where(keep, blurred, out[b:d, a:c])
    return out, mask
