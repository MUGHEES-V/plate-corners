"""From the network's two maps to plates. Plain numpy, so the command line needs no PyTorch.

The network gives, at a quarter of the input size, a centre heat map (0 to 1) and eight offsets per cell: the
four corners, in the fixed order, as (dx, dy) from the cell's centre, in units of OFFSET_SCALE input pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import order_corners, quad_iou

STRIDE = 4
OFFSET_SCALE = 64.0


def decode(heat: np.ndarray, offsets: np.ndarray, threshold: float = 0.05, top: int = 100, nms_iou: float = 0.5):
    """heat (h, w), offsets (8, h, w). Returns [(score, quad (4, 2) in input pixels)] by falling score."""
    if heat.shape != offsets.shape[1:] or offsets.shape[0] != 8:
        raise ValueError(f"maps do not fit: heat {heat.shape}, offsets {offsets.shape}")
    peak = (heat >= cv2.dilate(heat, np.ones((3, 3), np.uint8))) & (heat >= threshold)
    ys, xs = np.nonzero(peak)
    order = np.argsort(-heat[ys, xs], kind="stable")[:top]
    found = []
    for i in order:
        y, x = ys[i], xs[i]
        centre = np.array([(x + 0.5) * STRIDE, (y + 0.5) * STRIDE])
        quad = centre + offsets[:, y, x].reshape(4, 2) * OFFSET_SCALE
        found.append((float(heat[y, x]), quad))
    kept = []
    for score, quad in found:                       # strongest first; a weaker quad on the same plate is dropped
        if all(quad_iou(quad, other) < nms_iou for _, other in kept):
            kept.append((score, quad))
    return kept


def tidy(found, shape=None):
    """Re-order each quad's corners by geometry, so a quad that came out twisted still has the fixed order."""
    out = []
    for score, quad in found:
        q = order_corners(quad)
        if shape is not None:
            q = q.copy()
            q[:, 0] = np.clip(q[:, 0], 0, shape[1] - 1)
            q[:, 1] = np.clip(q[:, 1], 0, shape[0] - 1)
        out.append((score, q))
    return out
