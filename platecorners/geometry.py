"""Quads: the fixed corner order, areas, overlap, and the region a quad (or its box) blurs.

Corner order, everywhere in this package: top-left, top-right, bottom-right, bottom-left, as the plate is read
(upright text). Points are (x, y) in pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

ORDER = ("top-left", "top-right", "bottom-right", "bottom-left")


def order_corners(points) -> np.ndarray:
    """Put four points in the fixed order, going round clockwise as seen on the picture.

    The start is the corner at the left end of the top edge: of the two longer edges, the one that runs further
    to the right is the top edge. Unlike "the two with the smaller y are the top", this holds when a long plate is
    tilted by more than its own height allows."""
    p = np.asarray(points, dtype=np.float64).reshape(4, 2)
    c = p.mean(0)
    q = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]), kind="stable")]
    edges = np.roll(q, -1, axis=0) - q
    length = np.linalg.norm(edges, axis=1)
    k = max(np.argsort(-length, kind="stable")[:2], key=lambda i: edges[i][0] / max(length[i], 1e-12))
    return np.roll(q, -int(k), axis=0)


def area(quad) -> float:
    q = np.asarray(quad, dtype=np.float64)
    x, y = q[:, 0], q[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2


def width(quad) -> float:
    """Mean length of the top and bottom edges."""
    q = np.asarray(quad, dtype=np.float64)
    return float((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2)


def height(quad) -> float:
    """Mean length of the left and right edges."""
    q = np.asarray(quad, dtype=np.float64)
    return float((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)


def bbox(quad) -> tuple[float, float, float, float]:
    q = np.asarray(quad, dtype=np.float64)
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def box_quad(box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def quad_iou(a, b) -> float:
    """Intersection over union of two quads, taken as their convex hulls."""
    ha = cv2.convexHull(np.asarray(a, dtype=np.float32).reshape(4, 2))
    hb = cv2.convexHull(np.asarray(b, dtype=np.float32).reshape(4, 2))
    aa, ab = cv2.contourArea(ha), cv2.contourArea(hb)
    if aa <= 1e-9 or ab <= 1e-9:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(ha, hb)
    return float(inter / (aa + ab - inter)) if inter > 0 else 0.0


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


SHIFT = 4


def _fill(mask: np.ndarray, quad, ox: int = 0, oy: int = 0) -> None:
    pts = np.round((np.asarray(quad, dtype=np.float64) - [ox, oy]) * (1 << SHIFT)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1, lineType=cv2.LINE_8, shift=SHIFT)


def grow_radius(quad, fraction: float) -> float:
    """The growth in pixels for a quad: a fraction of its height, so that it follows the plate's size."""
    return fraction * height(quad)


def region(quads, shape, fraction: float = 0.0, as_box: bool = False, extra_px: float = 0.0) -> np.ndarray:
    """Boolean mask (h, w) of what is blurred.

    A quad is filled and then grown by a round margin of `fraction * its height` (plus `extra_px`). With
    `as_box`, its axis-aligned bounding box is used instead and grown by the same margin on each side.
    """
    h, w = shape[:2]
    out = np.zeros((h, w), np.uint8)
    for q in quads:
        q = np.asarray(q, dtype=np.float64)
        r = grow_radius(q, fraction) + extra_px
        x0, y0, x1, y1 = bbox(q)
        pad = int(np.ceil(r)) + 2
        ox, oy = max(0, int(np.floor(x0)) - pad), max(0, int(np.floor(y0)) - pad)
        ex, ey = min(w, int(np.ceil(x1)) + pad + 1), min(h, int(np.ceil(y1)) + pad + 1)
        if ex <= ox or ey <= oy:
            continue
        local = np.zeros((ey - oy, ex - ox), np.uint8)
        _fill(local, q, ox, oy)
        if as_box:                                     # the box round the filled quad, grown by a square margin
            ys, xs = np.nonzero(local)
            if len(ys) == 0:
                continue
            k = int(round(r))
            local[:] = 0
            local[max(0, ys.min() - k):ys.max() + k + 1, max(0, xs.min() - k):xs.max() + k + 1] = 1
        else:
            if r >= 0.5:
                k = int(round(r))
                local = cv2.dilate(local, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        out[oy:ey, ox:ex] |= local
    return out.astype(bool)


def covered(truth_quad, blurred: np.ndarray) -> bool:
    """True when every pixel of the true plate is inside the blurred region."""
    h, w = blurred.shape
    x0, y0, x1, y1 = bbox(truth_quad)
    ox, oy = max(0, int(np.floor(x0)) - 1), max(0, int(np.floor(y0)) - 1)
    ex, ey = min(w, int(np.ceil(x1)) + 2), min(h, int(np.ceil(y1)) + 2)
    if ex <= ox or ey <= oy:
        return False
    local = np.zeros((ey - oy, ex - ox), np.uint8)
    _fill(local, truth_quad, ox, oy)
    return not bool((local.astype(bool) & ~blurred[oy:ey, ox:ex]).any())
