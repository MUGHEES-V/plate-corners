"""A simple baseline without training: the classic edge-and-contour plate finder.

Dark marks on a lighter plate are lifted with a black-hat filter, vertical edges are found, closed along the plate's length,
and every blob with a plate-like shape (width 2 to 6 times its height, 0.02 to 4 per cent of the photo) becomes a quad.
The numbers below were set by eye on a handful of tuning pictures and not changed afterwards.
"""
from __future__ import annotations

import cv2
import numpy as np

from platecorners.geometry import order_corners


def find(rgb: np.ndarray, long_side: int = 1280):
    scale = long_side / max(rgb.shape[:2])
    img = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    k = max(5, int(w / 100))
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (3 * k, k)))
    edge = np.abs(cv2.Sobel(dark, cv2.CV_32F, 1, 0, ksize=3))
    edge = cv2.normalize(edge, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    edge = cv2.GaussianBlur(edge, (0, 0), 1.5)
    _, binary = cv2.threshold(edge, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * k, max(3, k // 2))))
    binary = cv2.erode(binary, None, iterations=1)
    binary = cv2.dilate(binary, None, iterations=2)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(c)
        if min(rw, rh) < 4:
            continue
        ratio = max(rw, rh) / min(rw, rh)
        share = rw * rh / (h * w)
        if 2.0 <= ratio <= 6.0 and 0.0002 <= share <= 0.04:
            fill = cv2.contourArea(c) / (rw * rh)
            quad = cv2.boxPoints(((cx, cy), (rw, rh), angle)) / scale
            out.append((float(fill), order_corners(quad)))
    return sorted(out, key=lambda t: -t[0])
