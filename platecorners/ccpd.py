"""CCPD file names: the plate's four corners are in the name.

A name has seven fields joined by "-": area, tilt, box, four corners, plate characters, brightness, blur. The corners
are written "x&y_x&y_x&y_x&y" and start at the bottom right, going on to the bottom left, top left and top right.
This module turns them into the fixed order (top-left, top-right, bottom-right, bottom-left).
"""
from __future__ import annotations

import numpy as np

from .geometry import order_corners


def parse_name(name: str):
    """Returns (quad (4, 2) in the fixed order, plate key). The key is the tuple of character indices: it is only
    used to find the same plate twice, and is never written to a result file."""
    stem = name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if stem.lower().endswith(".jpg"):
        stem = stem[:-4]
    fields = stem.split("-")
    if len(fields) != 7:
        raise ValueError(f"not a CCPD name: {len(fields)} fields")
    points = [tuple(float(v) for v in p.split("&")) for p in fields[3].split("_")]
    if len(points) != 4:
        raise ValueError("a CCPD name has four corners")
    rb, lb, lt, rt = points                      # as written in the name
    quad = np.array([lt, rt, rb, lb], dtype=np.float64)
    return quad, tuple(int(v) for v in fields[4].split("_"))
