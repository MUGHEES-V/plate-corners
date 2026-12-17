"""Drawn pictures for the tests: a noisy background and plates drawn as white quads with dark marks."""
from __future__ import annotations

import cv2
import numpy as np


def plate_quad(cx, cy, w, h, angle=0.0):
    c = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    a = np.deg2rad(angle)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return c @ r.T + [cx, cy]


def draw_plate(img, quad):
    cv2.fillPoly(img, [np.round(quad).astype(np.int32)], (235, 235, 235))
    cv2.polylines(img, [np.round(quad).astype(np.int32)], True, (20, 20, 20), max(1, int(round(np.linalg.norm(quad[1] - quad[0]) / 40))))
    c = quad.mean(0)
    for k in range(-3, 4):                        # seven dark marks along the plate's length
        p = c + (quad[1] - quad[0]) * k / 8
        q = np.array([p - (quad[3] - quad[0]) * 0.25, p + (quad[3] - quad[0]) * 0.25])
        cv2.line(img, tuple(np.round(q[0]).astype(int)), tuple(np.round(q[1]).astype(int)), (10, 10, 10), max(1, int(round(np.linalg.norm(quad[1] - quad[0]) / 30))))


def scene(w=320, h=192, quads=(), seed=0):
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(90, 25, (h, w, 3)), 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    for q in quads:
        draw_plate(img, np.asarray(q, float))
    return img
