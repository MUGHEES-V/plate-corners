"""Building multi-plate and no-plate pictures from one-plate photos, and the training targets.

Every source photo has one labelled plate. A picture is made by pasting windows cut from source photos onto a
plate-free background photo: windows that hold a plate (at a chosen plate width in pixels) and windows from
elsewhere in a photo that hold none, so that the pasted edge is no clue. All randomness comes from the generator
that is passed in, so the same seed gives the same picture.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .decode import OFFSET_SCALE, STRIDE
from .geometry import bbox, height, order_corners, width


@dataclass
class Source:
    """A photo with one labelled plate. `load(reduce)` returns the RGB photo at 1/reduce of its size (reduce 1 or 2)."""
    load: Callable[[int], np.ndarray]
    quad: np.ndarray                                  # fixed order, in the full-size photo's pixels
    key: object = None


class FileLoader:
    """Reads a photo from a file, at full size or half size. A class and not a closure, so that data-loader workers can be started on Windows."""

    def __init__(self, path):
        self.path = str(path)

    def __call__(self, reduce: int = 1):
        flag = cv2.IMREAD_REDUCED_COLOR_2 if reduce == 2 else cv2.IMREAD_COLOR
        img = cv2.imread(self.path, flag)
        if img is None:
            raise OSError(f"cannot read {self.path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def file_loader(path) -> Callable[[int], np.ndarray]:
    return FileLoader(path)


def array_loader(rgb: np.ndarray) -> Callable[[int], np.ndarray]:
    def load(reduce: int = 1):
        return rgb if reduce == 1 else cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return load


def log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def background(rgb: np.ndarray, cw: int, ch: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """A random crop of a photo, scaled to fill the canvas. Also returns the scale that was applied."""
    h, w = rgb.shape[:2]
    s = max(cw / w, ch / h) * rng.uniform(1.0, 1.4)
    nw, nh = max(cw, round(w * s)), max(ch, round(h * s))
    big = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    x, y = int(rng.integers(0, nw - cw + 1)), int(rng.integers(0, nh - ch + 1))
    return big[y:y + ch, x:x + cw].copy(), s


def _window(rng, quad, shape, context, limit=None):
    """Crop rectangle (x0, y0, x1, y1) around the plate, `context` times its width wide, inside the photo.
    `limit` is the most (width, height) the window may have, in photo pixels, so that a piece is never larger than the canvas."""
    h, w = shape
    bx0, by0, bx1, by1 = bbox(quad)
    ww = width(quad) * rng.uniform(*context)
    wh = max(ww * rng.uniform(0.45, 0.9), height(quad) * 2.5)
    if limit is not None:
        ww, wh = min(ww, max(limit[0], (bx1 - bx0) + 8)), min(wh, max(limit[1], (by1 - by0) + 8))
    cx = (bx0 + bx1) / 2 + rng.uniform(-0.3, 0.3) * ww
    cy = (by0 + by1) / 2 + rng.uniform(-0.3, 0.3) * wh
    x0, x1 = min(cx - ww / 2, bx0 - 2), max(cx + ww / 2, bx1 + 2)
    y0, y1 = min(cy - wh / 2, by0 - 2), max(cy + wh / 2, by1 + 2)
    return int(max(0, np.floor(x0))), int(max(0, np.floor(y0))), int(min(w, np.ceil(x1))), int(min(h, np.ceil(y1)))


def _free_window(rng, quad, shape, context, limit=None):
    """A window of the photo that does not touch the plate's box, or None."""
    h, w = shape
    bx0, by0, bx1, by1 = bbox(quad)
    ww = width(quad) * rng.uniform(*context)
    wh = max(ww * rng.uniform(0.45, 0.9), height(quad) * 2.5)
    ww, wh = min(ww, w), min(wh, h)
    if limit is not None:
        ww, wh = min(ww, limit[0]), min(wh, limit[1])
    for _ in range(30):
        x0, y0 = rng.uniform(0, w - ww), rng.uniform(0, h - wh)
        if x0 + ww < bx0 - 6 or x0 > bx1 + 6 or y0 + wh < by0 - 6 or y0 > by1 + 6:
            return int(x0), int(y0), int(x0 + ww), int(y0 + wh)
    return None


def _feather(h: int, w: int) -> np.ndarray:
    f = max(2.0, 0.03 * min(h, w))
    yy = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
    xx = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :]
    return np.clip(np.minimum(yy, xx) / f, 0, 1).astype(np.float32)


def cut_piece(rng, src: Source, target_width: float | None, context=(2.5, 8.0), augment=False, free=False, canvas=None):
    """A pasteable piece: (rgb float32, alpha, plate quad in piece pixels or None for a plate-free piece)."""
    full_w = width(src.quad)
    s = (target_width / full_w) if target_width else rng.uniform(0.2, 0.6)
    reduce = 2 if s <= 0.5 else 1
    img = src.load(reduce)
    q = src.quad / reduce                                              # the loaded photo is 1/reduce of full size
    limit = None if canvas is None else (canvas[0] / (s * reduce), canvas[1] / (s * reduce))
    win = _free_window(rng, q, img.shape[:2], context, limit) if free else _window(rng, q, img.shape[:2], context, limit)
    if win is None:
        return None
    x0, y0, x1, y1 = win
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = img[y0:y1, x0:x1]
    s_eff = s * reduce
    nw, nh = max(1, round(crop.shape[1] * s_eff)), max(1, round(crop.shape[0] * s_eff))
    piece = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s_eff < 1 else cv2.INTER_LINEAR).astype(np.float32)
    quad = None if free else (q - [x0, y0]) * [nw / crop.shape[1], nh / crop.shape[0]]
    alpha = _feather(nh, nw)
    if augment:
        piece = np.clip((piece - 128) * rng.uniform(0.75, 1.25) + 128 + rng.uniform(-30, 30), 0, 255)
        piece *= rng.uniform(0.9, 1.1, size=3).astype(np.float32)
        angle = rng.uniform(-8, 8)
        if abs(angle) > 0.5:
            m = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle, 1.0)
            rp = cv2.warpAffine(piece, m, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ra = cv2.warpAffine(alpha, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
            if quad is None:
                piece, alpha = rp, ra
            else:
                rq = order_corners(cv2.transform(quad[None].astype(np.float32), m)[0])
                if rq.min() >= 1 and rq[:, 0].max() <= nw - 2 and rq[:, 1].max() <= nh - 2:
                    piece, alpha, quad = rp, ra, rq
    return np.clip(piece, 0, 255), alpha, quad


def compose(rng: np.random.Generator, canvas: tuple[int, int], sources: list[Source], backgrounds: list[np.ndarray],
            n_plates: int, n_free: int, widths: tuple[float, float], augment: bool = False, context=(2.5, 8.0)):
    """Returns (rgb uint8 canvas, [plate quads in the fixed order], [index in `sources` of each plate's photo]).
    `canvas` is (width, height).

    `widths` is the range of plate widths in the canvas, in pixels, drawn log-uniformly. Fewer plates than asked
    for may fit; the quads returned are the ones that were pasted whole."""
    cw, ch = canvas
    img, stretch = background(backgrounds[int(rng.integers(len(backgrounds)))], cw, ch, rng)
    img = img.astype(np.float32)
    soften = 0.5 * max(0.0, stretch - 1.0)          # a background that was blown up is soft; the pasted window is made as soft
    placed: list[tuple[int, int, int, int]] = []
    quads: list[np.ndarray] = []
    used: list[int] = []
    jobs = [True] * n_plates + [False] * n_free
    rng.shuffle(jobs)
    for has_plate in jobs:
        index = int(rng.integers(len(sources)))
        src = sources[index]
        got = cut_piece(rng, src, log_uniform(rng, *widths) if has_plate else log_uniform(rng, *widths), context, augment, free=not has_plate, canvas=canvas)
        if got is None:
            continue
        piece, alpha, quad = got
        if soften > 0.2:
            piece = cv2.GaussianBlur(piece, (0, 0), soften)
        ph, pw = piece.shape[:2]
        for _ in range(25):
            if quad is not None:
                lo_x, hi_x = 2 - quad[:, 0].min(), cw - 2 - quad[:, 0].max()
                lo_y, hi_y = 2 - quad[:, 1].min(), ch - 2 - quad[:, 1].max()
            else:
                lo_x, hi_x, lo_y, hi_y = min(0, cw - pw), max(0, cw - pw), min(0, ch - ph), max(0, ch - ph)
            if hi_x < lo_x or hi_y < lo_y:
                break
            px, py = int(rng.uniform(lo_x, hi_x)), int(rng.uniform(lo_y, hi_y))
            rect = (max(0, px), max(0, py), min(cw, px + pw), min(ch, py + ph))
            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                continue
            if any(rect[0] < r[2] and r[0] < rect[2] and rect[1] < r[3] and r[1] < rect[3] for r in placed):
                continue
            placed.append(rect)
            sx, sy = rect[0] - px, rect[1] - py
            a = alpha[sy:sy + rect[3] - rect[1], sx:sx + rect[2] - rect[0], None]
            region = img[rect[1]:rect[3], rect[0]:rect[2]]
            img[rect[1]:rect[3], rect[0]:rect[2]] = region * (1 - a) + piece[sy:sy + region.shape[0], sx:sx + region.shape[1]] * a
            if quad is not None:
                quads.append(quad + [px, py])
                used.append(index)
            break
    out = np.clip(img, 0, 255).astype(np.uint8)
    return out, quads, used


def make_targets(quads: list[np.ndarray], shape: tuple[int, int]):
    """Training targets for a picture of (height, width) pixels: heat (1, h/4, w/4), offsets (8, h/4, w/4) in units
    of OFFSET_SCALE pixels, and a weight map (h/4, w/4) that is 0 away from plate centres."""
    h, w = shape[0] // STRIDE, shape[1] // STRIDE
    heat = np.zeros((1, h, w), np.float32)
    off = np.zeros((8, h, w), np.float32)
    weight = np.zeros((h, w), np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    for quad in quads:
        q = np.asarray(quad, np.float64)
        cx, cy = q[:, 0].mean() / STRIDE, q[:, 1].mean() / STRIDE
        ci, cj = int(np.clip(np.floor(cx), 0, w - 1)), int(np.clip(np.floor(cy), 0, h - 1))
        sx, sy = max(0.8, width(q) / STRIDE / 6), max(0.8, height(q) / STRIDE / 6)
        r = int(np.ceil(3 * max(sx, sy)))
        j0, j1, i0, i1 = max(0, cj - r), min(h, cj + r + 1), max(0, ci - r), min(w, ci + r + 1)
        g = np.exp(-((xs[j0:j1, i0:i1] - ci) ** 2) / (2 * sx ** 2) - ((ys[j0:j1, i0:i1] - cj) ** 2) / (2 * sy ** 2))
        heat[0, j0:j1, i0:i1] = np.maximum(heat[0, j0:j1, i0:i1], g)
        heat[0, cj, ci] = 1.0
        size_weight = 1.0 / (0.25 + width(q) / OFFSET_SCALE)
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                j, i = cj + dj, ci + di
                if 0 <= j < h and 0 <= i < w:
                    centre = np.array([(i + 0.5) * STRIDE, (j + 0.5) * STRIDE])
                    off[:, j, i] = ((q - centre) / OFFSET_SCALE).reshape(8)
                    weight[j, i] = size_weight * (1.0 if (di == 0 and dj == 0) else 0.5)
    return heat, off, weight
