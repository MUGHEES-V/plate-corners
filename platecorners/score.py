"""Scoring found plates against labelled ones: matching, coverage by the blur, and bootstrap intervals over photos.

A plate counts as found when a predicted quad overlaps its labelled quad with intersection over union of at least
`IOU_QUAD` (for a labelled box, the predicted quad's bounding box against the box, `IOU_BOX`). Each predicted plate
is matched to at most one labelled plate, strongest first.
"""
from __future__ import annotations

import numpy as np

from .geometry import bbox, box_iou, box_quad, quad_iou, region, covered, width

IOU_QUAD = 0.5
IOU_BOX = 0.5


def match(preds, truths, as_box: bool = False, iou_min: float | None = None):
    """preds: [(score, quad)] any order. truths: quads, or boxes (x0, y0, x1, y1) when `as_box`.
    Returns (predicted flags: matched or not, truth index each matched prediction took or -1, iou of each)."""
    iou_min = iou_min if iou_min is not None else (IOU_BOX if as_box else IOU_QUAD)
    order = sorted(range(len(preds)), key=lambda i: -preds[i][0])
    taken = [False] * len(truths)
    flags, which, ious = [False] * len(preds), [-1] * len(preds), [0.0] * len(preds)
    for i in order:
        best, best_iou = -1, 0.0
        for j, t in enumerate(truths):
            if taken[j]:
                continue
            v = box_iou(bbox(preds[i][1]), t) if as_box else quad_iou(preds[i][1], t)
            if v > best_iou:
                best, best_iou = j, v
        if best >= 0 and best_iou >= iou_min:
            taken[best] = True
            flags[i], which[i], ious[i] = True, best, best_iou
    return flags, which, ious


def corner_error(pred, truth) -> float:
    """Mean distance of the four corners, as a fraction of the labelled plate's width."""
    d = np.linalg.norm(np.asarray(pred) - np.asarray(truth), axis=1).mean()
    return float(d / max(width(truth), 1e-9))


def photo_record(preds, truths, shape, threshold: float, growths, as_box: bool = False) -> dict:
    """Everything that is counted for one photo at one threshold. Predictions below `threshold` are ignored.

    `coverage[g]` is a list with one flag per labelled plate: is every pixel of it inside the blurred region when
    each predicted quad is grown by `g` times its height. `blur_area_quad[g]` and `blur_area_box[g]` are the share
    of the photo that is blurred by the quads and by their grown bounding boxes."""
    kept = [(s, q) for s, q in preds if s >= threshold]
    gts = [box_quad(t) for t in truths] if as_box else list(truths)
    flags, which, ious = match(kept, truths, as_box)
    found = [False] * len(truths)
    errors = []
    for k, j in enumerate(which):
        if j >= 0:
            found[j] = True
            if not as_box:
                errors.append(corner_error(kept[k][1], truths[j]))
    rec = {"n_truth": len(truths), "n_pred": len(kept), "tp": int(sum(flags)), "found": found, "corner_error": errors,
           "coverage": {}, "coverage_box": {}, "blur_area_quad": {}, "blur_area_box": {}}
    quads = [q for _, q in kept]
    for g in growths:
        mq, mb = region(quads, shape, g), region(quads, shape, g, as_box=True)
        rec["coverage"][g] = [covered(t, mq) for t in gts]
        rec["coverage_box"][g] = [covered(t, mb) for t in gts]
        rec["blur_area_quad"][g] = float(mq.mean())
        rec["blur_area_box"][g] = float(mb.mean())
    return rec


def boot(arrays: dict[str, np.ndarray], stat, n: int = 2000, seed: int = 0):
    """stat(arrays) on the photos, and a 95 per cent percentile interval over photos resampled with replacement."""
    size = len(next(iter(arrays.values())))
    rng = np.random.default_rng(seed)
    point = float(stat(arrays))
    draws = []
    for _ in range(n):
        idx = rng.integers(0, size, size)
        draws.append(stat({k: v[idx] for k, v in arrays.items()}))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def ratio(num: str, den: str):
    return lambda a: a[num].sum() / a[den].sum() if a[den].sum() > 0 else float("nan")


def ratio_ci(num, den, n: int = 2000, seed: int = 0, num2=None, den2=None):
    """Ratio of sums over photos, with a 95 per cent percentile interval from `n` resamplings of the photos.

    num and den are (photos,) or (photos, k) arrays. With `num2`, `den2` the same is done for the difference
    ratio1 - ratio2, with the same resampled photos for both (a paired difference). Returns point, low, high
    (arrays of length k), and for the difference a second triple."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    num, den = num.reshape(len(num), -1), den.reshape(len(den), -1)
    size = len(num)
    counts = np.random.default_rng(seed).multinomial(size, np.full(size, 1.0 / size), n).astype(float)

    def one(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            point = a.sum(0) / b.sum(0)
            draws = (counts @ a) / (counts @ b)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        return point, lo, hi, draws

    p1, l1, h1, d1 = one(num, den)
    if num2 is None:
        return (p1, l1, h1)
    num2, den2 = np.asarray(num2, float).reshape(size, -1), np.asarray(den2, float).reshape(size, -1)
    p2, l2, h2, d2 = one(num2, den2)
    diff = d1 - d2
    lo, hi = np.nanpercentile(diff, [2.5, 97.5], axis=0)
    return (p1, l1, h1), (p1 - p2, lo, hi)
