"""Shared by the tuning and held-out scripts: running a network over a set of pictures at several input sizes, and
turning the predictions into the numbers that are reported."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

import _data
from platecorners.decode import decode, tidy
from platecorners.geometry import bbox, box_quad, width
from platecorners.infer import letterbox
from platecorners.net import PlateNet
from platecorners.score import photo_record, ratio_ci

SIZES = [160, 224, 320, 448, 640, 800, 1024, 1280, 1600]
GROWTHS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80]
BIN_EDGES = [0, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 1e9]          # plate width at the network input, pixels
MIN_WIDTH = 24                                                       # plates at least this wide at the input are "findable"
DEVICE = os.environ.get("PLATE_DEVICE", "cuda")                    # "cpu" is fast enough for everything here
FLOOR = 0.05                                                         # predictions weaker than this are never kept


def load_net(path: Path, device: str | None = None) -> PlateNet:
    device = device or DEVICE
    net = PlateNet()
    net.load_state_dict(torch.load(path, map_location="cpu")["net"])
    return net.to(device).eval()


@torch.no_grad()
def predict(net: PlateNet, rgb: np.ndarray, size: int, device: str | None = None):
    device = device or DEVICE
    x, scale = letterbox(rgb, size)
    heat, off = net(torch.from_numpy(x).to(device))
    found = decode(heat[0, 0].cpu().numpy(), off[0].cpu().numpy(), FLOOR)
    return [(s, q / scale) for s, q in tidy(found)]


def run_set(net, items, sizes, device: str | None = None, log_every: int = 200):
    """items: [(key, loader returning rgb)]. Returns {key: {size: [(score, quad)]}} and {key: (h, w)}."""
    out, shapes = {}, {}
    for n, (key, load) in enumerate(items):
        rgb = load()
        shapes[key] = rgb.shape[:2]
        out[key] = {s: predict(net, rgb, s, device) for s in sizes}
        if (n + 1) % log_every == 0:
            print(f"  {n + 1} of {len(items)}", flush=True)
    return out, shapes


def records(preds, truths, shapes, size, threshold, growths=GROWTHS, as_box=False, keys=None):
    keys = keys if keys is not None else list(truths)
    return [photo_record(preds[k][size], truths[k], shapes[k], threshold, growths, as_box) for k in keys]


def analyse(recs, widths_in, growths=GROWTHS, n_boot: int = 2000, seed: int = 0) -> dict:
    """The numbers for one set of pictures at one input size and threshold.

    `widths_in[i]` is the list of plate widths at the network input for picture i. Every ratio carries a 95 per
    cent interval from resampling the pictures."""
    n = len(recs)
    a = lambda f: np.array([f(r) for r in recs], float)
    truth, pred, tp = a(lambda r: r["n_truth"]), a(lambda r: r["n_pred"]), a(lambda r: r["tp"])
    found = a(lambda r: sum(r["found"]))
    pack = lambda p: {"value": float(p[0][0]), "low": float(p[1][0]), "high": float(p[2][0])}
    out = {"pictures": n, "plates": int(truth.sum()), "predicted": int(pred.sum()),
           "recall": pack(ratio_ci(found, truth, n_boot, seed)) if truth.sum() else None,
           "precision": pack(ratio_ci(tp, pred, n_boot, seed)) if pred.sum() else None,
           "false_positives_per_picture": pack(ratio_ci(pred - tp, np.ones(n), n_boot, seed))}
    for lo_w, hi_w, name in ((MIN_WIDTH, 1e9, "recall_width_at_least_24"), (0, MIN_WIDTH, "recall_width_under_24")):
        f = np.array([sum(f for f, w in zip(r["found"], ws) if lo_w <= w < hi_w) for r, ws in zip(recs, widths_in)], float)
        t = np.array([sum(1 for w in ws if lo_w <= w < hi_w) for ws in widths_in], float)
        out[name] = pack(ratio_ci(f, t, n_boot, seed)) if t.sum() else None
        out[name + "_plates"] = int(t.sum())
    errs = np.concatenate([r["corner_error"] for r in recs]) if any(r["corner_error"] for r in recs) else np.array([])
    out["corner_error_median"] = float(np.median(errs)) if len(errs) else None
    out["corner_error_p90"] = float(np.percentile(errs, 90)) if len(errs) else None
    cover = {}
    for g in growths:
        c_all = a(lambda r: sum(r["coverage"][g]))
        c_found = a(lambda r: sum(c and f for c, f in zip(r["coverage"][g], r["found"])))
        b_all = a(lambda r: sum(r["coverage_box"][g]))
        b_found = a(lambda r: sum(c and f for c, f in zip(r["coverage_box"][g], r["found"])))
        cover[str(g)] = {
            "covered_of_all": pack(ratio_ci(c_all, truth, n_boot, seed)) if truth.sum() else None,
            "covered_of_found": pack(ratio_ci(c_found, found, n_boot, seed)) if found.sum() else None,
            "box_covered_of_all": pack(ratio_ci(b_all, truth, n_boot, seed)) if truth.sum() else None,
            "box_covered_of_found": pack(ratio_ci(b_found, found, n_boot, seed)) if found.sum() else None,
            "blurred_share_quad": float(a(lambda r: r["blur_area_quad"][g]).mean()),
            "blurred_share_box": float(a(lambda r: r["blur_area_box"][g]).mean()),
            "blurred_share_quad_pictures_with_plates": float(np.mean([r["blur_area_quad"][g] for r in recs if r["n_truth"]])) if truth.sum() else None,
            "blurred_share_box_pictures_with_plates": float(np.mean([r["blur_area_box"][g] for r in recs if r["n_truth"]])) if truth.sum() else None}
    out["coverage"] = cover
    bins = np.zeros((n, len(BIN_EDGES) - 1)), np.zeros((n, len(BIN_EDGES) - 1))
    for i, (r, ws) in enumerate(zip(recs, widths_in)):
        for w, f in zip(ws, r["found"]):
            b = int(np.searchsorted(BIN_EDGES, w, side="right")) - 1
            bins[0][i, b] += f
            bins[1][i, b] += 1
    point, lo, hi = ratio_ci(bins[0], bins[1], n_boot, seed)
    out["by_width"] = [{"from": BIN_EDGES[k], "to": BIN_EDGES[k + 1], "plates": int(bins[1][:, k].sum()),
                        "recall": None if bins[1][:, k].sum() == 0 else {"value": float(point[k]), "low": float(lo[k]), "high": float(hi[k])}}
                       for k in range(len(BIN_EDGES) - 1)]
    return out


def composite_items(set_dir: Path):
    gt = json.loads((set_dir / "gt.json").read_text(encoding="utf-8"))["pictures"]
    items = [(g["file"], (lambda p=set_dir / g["file"]: _data.read_rgb(p))) for g in gt]
    truths = {g["file"]: [np.array(q) for q in g["quads"]] for g in gt}
    return gt, items, truths


def native_items(root: Path, split: str):
    sources, files, keys = _data.ccpd_sources(root, split)
    items = [(f.name, (lambda p=f: _data.read_rgb(p))) for f in files]
    truths = {f.name: [s.quad] for f, s in zip(files, sources)}
    return files, items, truths, keys


def widths_at_input(truths, shapes, size, as_box=False):
    out = []
    for k, ts in truths.items():
        scale = size / max(shapes[k])
        out.append([(t[2] - t[0] if as_box else width(t)) * scale for t in ts])
    return out
