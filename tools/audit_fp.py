"""Tuning side only: contact sheet of the strongest false positives, to see by eye how many are an unlabelled plate.

    python tools/audit_fp.py --sets data/sets/tune --weights weights --out cache/fp_sheet.jpg --count 48

The sheet shows plates, so it stays out of the repo. Writes the list of scores next to it as JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import _eval
from platecorners.geometry import bbox
from platecorners.infer import frozen
from platecorners.score import match


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=48)
    a = ap.parse_args()
    fz = frozen()
    net = _eval.load_net(a.weights / f"{fz['model']}.pt")
    gt, items, truths = _eval.composite_items(a.sets)
    found = []
    for key, load in items:
        rgb = load()
        kept = [(s, q) for s, q in _eval.predict(net, rgb, fz["size"]) if s >= fz["threshold"]]
        flags, _, _ = match(kept, truths[key])
        for (s, q), ok in zip(kept, flags):
            if not ok:
                found.append((s, key, q))
    found.sort(key=lambda t: -t[0])
    tiles = []
    for s, key, q in found[:a.count]:
        rgb = cv2.imread(str(a.sets / key))
        x0, y0, x1, y1 = bbox(q)
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(60, (x1 - x0) * 1.2)
        crop = rgb[max(0, int(cy - half * 0.6)):int(cy + half * 0.6), max(0, int(cx - half)):int(cx + half)]
        crop = cv2.resize(crop, (240, 144))
        cv2.putText(crop, f"{s:.2f}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(crop)
    while len(tiles) % 6:
        tiles.append(np.zeros((144, 240, 3), np.uint8))
    sheet = np.concatenate([np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)], 0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    a.out.with_suffix(".json").write_text(json.dumps({"false_positives": len(found), "scores_shown": [round(s, 3) for s, _, _ in found[:a.count]]}), encoding="utf-8")
    print(len(found), "false positives; sheet written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
