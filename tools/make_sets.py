"""Make the composite picture sets from the official splits. The same seed gives the same pictures.

    python tools/make_sets.py --side tune --ccpd data/ccpd2020 --oi data/oi --out data/sets/tune --count 500
    python tools/make_sets.py --side test --ccpd data/ccpd2020 --oi data/oi --out data/sets/test --count 1200

`tune` pastes photos of the CCPD2020 `val` split on Open Images validation backgrounds kept for tuning. `test` pastes photos
of the CCPD2020 `test` split on Open Images test backgrounds. Every picture is 1280 x 720 and holds 0 to 4 plates, with
widths between 12 and 260 pixels (log-uniform), and 0 to 2 windows of photo with no plate. Written as JPEG, quality 95,
with `gt.json`: for each picture the plate corners in the fixed order and the index of each plate's source photo.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import _data
from platecorners.synth import compose

CANVAS = (1280, 720)
WIDTHS = (12.0, 260.0)
COUNTS = [0, 1, 2, 3, 4]
COUNT_P = [0.15, 0.30, 0.25, 0.18, 0.12]
SEEDS = {"tune": 7001, "test": 9001}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["tune", "test"], required=True)
    ap.add_argument("--ccpd", type=Path, required=True)
    ap.add_argument("--oi", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, required=True)
    a = ap.parse_args()
    split = "val" if a.side == "tune" else "test"
    sources, files, _ = _data.ccpd_sources(a.ccpd, split)
    bgs = _data.backgrounds(a.oi, "val", "tune") if a.side == "tune" else _data.backgrounds(a.oi, "test")
    a.out.mkdir(parents=True, exist_ok=True)
    gt = []
    for i in range(a.count):
        rng = np.random.default_rng([SEEDS[a.side], i])
        n, free = int(rng.choice(COUNTS, p=COUNT_P)), int(rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))
        bg = [_data.read_rgb(bgs[int(rng.integers(len(bgs)))])]
        img, quads, used = compose(rng, CANVAS, sources, bg, n, free, WIDTHS)
        name = f"{a.side}_{i:04d}.jpg"
        cv2.imwrite(str(a.out / name), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        gt.append({"file": name, "quads": [q.round(2).tolist() for q in quads], "source": used, "source_photo": [files[u].name for u in used]})
    # plate characters live in the photo names, so the names stay out of anything that is committed
    private = {"count": a.count, "side": a.side, "canvas": CANVAS, "widths": WIDTHS, "pictures": gt}
    (a.out / "gt.json").write_text(json.dumps(private), encoding="utf-8")
    plates = [len(g["quads"]) for g in gt]
    print(f"{a.count} pictures, {sum(plates)} plates, plates per picture {np.bincount(plates).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
