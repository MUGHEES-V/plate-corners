"""Leakage scan: which test photos have a near-twin among the training or tuning photos.

    python tools/leakage.py embed --ccpd data/ccpd2020 --out cache/emb              # DINOv2-small embeddings (GPU)
    python tools/leakage.py bands --emb cache/emb --sheets cache/sheets             # contact sheets by similarity band
    python tools/leakage.py scan  --emb cache/emb --threshold 0.9 --out results/leakage.json

DINOv2 (Apache-2.0) gives each photo a vector. The similarity of two photos is the cosine of their vectors. A test
photo is a near-twin when its largest similarity to any training or tuning photo reaches the threshold. The threshold
is not taken from a paper: `bands` writes contact sheets of random pairs from each band of similarity, I look at them,
and the threshold goes where the pairs stop being the same scene. The sheets show plates, so they are never committed.
Plate characters are used as a second key (the same plate in both sides); only counts reach the result file.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

import _data

MODEL = "facebook/dinov2-small"
INPUT = (224, 350)                      # height, width: both multiples of the patch size 14


MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


class Photos:
    """CCPD photos, read at half size and squeezed to the embedding model's input. Module level so that workers can start on Windows."""

    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import torch
        img = cv2.imread(str(self.files[i]), cv2.IMREAD_REDUCED_COLOR_2)[:, :, ::-1]
        img = cv2.resize(img, (INPUT[1], INPUT[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        return torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1))


def embed(args) -> int:
    import torch
    from transformers import AutoModel
    device = os.environ.get("PLATE_DEVICE", "cuda")
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    if device == "cuda":
        model = model.half()
    args.out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        files = _data.ccpd_files(args.ccpd, split)
        out = []
        loader = torch.utils.data.DataLoader(Photos(files), batch_size=64, num_workers=6)
        with torch.no_grad():
            for x in loader:
                v = model(pixel_values=x.to(device).to(next(model.parameters()).dtype)).last_hidden_state[:, 0].float()
                out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
        np.save(args.out / f"{split}.npy", np.concatenate(out))
        print(split, len(files), flush=True)
    return 0


def load(emb: Path):
    return {s: np.load(emb / f"{s}.npy") for s in ("train", "val", "test")}


def nearest(query: np.ndarray, reference: np.ndarray):
    best, arg = np.zeros(len(query), np.float32), np.zeros(len(query), int)
    for a in range(0, len(query), 1024):
        s = query[a:a + 1024] @ reference.T
        arg[a:a + 1024], best[a:a + 1024] = s.argmax(1), s.max(1)
    return best, arg


def bands(args) -> int:
    e = load(args.emb)
    files = {s: _data.ccpd_files(args.ccpd, s) for s in ("train", "val", "test")}
    ref = np.concatenate([e["train"], e["val"]])
    ref_files = files["train"] + files["val"]
    best, arg = nearest(e["test"], ref)
    args.sheets.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    edges = [round(x, 3) for x in np.arange(0.5, 1.0001, 0.05)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = np.flatnonzero((best >= lo) & (best < hi if hi < 1 else best <= 1.01))
        print(f"band {lo:.2f}-{hi:.2f}: {len(idx)} test photos")
        if len(idx) == 0:
            continue
        pick = rng.choice(idx, min(12, len(idx)), replace=False)
        rows = []
        for i in pick:
            a = cv2.resize(cv2.imread(str(files["test"][i]), cv2.IMREAD_REDUCED_COLOR_2), (360, 224))
            b = cv2.resize(cv2.imread(str(ref_files[arg[i]]), cv2.IMREAD_REDUCED_COLOR_2), (360, 224))
            row = np.concatenate([a, b], 1)
            cv2.putText(row, f"{best[i]:.3f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            rows.append(row)
        for k in range(0, len(rows), 6):
            sheet = np.concatenate(rows[k:k + 6], 0)
            cv2.imwrite(str(args.sheets / f"band_{lo:.2f}_{k // 6}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return 0


def scan(args) -> int:
    from platecorners.ccpd import parse_name
    e = load(args.emb)
    out = {"model": MODEL, "input": INPUT, "threshold": args.threshold}
    key = lambda s: [parse_name(f.name)[1] for f in _data.ccpd_files(args.ccpd, s)]
    keys = {s: key(s) for s in ("train", "val", "test")} if args.ccpd else None
    ref = np.concatenate([e["train"], e["val"]])
    best, arg = nearest(e["test"], ref)
    flagged = best >= args.threshold
    out["test_photos"] = int(len(best))
    out["test_flagged_as_near_twins_of_train_or_val"] = int(flagged.sum())
    out["histogram_of_largest_similarity"] = {"edges": [round(x, 3) for x in np.arange(0.3, 1.0001, 0.05)],
                                              "counts": np.histogram(best, bins=np.arange(0.3, 1.0001, 0.05))[0].tolist()}
    vb, _ = nearest(e["val"], e["train"])
    out["val_photos"] = int(len(vb))
    out["val_flagged_as_near_twins_of_train"] = int((vb >= args.threshold).sum())
    if keys:
        seen = set(keys["train"]) | set(keys["val"])
        same = np.array([k in seen for k in keys["test"]])
        out["test_photos_whose_plate_is_also_in_train_or_val"] = int(same.sum())
        out["of_those_flagged_by_similarity"] = int((same & flagged).sum())
        out["flagged_but_plate_not_seen"] = int((flagged & ~same).sum())
    if keys:
        out["near_twins_by_similarity_or_plate"] = int((flagged | same).sum())
    np.save(args.flags_out, (flagged | same) if keys else flagged) if args.flags_out else None
    if args.out:
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("embed"); s.add_argument("--ccpd", type=Path, required=True); s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("bands"); s.add_argument("--emb", type=Path, required=True); s.add_argument("--ccpd", type=Path, required=True); s.add_argument("--sheets", type=Path, required=True)
    s = sub.add_parser("scan"); s.add_argument("--emb", type=Path, required=True); s.add_argument("--ccpd", type=Path); s.add_argument("--threshold", type=float, required=True)
    s.add_argument("--out", type=Path); s.add_argument("--flags-out", type=Path)
    args = ap.parse_args()
    return {"embed": embed, "bands": bands, "scan": scan}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
