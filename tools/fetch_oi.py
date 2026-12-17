"""Fetch a seeded sample of Open Images (CC BY 2.0 photos, CC BY 4.0 labels) for the cross-source test and for backgrounds.

    python tools/fetch_oi.py --csv data/oi --out data/oi/images

The csv folder holds the Open Images v5 files (see README, "Data"). Writes `manifest.json` with, for every photo, its
side, role, author, title, page, licence, the check of the original file's MD5 and the plate boxes. Photos are
stored with the long side at most 1280 pixels. Photos whose download or MD5 check fails are listed as lost.

Roles: `plates` (at least one plate box, none marked group or depiction), `verified_negative` (a person looked and
said there is no plate: image-level confidence 0), `background` (no vehicle-like class labelled at all).
Authors are disjoint between the two sides: a test photo is dropped when its author has a photo in the tuning sample.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PLATE = "/m/01jfm_"
VEHICLE_NAMES = {"Car", "Vehicle", "Land vehicle", "Truck", "Van", "Bus", "Taxi", "Motorcycle", "Limousine", "Ambulance",
                 "Wheel", "Tire", "Bicycle", "Vehicle registration plate", "Tank", "Cart", "Golf cart", "Snowmobile"}
SIZES = {"val": {"plates": 60, "verified_negative": 150, "background": 250},
         "test": {"plates": 300, "verified_negative": 200, "background": 200}}
SEED = 20261217


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def pick(csv_dir: Path, side: str, vehicle: set[str]) -> dict:
    name = {"val": "validation", "test": "test"}[side]
    meta = {r["ImageID"]: r for r in read_csv(csv_dir / f"{name}-images-with-rotation.csv")}
    labels: dict[str, set[str]] = {}
    negative = set()
    for r in read_csv(csv_dir / f"{name}-annotations-human-imagelabels-boxable.csv"):
        if r["Confidence"] == "1":
            labels.setdefault(r["ImageID"], set()).add(r["LabelName"])
        elif r["LabelName"] == PLATE:
            negative.add(r["ImageID"])
    boxes: dict[str, list] = {}
    bad = set()
    for r in read_csv(csv_dir / f"{name}-annotations-bbox.csv"):
        if r["LabelName"] != PLATE:
            continue
        if r["IsGroupOf"] == "1" or r["IsDepiction"] == "1":
            bad.add(r["ImageID"])
        boxes.setdefault(r["ImageID"], []).append([float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax")] + [int(r["IsOccluded"]), int(r["IsTruncated"])])
    ok = lambda i: float(meta[i]["Rotation"] or 0) == 0.0 and i in meta
    plates = sorted(i for i in boxes if i not in bad and ok(i))
    neg = sorted(i for i in negative if ok(i) and i not in boxes)
    free = sorted(i for i in labels if i in meta and ok(i) and not (labels[i] & vehicle) and i not in boxes and i not in negative)
    return {"meta": meta, "boxes": boxes, "plates": plates, "verified_negative": neg, "background": free,
            "dropped_group_or_depiction": len(bad)}


def fetch(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "plate-corners-research/0.1"}), timeout=45).read()


def download(job):
    """The original file first (its MD5 is checked). Flickr answers 429 to more than a trickle of originals, so when
    that fails the 640-pixel copy listed in the same table is taken instead, and the photo is marked as such."""
    image_id, url, md5, dest, thumb = job
    status, data, err = None, None, ""
    try:
        data = fetch(url)
        status = "ok" if base64.b64encode(hashlib.md5(data).digest()).decode() == md5 else "md5 differs"
    except Exception as e:                           # noqa: BLE001 - recorded in the manifest
        err = type(e).__name__ + (f" {e.code}" if hasattr(e, "code") else "")
        for attempt in range(2):
            try:
                data = fetch(thumb)
                status = f"ok, 640 px copy because the original gave {err}; md5 not checkable"
                break
            except Exception as e2:                  # noqa: BLE001
                status = f"failed: {err}, then {type(e2).__name__}"
                time.sleep(3)
    if data is None:
        return image_id, status, None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return image_id, "undecodable", None
    h, w = img.shape[:2]
    s = 1280 / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return image_id, status, [w, h]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    ids = {r["LabelName"]: r["DisplayName"] for r in csv.DictReader(open(a.csv / "class-descriptions-boxable.csv", encoding="utf-8"), fieldnames=["LabelName", "DisplayName"])}
    vehicle = {m for m, n in ids.items() if n in VEHICLE_NAMES}
    rng = random.Random(SEED)
    chosen: dict[str, dict] = {}
    authors: set[str] = set()
    info = {}
    for side in ("val", "test"):
        p = pick(a.csv, side, vehicle)
        info[side] = {k: len(p[k]) for k in ("plates", "verified_negative", "background")} | {"dropped_group_or_depiction": p["dropped_group_or_depiction"]}
        for role in ("plates", "verified_negative", "background"):
            pool = p[role][:]
            rng.shuffle(pool)
            n = 0
            for i in pool:
                m = p["meta"][i]
                if side == "test" and m["AuthorProfileURL"] in authors:
                    continue
                if i in chosen or n >= SIZES[side][role]:
                    continue
                chosen[i] = {"side": side, "role": role, "author": m["Author"], "author_url": m["AuthorProfileURL"], "title": m["Title"], "page": m["OriginalLandingURL"],
                             "licence": m["License"], "url": m["OriginalURL"], "thumb": m["Thumbnail300KURL"], "md5": m["OriginalMD5"], "boxes": p["boxes"].get(i, [])}
                if side == "val":
                    authors.add(m["AuthorProfileURL"])
                n += 1
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, c["url"], c["md5"], a.out / f"{i}.jpg", c["thumb"]) for i, c in chosen.items() if not (a.out / f"{i}.jpg").exists()]
    print(f"{len(chosen)} photos chosen, {len(jobs)} to fetch", flush=True)
    done = 0
    with ThreadPoolExecutor(a.threads) as pool:
        for image_id, status, size in pool.map(download, jobs):
            chosen[image_id]["fetch"] = status
            chosen[image_id]["original_size"] = size
            done += 1
            if done % 100 == 0:
                print(done, "fetched", flush=True)
    for i, c in chosen.items():
        c.setdefault("fetch", "ok (original, fetched by an earlier run; md5 not rechecked)")
        c["file"] = f"{i}.jpg"
    (a.out.parent / "manifest.json").write_text(json.dumps({"available": info, "photos": chosen}, indent=1), encoding="utf-8")
    bad = [c["fetch"] for c in chosen.values() if not c["fetch"].startswith("ok")]
    print("lost or md5 differs:", len(bad), sorted(set(bad)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
