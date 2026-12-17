"""Where the data is and how it is split. Paths come in as arguments; nothing here knows a folder."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from platecorners.ccpd import parse_name
from platecorners.synth import Source, file_loader


def ccpd_files(root: Path, split: str) -> list[Path]:
    """CCPD2020 photos of one official split (train, val or test), sorted by name."""
    found = sorted(p for p in root.rglob("*.jpg") if p.parent.name == split)
    if not found:
        raise FileNotFoundError(f"no CCPD photos in a folder called {split} under {root}")
    return found


def ccpd_sources(root: Path, split: str) -> tuple[list[Source], list[Path], list[tuple]]:
    files = ccpd_files(root, split)
    sources, keys = [], []
    for f in files:
        quad, key = parse_name(f.name)
        sources.append(Source(file_loader(f), quad, None))
        keys.append(key)
    return sources, files, keys


def read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def oi_manifest(oi: Path) -> dict:
    return json.loads((oi / "manifest.json").read_text(encoding="utf-8"))["photos"]


def oi_photos(oi: Path, side: str, role: str, usable_only: bool = True) -> list[tuple[str, dict]]:
    """Open Images photos of one side ("val" or "test") and role, sorted by id. Photos that did not download are left out."""
    out = []
    for i, c in sorted(oi_manifest(oi).items()):
        if c["side"] == side and c["role"] == role and (not usable_only or (c["fetch"].startswith("ok") and (oi / "images" / c["file"]).exists())):
            out.append((i, c))
    return out


def backgrounds(oi: Path, side: str, part: str | None = None) -> list[Path]:
    """Plate-free photos for backgrounds: the verified negatives and the photos with no vehicle labelled.
    On the "val" side every fifth photo (by id) belongs to `tune`, the rest to `train`."""
    ids = [i for role in ("background", "verified_negative") for i, _ in oi_photos(oi, side, role)]
    ids.sort()
    if side == "val" and part is not None:
        ids = [i for n, i in enumerate(ids) if (n % 5 == 0) == (part == "tune")]
    return [oi / "images" / f"{i}.jpg" for i in ids]
