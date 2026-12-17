"""Blur the plates in the credited street photos and write the pictures for media/.

    python tools/demo.py --photos <folder with the downloads> --model platecorners.onnx --out media

Every published picture shows the blurred photo only. The model's quads are outlined in green. Quads given by hand
(tools/hand_quads.json) are blurred the same way and outlined in orange, so the two are never mixed up.
Pictures are JPEG, shrunk if needed to stay under 500 kB.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from platecorners.blur import blur_plates
from platecorners.geometry import bbox
from platecorners.infer import OnnxPlates, frozen

HERE = Path(__file__).parent


def outline(img, quads, colour, thick=2):
    for q in quads:
        cv2.polylines(img, [np.round(q).astype(np.int32)], True, colour, thick, cv2.LINE_AA)


def save(path: Path, rgb: np.ndarray, limit: int = 480_000) -> None:
    q = 88
    while True:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        if len(buf) <= limit or q <= 60:
            break
        q -= 4
    path.write_bytes(buf.tobytes())
    print(f"{path.name}: {len(buf) // 1000} kB, quality {q}")


def crop_around(rgb, quads, pad):
    x0 = min(bbox(q)[0] for q in quads); y0 = min(bbox(q)[1] for q in quads)
    x1 = max(bbox(q)[2] for q in quads); y1 = max(bbox(q)[3] for q in quads)
    return (max(0, int(x0 - pad)), max(0, int(y0 - pad)), int(x1 + pad), int(y1 + pad))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, help="write what was found in each photo (counts and scores) here")
    a = ap.parse_args()
    fz = frozen()
    det = OnnxPlates(a.model, fz["size"])
    hand = json.loads((HERE / "hand_quads.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for item in json.loads((HERE / "photos.json").read_text(encoding="utf-8")):
        name = item["file"]
        bgr = cv2.imread(str(a.photos / name))
        if bgr is None:
            print("missing", name)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        found = det(rgb, fz["size"], fz["threshold"])
        summary[name] = {"found": len(found), "scores": [round(float(s), 2) for s, _ in found],
                         "size_px": list(rgb.shape[1::-1]), "by_hand": len(hand.get(name, []))}
        quads = [q for _, q in found]
        by_hand = [np.array(q, float) for q in hand.get(name, [])]
        out, _ = blur_plates(rgb, quads + by_hand, fz["grow"]) if quads + by_hand else (rgb, None)
        out = out.copy()
        outline(out, quads, (30, 200, 60))
        outline(out, by_hand, (255, 140, 0))
        save(a.out / item["media"], out)
        if quads and not by_hand and name.startswith("Wuling_Hongguang_Mini_EV_rear"):
            # quad blur and box blur side by side, both at their own tuned growth
            x0, y0, x1, y1 = crop_around(rgb, quads[:1], 60)
            qb, qm = blur_plates(rgb, quads, fz["grow"])
            bb, bm = blur_plates(rgb, quads, fz["grow_box"], as_box=True)
            left, right = qb[y0:y1, x0:x1].copy(), bb[y0:y1, x0:x1].copy()
            for img, m in ((left, qm), (right, bm)):
                edge = cv2.morphologyEx(m[y0:y1, x0:x1].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                img[edge > 0] = (255, 255, 255)
            side = np.concatenate([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right], axis=1)
            save(a.out / "quad_versus_box.jpg", side)
            summary["quad_versus_box"] = {"quad_share_of_photo": float(qm.mean()), "box_share_of_photo": float(bm.mean()),
                                          "grow_quad": fz["grow"], "grow_box": fz["grow_box"]}
    if a.summary:
        a.summary.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
