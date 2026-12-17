"""Command line: blur the number plates in a photo, and write the corners as JSON.

    platecorners blur  photo.jpg --model platecorners.onnx --out blurred.jpg --corners corners.json
    platecorners find  photo.jpg --model platecorners.onnx --corners corners.json

Exit codes: 0 done (also when no plate was found, with a notice on stderr), 2 a bad command line, an unreadable photo
or a missing model, 3 no plate found while --fail-if-none was given (nothing is written then).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .blur import blur_plates
from .geometry import ORDER
from .infer import OnnxPlates, frozen


def read_photo(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def corners_json(photo: Path, plates, size: int, threshold: float, grow: float | None, shape) -> dict:
    return {"photo": photo.name, "width": shape[1], "height": shape[0], "input_size": size, "threshold": threshold,
            "grow_fraction_of_plate_height": grow, "corner_order": list(ORDER),
            "plates": [{"score": round(float(s), 4), "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in q]} for s, q in plates]}


def run(args) -> int:
    settings = frozen()
    size = args.size or settings["size"]
    threshold = settings["threshold"] if args.threshold is None else args.threshold
    grow = settings["grow"] if getattr(args, "grow", None) is None else args.grow
    if not 0 < threshold <= 1 or size < 64 or grow < 0:
        print("--threshold must be in (0, 1], --size at least 64 and --grow not negative", file=sys.stderr)
        return 2
    if not args.model.exists():
        print(f"no model at {args.model}; see tools/fetch_model.py", file=sys.stderr)
        return 2
    try:
        rgb = read_photo(args.photo)
    except (OSError, ValueError) as e:
        print(f"cannot read {args.photo}: {e}", file=sys.stderr)
        return 2
    plates = OnnxPlates(args.model, size, args.threads)(rgb, size, threshold)
    if args.corners:
        args.corners.write_text(json.dumps(corners_json(args.photo, plates, size, threshold, grow if args.command == "blur" else None, rgb.shape), indent=1), encoding="utf-8")
    print(f"{len(plates)} plate{'s' if len(plates) != 1 else ''} found in {args.photo.name}")
    if not plates:
        print("no plate found: the output is the photo unchanged" if args.command == "blur" else "no plate found", file=sys.stderr)
        if args.fail_if_none:
            return 3
    if args.command == "blur":
        out, _ = blur_plates(rgb, [q for _, q in plates], grow, as_box=args.box)
        Image.fromarray(out).save(args.out, quality=95)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="platecorners", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("blur", "find"):
        s = sub.add_parser(name)
        s.add_argument("photo", type=Path)
        s.add_argument("--model", type=Path, required=True)
        s.add_argument("--corners", type=Path, help="write the corners of every plate here, as JSON")
        s.add_argument("--size", type=int, help="the photo's longer side is scaled to this many pixels for the network")
        s.add_argument("--threshold", type=float, help="smallest plate score that counts")
        s.add_argument("--threads", type=int)
        s.add_argument("--fail-if-none", action="store_true")
        if name == "blur":
            s.add_argument("--out", type=Path, required=True)
            s.add_argument("--grow", type=float, help="grow each quad by this fraction of its height before blurring")
            s.add_argument("--box", action="store_true", help="blur the quad's bounding box instead of the quad")
    try:
        args = p.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code not in (0, None) else 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
