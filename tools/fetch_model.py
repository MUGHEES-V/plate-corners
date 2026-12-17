"""Download the exported network and check its SHA-256.

    python tools/fetch_model.py --out weights

The file is attached to a release of the repository. To make it yourself instead, train with tools/train.py (see the
README), then run tools/bench_cpu.py, which exports the ONNX file and checks it against the PyTorch network.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://github.com/MUGHEES-V/plate-corners/releases/download/v0.1.0/platecorners.onnx"
SHA256 = Path(__file__).with_name("model.sha256")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default=URL)
    a = ap.parse_args()
    want = SHA256.read_text(encoding="utf-8").split()[0]
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / "platecorners.onnx"
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == want:
        print(f"{dest} is already there and matches")
        return 0
    data = urllib.request.urlopen(a.url, timeout=120).read()
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        print(f"SHA-256 of the download is {got}, expected {want}; nothing written", file=sys.stderr)
        return 1
    dest.write_bytes(data)
    print(f"wrote {dest} ({len(data) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
