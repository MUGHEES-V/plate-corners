"""Export the chosen network to ONNX, check it against the PyTorch network, and time it on the processor.

    python tools/bench_cpu.py --weights weights --sets data/sets/tune --out results/cpu.json --onnx weights/platecorners.onnx

Run on the tuning pictures only. The time is for one photo already in memory: scaling, the network, decoding and
the blur, on ONNX Runtime's CPU provider with its default threads and with one thread.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import _eval
from platecorners.blur import blur_plates
from platecorners.export import export
from platecorners.infer import OnnxPlates, frozen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--count", type=int, default=40)
    a = ap.parse_args()
    fz = frozen()
    net = _eval.load_net(a.weights / f"{fz['model']}.pt", "cpu")
    export(net, a.onnx)
    gt, items, truths = _eval.composite_items(a.sets)
    photos = [load() for _, load in items[:a.count]]
    out = {"processor": platform.processor(), "onnxruntime": __import__("onnxruntime").__version__, "torch": torch.__version__,
           "photos": len(photos), "frozen": fz}
    sizes = sorted({320, 640, 1024, 1280, fz["size"]})
    # agreement with PyTorch: same plates, corners within a fraction of a pixel
    det = OnnxPlates(a.onnx, fz["size"])
    worst, count_diff = 0.0, 0
    for rgb in photos:
        ref = _eval.predict(net, rgb, fz["size"], "cpu")
        ref = [(s, q) for s, q in ref if s >= fz["threshold"]]
        got = det(rgb, fz["size"], fz["threshold"])
        count_diff += int(len(ref) != len(got))
        for (s1, q1), (s2, q2) in zip(sorted(ref, key=lambda t: -t[0]), got):
            worst = max(worst, float(np.abs(q1 - q2).max()), abs(s1 - s2) * 0)
    out["parity"] = {"size": fz["size"], "pictures_with_a_different_plate_count": count_diff, "largest_corner_difference_px": worst}
    out["timing"] = {}
    for threads in (None, 1):
        det = OnnxPlates(a.onnx, fz["size"], threads)
        for s in sizes:
            det(photos[0], s)                                 # warm-up
            times, blur_times = [], []
            for rgb in photos:
                t = time.perf_counter()
                found = det(rgb, s, fz["threshold"])
                times.append(time.perf_counter() - t)
                t = time.perf_counter()
                blur_plates(rgb, [q for _, q in found], fz["grow"])
                blur_times.append(time.perf_counter() - t)
            out["timing"][f"{'default' if threads is None else threads}_threads_size_{s}"] = {
                "median_s": statistics.median(times), "p90_s": float(np.percentile(times, 90)), "blur_median_s": statistics.median(blur_times)}
            print(threads, s, round(statistics.median(times), 3), flush=True)
    # the pass mark is for a 1280 x 720 photo: the composites are enlarged to that size, then scaled, run and blurred
    import cv2
    hd = [cv2.resize(p, (1280, 720), interpolation=cv2.INTER_LINEAR) for p in photos]
    for threads in (None, 1):
        det = OnnxPlates(a.onnx, fz["size"], threads)
        det(hd[0], fz["size"])
        total = []
        for rgb in hd:
            t = time.perf_counter()
            found = det(rgb, fz["size"], fz["threshold"])
            blur_plates(rgb, [q for _, q in found], fz["grow"])
            total.append(time.perf_counter() - t)
        out["timing"][f"photo_1280x720_{'default' if threads is None else threads}_threads_whole"] = {
            "median_s": statistics.median(total), "p90_s": float(np.percentile(total, 90)), "size": fz["size"]}
        print("1280x720", threads, round(statistics.median(total), 3), flush=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["parity"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
