"""Tuning, on the tuning side only: the input size, the score threshold and the growth of the blurred quad.

    python D:/github_work/gpu_run.py --name plate-corners-tune -- python tools/tune.py --ccpd data/ccpd2020 --sets data/sets/tune \
        --weights weights --out results/tuning.json --frozen platecorners/frozen.json

Rules, as written in PROTOCOL.md:
  size       the smallest input size whose best F1 is within 0.01 of the best F1 over all sizes tried
  threshold  the score threshold with the best F1 at that size
  growth     the smallest growth (fraction of the quad's height) at which at least 98 per cent of the plates that were found
             are fully inside the blur; the same rule is applied to the bounding box of each quad, for the box blur
All of it on the 500 composite pictures made from the CCPD2020 `val` photos on Open Images validation backgrounds.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import _eval
from platecorners.score import match

THRESHOLDS = [round(x, 2) for x in np.arange(0.1, 0.75, 0.05)]
COVER_RULE = 0.98
F1_SLACK = 0.01


def f1_table(preds, truths, keys, size):
    rows = []
    for t in THRESHOLDS:
        tp = fp = fn = 0
        for k in keys:
            kept = [(s, q) for s, q in preds[k][size] if s >= t]
            flags, which, _ = match(kept, truths[k])
            tp += sum(flags)
            fp += len(kept) - sum(flags)
            fn += len(truths[k]) - sum(flags)
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append({"threshold": t, "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["a", "b"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frozen", type=Path)
    ap.add_argument("--ccpd", type=Path)
    a = ap.parse_args()
    gt, items, truths = _eval.composite_items(a.sets)
    keys = list(truths)
    out = {"pictures": len(keys), "plates": sum(len(v) for v in truths.values()), "sizes": _eval.SIZES, "models": {}}
    for name in a.models:
        net = _eval.load_net(a.weights / f"{name}.pt")
        t0 = time.time()
        preds, shapes = _eval.run_set(net, items, _eval.SIZES)
        print(name, "predicted in", round(time.time() - t0), "s", flush=True)
        per_size = {s: f1_table(preds, truths, keys, s) for s in _eval.SIZES}
        best = {s: max(rows, key=lambda r: r["f1"]) for s, rows in per_size.items()}
        top = max(b["f1"] for b in best.values())
        size = min(s for s in _eval.SIZES if best[s]["f1"] >= top - F1_SLACK)
        threshold = best[size]["threshold"]
        recs = _eval.records(preds, truths, shapes, size, threshold)
        full = _eval.analyse(recs, _eval.widths_at_input(truths, shapes, size), n_boot=1000)
        grow = next((g for g in _eval.GROWTHS if (full["coverage"][str(g)]["covered_of_found"] or {"value": 0})["value"] >= COVER_RULE), _eval.GROWTHS[-1])
        grow_box = next((g for g in _eval.GROWTHS if (full["coverage"][str(g)]["box_covered_of_found"] or {"value": 0})["value"] >= COVER_RULE), _eval.GROWTHS[-1])
        out["models"][name] = {"f1_by_size_and_threshold": {str(s): r for s, r in per_size.items()},
                               "best_by_size": {str(s): b for s, b in best.items()},
                               "chosen": {"size": size, "threshold": threshold, "grow": grow, "grow_box": grow_box},
                               "at_chosen": full}
        print(name, out["models"][name]["chosen"], flush=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    if a.frozen:
        c = out["models"][a.models[0]]["chosen"]
        a.frozen.write_text(json.dumps({"state": "tuned on the 500 composite tuning pictures, see results/tuning.json", "model": a.models[0], **c}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
