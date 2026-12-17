"""The held-out run. Made once, after tools/tune.py wrote the frozen settings and PROTOCOL.md was committed.

    python D:/github_work/gpu_run.py --name plate-corners-heldout -- python tools/evaluate.py --ccpd data/ccpd2020 \
        --sets data/sets/test --oi data/oi --weights weights --flags cache/test_flags.npy --out results/heldout.json

Refuses to run when the result file exists. Test sets:
  composite  1200 pictures made from CCPD2020 `test` photos on Open Images test backgrounds (0 to 4 plates, widths 12 to 260 px)
  native     the 5,006 CCPD2020 `test` photos as they are (one plate each)
  oi         Open Images test photos with plate boxes (another source, other countries) and photos a person marked plate-free
Each is reported in full and without the photos that have a near-twin in the training or tuning photos (`--flags`).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import _data
import _eval
import baseline_classic
from platecorners.score import ratio_ci

CLASSIC_PICTURES = 400


def pooled_by_width(recs_by_size, widths_by_size, n_boot=2000):
    """Recall by plate width at the input, with every input size's plates pooled; intervals over pictures."""
    edges = _eval.BIN_EDGES
    found = total = 0
    for recs, ws in zip(recs_by_size, widths_by_size):
        f, t = np.zeros((len(recs), len(edges) - 1)), np.zeros((len(recs), len(edges) - 1))
        for i, (r, w) in enumerate(zip(recs, ws)):
            for width, ok in zip(w, r["found"]):
                b = int(np.searchsorted(edges, width, side="right")) - 1
                f[i, b] += ok
                t[i, b] += 1
        found, total = found + f, total + t
    p, lo, hi = ratio_ci(found, total, n_boot, 1)
    rows = [{"from": edges[k], "to": edges[k + 1], "plates": int(total[:, k].sum()),
             "recall": None if total[:, k].sum() == 0 else {"value": float(p[k]), "low": float(lo[k]), "high": float(hi[k])}} for k in range(len(edges) - 1)]
    ok_from = None                                           # the first bin from which every later bin reaches 0.9
    for k in range(len(rows)):
        if all(r["recall"] is None or r["recall"]["value"] >= 0.9 for r in rows[k:]) and rows[k]["recall"] is not None:
            ok_from = rows[k]["from"]
            break
    return {"bins": rows, "smallest_width_from_which_recall_is_at_least_0.9": ok_from}


def cached(path: Path, make):
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(value))
    return value


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ccpd", type=Path, required=True)
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--oi", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--flags", type=Path, required=True, help="npy: one flag per CCPD test photo (sorted by name), true for near-twins")
    ap.add_argument("--frozen", type=Path, default=Path(__file__).resolve().parent.parent / "platecorners" / "frozen.json")
    ap.add_argument("--cache", type=Path, default=Path("cache/heldout"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", choices=["all"], default="all")
    ap.add_argument("--oi-side", choices=["test", "val"], default="test", help="val only for a trial run on tuning-side photos")
    a = ap.parse_args()
    if a.out.exists():
        print(f"{a.out} exists: the held-out run is made once. Nothing was run.", file=sys.stderr)
        return 1
    fz = json.loads(a.frozen.read_text(encoding="utf-8"))
    S, T, G, GB = fz["size"], fz["threshold"], fz["grow"], fz["grow_box"]
    print("frozen:", fz, flush=True)
    flags = np.load(a.flags)
    result = {"frozen": fz, "sizes": _eval.SIZES, "growths": _eval.GROWTHS}
    nets = {m: _eval.load_net(a.weights / f"{m}.pt") for m in ("a", "b")}

    # 1. composite pictures: both networks at every size
    gt, items, truths = _eval.composite_items(a.sets)
    keys = list(truths)
    clean = np.array([not any(flags[s] for s in g["source"]) for g in gt])
    comp = {"pictures": len(gt), "plates": sum(len(v) for v in truths.values()), "pictures_with_a_near_twin_source": int((~clean).sum()), "models": {}}
    shapes = None
    for m, net in nets.items():
        preds, shapes = cached(a.cache / f"composite_{m}.pkl", lambda: _eval.run_set(net, items, _eval.SIZES))
        by_size, recs_all, widths_all = {}, [], []
        for s in _eval.SIZES:
            recs = _eval.records(preds, truths, shapes, s, T)
            ws = _eval.widths_at_input(truths, shapes, s)
            recs_all.append(recs)
            widths_all.append(ws)
            by_size[str(s)] = {"full": _eval.analyse(recs, ws)}
            sel = lambda x: [v for v, c in zip(x, clean) if c]
            by_size[str(s)]["cleaned"] = _eval.analyse(sel(recs), sel(ws))
            print("composite", m, s, round(by_size[str(s)]["full"]["recall"]["value"], 3), flush=True)
        comp["models"][m] = {"by_size": by_size, "pooled_by_width": pooled_by_width(recs_all, widths_all)}
        if m == "a":                                         # the paired differences of the study
            idx = {s: i for i, s in enumerate(_eval.SIZES)}
            tot = lambda s: np.array([r["n_truth"] for r in recs_all[idx[s]]], float)
            fnd = lambda s: np.array([sum(r["found"]) for r in recs_all[idx[s]]], float)
            small = lambda s: np.array([sum(f for f, w in zip(r["found"], ws) if w < 24) for r, ws in zip(recs_all[idx[s]], widths_all[idx[s]])], float)
            # recall at S against recall at 640, both on the same pictures, plates of every width
            comp["models"][m]["paired_recall_difference_against_640"] = {
                str(s): {"difference": dict(zip(("value", "low", "high"), (float(x[0]) for x in ratio_ci(fnd(s), tot(s), 2000, 2, fnd(640), tot(640))[1])))} for s in _eval.SIZES if s != 640}
    comp["classic_baseline"] = None
    n = min(CLASSIC_PICTURES, len(gt))
    t0 = time.time()
    cl_preds = {}
    for g in gt[:n]:
        cl_preds[g["file"]] = {1280: baseline_classic.find(_data.read_rgb(a.sets / g["file"]))}
    ck = list(cl_preds)
    cl_recs = _eval.records(cl_preds, truths, shapes, 1280, 0.0, keys=ck)
    comp["classic_baseline"] = {"pictures": n, "seconds_per_picture": (time.time() - t0) / n,
                                "analysis": _eval.analyse(cl_recs, _eval.widths_at_input({k: truths[k] for k in ck}, shapes, 1280))}
    # the network on the same first 400 pictures, for the same comparison
    preds_a, _ = cached(a.cache / "composite_a.pkl", lambda: None)
    comp["same_pictures_as_baseline"] = _eval.analyse(_eval.records(preds_a, truths, shapes, S, T, keys=ck),
                                                      _eval.widths_at_input({k: truths[k] for k in ck}, shapes, S))
    result["composite"] = comp

    # 2. the CCPD2020 test photos as they are
    files, nitems, ntruths, _ = _eval.native_items(a.ccpd, "test")
    assert len(files) == len(flags), (len(files), len(flags))
    native = {"photos": len(files), "photos_with_a_near_twin": int(flags.sum()), "by_size": {}}
    sizes = sorted({320, 640, 1280, S})
    npreds, nshapes = cached(a.cache / "native_a.pkl", lambda: _eval.run_set(nets["a"], nitems, sizes))
    ok = ~flags
    for s in sizes:
        recs = _eval.records(npreds, ntruths, nshapes, s, T, growths=[0.0, G, GB])
        ws = _eval.widths_at_input(ntruths, nshapes, s)
        sel = lambda x: [v for v, c in zip(x, ok) if c]
        native["by_size"][str(s)] = {"full": _eval.analyse(recs, ws, growths=[0.0, G, GB]), "cleaned": _eval.analyse(sel(recs), sel(ws), growths=[0.0, G, GB])}
        print("native", s, round(native["by_size"][str(s)]["full"]["recall"]["value"], 3), flush=True)
    result["native"] = native

    # 3. Open Images test photos
    oi_plates = _data.oi_photos(a.oi, a.oi_side, "plates")
    oi_neg = _data.oi_photos(a.oi, a.oi_side, "verified_negative") + _data.oi_photos(a.oi, a.oi_side, "background")
    oitems, otruths = [], {}
    for i, c in oi_plates:
        rgb = _data.read_rgb(a.oi / "images" / c["file"])
        h, w = rgb.shape[:2]
        otruths[i] = [(b[0] * w, b[1] * h, b[2] * w, b[3] * h) for b in c["boxes"]]
        oitems.append((i, (lambda p=a.oi / "images" / c["file"]: _data.read_rgb(p))))
    ntr = {i: [] for i, _ in oi_neg}
    nitems2 = [(i, (lambda p=a.oi / "images" / c["file"]: _data.read_rgb(p))) for i, c in oi_neg]
    osizes = sorted({320, 640, 1024, S})
    result["open_images"] = {"photos_with_plates": len(oitems), "plates": sum(len(v) for v in otruths.values()),
                             "photos_without_plates": len(nitems2), "by_size": {}}
    for m in ("a", "b"):
        pp, ps = cached(a.cache / f"oi_plates_{m}.pkl", lambda: _eval.run_set(nets[m], oitems, osizes))
        pn, pns = cached(a.cache / f"oi_neg_{m}.pkl", lambda: _eval.run_set(nets[m], nitems2, osizes))
        for s in osizes:
            recs = _eval.records(pp, otruths, ps, s, T, growths=[0.0, G, GB], as_box=True)
            rneg = _eval.records(pn, ntr, pns, s, T, growths=[0.0], as_box=True)
            result["open_images"]["by_size"].setdefault(str(s), {})[m] = {
                "plate_photos": _eval.analyse(recs, _eval.widths_at_input(otruths, ps, s, as_box=True), growths=[0.0, G, GB]),
                "plate_free_photos": _eval.analyse(rneg, [[] for _ in rneg], growths=[0.0])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("written", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
