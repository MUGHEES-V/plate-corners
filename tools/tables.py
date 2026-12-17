"""Print the README's tables and the pass marks from the files in results/, so that no figure is typed by hand.

    python tools/tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ci(v, pct=True, digits=1):
    if v is None:
        return "none"
    f = (lambda x: f"{100 * x:.{digits}f}") if pct else (lambda x: f"{x:.3f}")
    return f"{f(v['value'])}{'%' if pct else ''} ({f(v['low'])} to {f(v['high'])})"


def main() -> int:
    global R
    import sys
    if len(sys.argv) > 1:                 # a folder of result files, for a trial on stand-in output
        R = Path(sys.argv[1])
    h = load("heldout.json")
    tune = load("tuning.json")
    cpu = load("cpu.json")
    leak = load("leakage.json")
    if h is None:
        print("results/heldout.json does not exist yet")
        return 1
    fz = h["frozen"]
    S, T, G, GB = fz["size"], fz["threshold"], fz["grow"], fz["grow_box"]
    comp, nat, oi = h["composite"], h["native"], h["open_images"]
    A = comp["models"]["a"]["by_size"]
    print(f"Frozen settings: input size {S}, score threshold {T}, growth {G} of the quad's height (box blur {GB}).\n")

    print("### Composite test pictures, network A\n")
    print("| Set | Pictures | Plates | Recall, all | Recall, 24 px or wider at the input | Precision | False positives per picture |\n|---|---|---|---|---|---|---|")
    for part in ("full", "cleaned"):
        a = A[str(S)][part]
        print(f"| {part} | {a['pictures']} | {a['plates']} | {ci(a['recall'])} | {ci(a['recall_width_at_least_24'])} | {ci(a['precision'])} | {a['false_positives_per_picture']['value']:.3f} |")

    print("\n### CCPD2020 test photos as they are, network A\n")
    print("| Input size | Set | Photos | Recall | Precision | Median corner error (fraction of plate width) |\n|---|---|---|---|---|---|")
    for s, v in nat["by_size"].items():
        for part in ("full", "cleaned"):
            a = v[part]
            print(f"| {s} | {part} | {a['pictures']} | {ci(a['recall'])} | {ci(a['precision'])} | {a['corner_error_median']:.4f} |")

    print("\n### Input size: the same weights at different sizes, composite test pictures, full set\n")
    print("| Input size | A recall, all | A recall, under 24 px | A recall, 24 px or wider | B recall, all | B recall, under 24 px | B recall, 24 px or wider |\n|---|---|---|---|---|---|---|")
    Bm = comp["models"]["b"]["by_size"]
    for s in h["sizes"]:
        a, b = A[str(s)]["full"], Bm[str(s)]["full"]
        print(f"| {s} | {ci(a['recall'])} | {ci(a['recall_width_under_24'])} | {ci(a['recall_width_at_least_24'])} | {ci(b['recall'])} | {ci(b['recall_width_under_24'])} | {ci(b['recall_width_at_least_24'])} |")
    print("\nPaired difference in recall against input size 640, network A (all plates):\n")
    for s, v in comp["models"]["a"]["paired_recall_difference_against_640"].items():
        d = v["difference"]
        print(f"- {s}: {100 * d['value']:+.1f} points ({100 * d['low']:+.1f} to {100 * d['high']:+.1f})")

    for m in ("a", "b"):
        pw = comp["models"][m]["pooled_by_width"]
        print(f"\n### Recall by plate width at the input, all input sizes pooled, network {m.upper()}\n")
        print("| Width at the input (px) | Plates | Recall |\n|---|---|---|")
        for r in pw["bins"]:
            to = "and wider" if r["to"] > 1e6 else f"to {r['to']}"
            print(f"| {r['from']} {to} | {r['plates']} | {ci(r['recall'])} |")
        print(f"\nSmallest width from which recall stays at least 0.9: {pw['smallest_width_from_which_recall_is_at_least_0.9']}")

    print("\n### Coverage after growth, composite test pictures, full set, network A at the frozen size\n")
    print("| Growth (fraction of height) | Found plates fully covered, quad | Found plates fully covered, box | Photo blurred, quad (pictures with plates) | Photo blurred, box (pictures with plates) |\n|---|---|---|---|---|")
    cov = A[str(S)]["full"]["coverage"]
    for g, v in cov.items():
        print(f"| {g} | {ci(v['covered_of_found'])} | {ci(v['box_covered_of_found'])} | {100 * v['blurred_share_quad_pictures_with_plates']:.2f}% | {100 * v['blurred_share_box_pictures_with_plates']:.2f}% |")

    print("\n### Open Images test photos (another source), boxes\n")
    print("| Input size | Network | Plates | Recall | Recall, 24 px or wider | Precision (lower bound) | False positives per plate-free photo |\n|---|---|---|---|---|---|---|")
    for s, v in oi["by_size"].items():
        for m in ("a", "b"):
            p, n = v[m]["plate_photos"], v[m]["plate_free_photos"]
            print(f"| {s} | {m.upper()} | {p['plates']} | {ci(p['recall'])} | {ci(p['recall_width_at_least_24'])} | {ci(p['precision'])} | {n['false_positives_per_picture']['value']:.3f} ({n['pictures']} photos) |")

    cl, same = comp["classic_baseline"], comp["same_pictures_as_baseline"]
    print(f"\n### Classic baseline, first {cl['pictures']} composite pictures\n")
    print(f"Classic finder: recall {ci(cl['analysis']['recall'])}, precision {ci(cl['analysis']['precision'])}, {cl['seconds_per_picture']:.2f} s per picture. "
          f"Network A on the same pictures: recall {ci(same['recall'])}, precision {ci(same['precision'])}.")
    if cpu:
        print("\n### Time on the processor (tuning pictures)\n")
        print(f"{cpu['processor']}; onnxruntime {cpu['onnxruntime']}; {cpu['photos']} tuning composites, each 1280 x 720. The last two rows are the whole job (scaling, network, decoding, blur) at the frozen size.\n")
        print("| Threads, input size | Median seconds | 90th percentile | Blur, median |\n|---|---|---|---|")
        for k, v in cpu["timing"].items():
            print(f"| {k} | {v['median_s']:.3f} | {v['p90_s']:.3f} | {v['blur_median_s']:.3f} |" if 'blur_median_s' in v else f"| {k} | {v['median_s']:.3f} | {v['p90_s']:.3f} | included |")
        print(f"\nONNX against PyTorch at {cpu['parity']['size']}: {cpu['parity']['pictures_with_a_different_plate_count']} pictures with a different plate count, largest corner difference {cpu['parity']['largest_corner_difference_px']:.3f} px")
    if leak:
        print("\n### Near-twins\n")
        print(json.dumps({k: v for k, v in leak.items() if k != "histogram_of_largest_similarity"}, indent=1))

    # pass marks
    a = A[str(S)]["full"]
    n1 = nat["by_size"][str(S)]
    covq = cov[str(G)]
    box_cost = cov[str(GB)]["blurred_share_box_pictures_with_plates"]
    d = comp["models"]["a"]["paired_recall_difference_against_640"]["1280"]["difference"]
    pooled = comp["models"]["a"]["pooled_by_width"]["smallest_width_from_which_recall_is_at_least_0.9"]
    clean_gap = abs(a["recall_width_at_least_24"]["value"] - A[str(S)]["cleaned"]["recall_width_at_least_24"]["value"])
    nat_gap = abs(n1["full"]["recall"]["value"] - n1["cleaned"]["recall"]["value"])
    ois = oi["by_size"][str(S)]["a"]
    marks = [
        ("1 composite, plates 24 px or wider: recall and precision at least 0.95", a["recall_width_at_least_24"]["value"] >= 0.95 and a["precision"]["value"] >= 0.95),
        ("2 CCPD2020 test photos: recall at least 0.98, precision at least 0.95", n1["full"]["recall"]["value"] >= 0.98 and n1["full"]["precision"]["value"] >= 0.95),
        ("3 covered share of found at least 0.95, and quad blur cheaper than box blur", covq["covered_of_found"]["value"] >= 0.95 and covq["blurred_share_quad_pictures_with_plates"] < box_cost),
        ("4 growth adds at least 10 points of covered share", covq["covered_of_found"]["value"] - cov["0.0"]["covered_of_found"]["value"] >= 0.10),
        ("5 recall at 1280 at least 5 points above 640, interval above zero", d["value"] >= 0.05 and d["low"] > 0),
        ("6 recall stays at least 0.9 from a width of at most 32 px", pooled is not None and pooled <= 32),
        ("7 cleaned against full recall within 0.01, composite and native", clean_gap <= 0.01 and nat_gap <= 0.01),
        ("8 Open Images: recall 0.5 for plates 24 px or wider, at most 0.10 false positives per plate-free photo",
         ois["plate_photos"]["recall_width_at_least_24"] is not None and ois["plate_photos"]["recall_width_at_least_24"]["value"] >= 0.5 and ois["plate_free_photos"]["false_positives_per_picture"]["value"] <= 0.10),
        ("9 median time at most 1.0 s with the blur, ONNX agrees with PyTorch",
         bool(cpu) and (cpu["timing"]["photo_1280x720_default_threads_whole"]["median_s"]) <= 1.0
         and cpu["parity"]["pictures_with_a_different_plate_count"] == 0 and cpu["parity"]["largest_corner_difference_px"] <= 0.5),
        ("10 classic baseline at least 30 points below", same["recall"]["value"] - cl["analysis"]["recall"]["value"] >= 0.30),
    ]
    print("\n### Pass marks\n")
    for name, ok in marks:
        print(f"- mark {name}: {'met' if ok else 'MISSED'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
