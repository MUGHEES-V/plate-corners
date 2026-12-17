"""Draw the two charts for media/ from results/heldout.json.

    python tools/figures.py --out media

1. Recall against plate width at the input, with the same weights run at several input sizes (the pooled bins), and
   recall against input size for the two networks.
2. Share of found plates fully covered against growth, quad blur and box blur.
Everything drawn comes from the result file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, GREY = "#1f5fa8", "#d9730d", "#666666"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    h = json.loads((a.results / "heldout.json").read_text(encoding="utf-8"))
    S = h["frozen"]["size"]
    comp = h["composite"]["models"]
    a.out.mkdir(parents=True, exist_ok=True)

    fig, (l, r) = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, colour in (("a", BLUE), ("b", ORANGE)):
        sizes = h["sizes"]
        v = [comp[name]["by_size"][str(s)]["full"]["recall"] for s in sizes]
        r.plot(sizes, [x["value"] for x in v], marker="o", color=colour, label=f"network {name.upper()}")
        r.fill_between(sizes, [x["low"] for x in v], [x["high"] for x in v], color=colour, alpha=0.15, linewidth=0)
    r.axvline(S, color=GREY, linestyle=":", linewidth=1)
    r.set_xscale("log", base=2)
    r.set_xticks(h["sizes"], [str(s) for s in h["sizes"]], rotation=45)
    r.set_xlabel("input size (long side, px)"); r.set_ylabel("recall"); r.set_ylim(0, 1.02)
    r.set_title("Recall against input size"); r.legend(frameon=False, loc="lower right")
    bins = comp["a"]["pooled_by_width"]["bins"]
    xs = [(b["from"] + min(b["to"], b["from"] * 1.5 + 8)) / 2 for b in bins]
    l.errorbar(range(len(bins)), [b["recall"]["value"] for b in bins],
               yerr=[[b["recall"]["value"] - b["recall"]["low"] for b in bins], [b["recall"]["high"] - b["recall"]["value"] for b in bins]],
               color=BLUE, marker="o", capsize=3)
    l.set_xticks(range(len(bins)), [str(b["from"]) for b in bins], rotation=45)
    l.axhline(0.9, color=GREY, linestyle=":", linewidth=1)
    l.set_xlabel("plate width at the input (px, start of bin)"); l.set_ylabel("recall"); l.set_ylim(0, 1.02)
    l.set_title("Network A: recall by plate width, all sizes pooled")
    for ax in (l, r):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(a.out / "recall_by_size.jpg", dpi=110, pil_kwargs={"quality": 88})
    plt.close(fig)

    cov = comp["a"]["by_size"][str(S)]["full"]["coverage"]
    gs = [float(g) for g in cov]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for key, colour, label in (("covered_of_found", BLUE, "quad blur"), ("box_covered_of_found", ORANGE, "box blur")):
        v = list(cov.values())
        ax.plot(gs, [x[key]["value"] for x in v], marker="o", color=colour, label=label)
        ax.fill_between(gs, [x[key]["low"] for x in v], [x[key]["high"] for x in v], color=colour, alpha=0.15, linewidth=0)
    ax.axhline(0.98, color=GREY, linestyle=":", linewidth=1)
    ax.set_xlabel("growth (fraction of plate height)"); ax.set_ylabel("found plates fully covered"); ax.set_ylim(0, 1.02)
    ax.set_title("Fully covered share against growth"); ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(a.out / "coverage_by_growth.jpg", dpi=110, pil_kwargs={"quality": 88})
    print("charts written to", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
