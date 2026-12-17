"""Break the code on purpose, one line at a time, and check that the tests notice.

Each mutant is a small wrong edit to a copy of the package. The test suite is run against that copy. A mutant
is caught when at least one test fails. A mutant that survives is a hole in the tests.

    python tools/mutants.py            # exit code 0 when every mutant is caught
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (file, text to find, text to put in its place, what the mistake is)
MUTANTS = [
    ('geometry.py', 'q = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]), kind="stable")]', 'q = p[np.argsort(-np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]), kind="stable")]',
     'the corners go round the wrong way'),
    ('geometry.py', 'np.argsort(-length, kind="stable")[:2]', 'np.argsort(length, kind="stable")[:2]', 'the start is taken from the short edges'),
    ('geometry.py', 'k = max(np.argsort', 'k = min(np.argsort', 'a plate read upside down gets the order of a plate read upright'),
    ('geometry.py', 'return np.roll(q, -int(k), axis=0)', 'return q', 'the first corner is wherever the angle sort began'),
    ('geometry.py', 'np.dot(y, np.roll(x, -1)))) / 2', 'np.dot(y, np.roll(x, -1))))', 'the area is twice too large'),
    ('geometry.py', 'np.linalg.norm(q[2] - q[3])) / 2\n\n\ndef height', 'np.linalg.norm(q[1] - q[0])) / 2\n\n\ndef height', 'the width ignores the bottom edge'),
    ('geometry.py', 'return float(inter / (aa + ab - inter)) if inter > 0 else 0.0', 'return float(inter / min(aa, ab)) if inter > 0 else 0.0',
     'overlap is divided by the smaller quad'),
    ('geometry.py', '(b[3] - b[1]) - inter', '(b[3] - b[1])', 'box overlap forgets to take the shared part off the union'),
    ('geometry.py', 'return fraction * height(quad)', 'return fraction * width(quad)', 'growth follows the width, not the height'),
    ('geometry.py', 'if r >= 0.5:', 'if False:', 'quads are never grown'),
    ('geometry.py', 'bx0, by0, bx1, by1 = x0 - r, y0 - r, x1 + r, y1 + r', 'bx0, by0, bx1, by1 = x0, y0, x1, y1', 'boxes are never grown'),
    ('geometry.py', 'r = grow_radius(q, fraction) + extra_px', 'r = extra_px', 'the growth fraction is ignored'),
    ('geometry.py', 'return not bool((local.astype(bool) & ~blurred[oy:ey, ox:ex]).any())', 'return not bool((local.astype(bool) & ~blurred[oy:ey, ox:ex]).all())',
     'a plate counts as covered when only one of its pixels is'),
    ('decode.py', 'centre = np.array([(x + 0.5) * STRIDE, (y + 0.5) * STRIDE])', 'centre = np.array([x * STRIDE, y * STRIDE])', 'cell centres are half a cell off'),
    ('decode.py', 'offsets[:, y, x].reshape(4, 2)', 'offsets[:, y, x].reshape(2, 4).T', 'the eight offsets are read as x then y'),
    ('decode.py', 'if all(quad_iou(quad, other) < nms_iou for _, other in kept):', 'if True:', 'two peaks on one plate give two plates'),
    ('decode.py', '& (heat >= threshold)', '& (heat >= 0)', 'the score threshold is ignored'),
    ('decode.py', 'q = order_corners(quad)', 'q = quad', 'a twisted quad keeps its order'),
    ('ccpd.py', 'quad = np.array([lt, rt, rb, lb], dtype=np.float64)', 'quad = np.array([rb, lb, lt, rt], dtype=np.float64)', 'the corners keep the order of the file name'),
    ('ccpd.py', 'if len(fields) != 7:', 'if len(fields) < 5:', 'short names are let through'),
    ('infer.py', 'scale = size / max(h, w)', 'scale = size / min(h, w)', 'the shorter side is scaled to the input size'),
    ('infer.py', 'canvas = np.full((ph, pw, 3), PAD_VALUE, np.float32)', 'canvas = np.zeros((ph, pw, 3), np.float32)', 'the padding is black, not grey'),
    ('infer.py', 'ph, pw = -(-nh // MULTIPLE) * MULTIPLE, -(-nw // MULTIPLE) * MULTIPLE', 'ph, pw = nh, nw', 'the input is not padded to a multiple of 32'),
    ('infer.py', 'return [(s, q / scale) for s, q in tidy(decode(heat, offsets, t))]', 'return [(s, q) for s, q in tidy(decode(heat, offsets, t))]',
     'quads are left in the network input\'s pixels'),
    ('synth.py', 'heat[0, cj, ci] = 1.0', 'heat[0, cj, ci] = 0.99', 'the plate centre is not marked as a peak'),
    ('synth.py', 'centre = np.array([(i + 0.5) * STRIDE, (j + 0.5) * STRIDE])', 'centre = np.array([i * STRIDE, j * STRIDE])', 'training offsets are measured from the cell corner'),
    ('synth.py', 'quads.append(quad + [px, py])', 'quads.append(quad + [px, 0])', 'the label ignores where the window was pasted vertically'),
    ('synth.py', 'if any(rect[0] < r[2] and r[0] < rect[2] and rect[1] < r[3] and r[1] < rect[3] for r in placed):', 'if False:', 'windows may cover each other'),
    ('synth.py', 'lo_x, hi_x = 2 - quad[:, 0].min(), cw - 2 - quad[:, 0].max()', 'lo_x, hi_x = 2 - quad[:, 0].min(), cw + 40 - quad[:, 0].max()', 'a plate may be cut by the canvas edge'),
    ('synth.py', 's = (target_width / full_w) if target_width', 's = (full_w / target_width) if target_width', 'plates come out at the wrong width'),
    ('synth.py', '* [nw / crop.shape[1], nh / crop.shape[0]]', '* [nh / crop.shape[0], nw / crop.shape[1]]', 'the label scale swaps width and height'),
    ('score.py', 'if best >= 0 and best_iou >= iou_min:', 'if best >= 0:', 'any overlap counts as a match'),
    ('score.py', '            taken[best] = True\n', '            pass\n', 'a plate can be matched twice'),
    ('score.py', 'key=lambda i: -preds[i][0])', 'key=lambda i: i)', 'predictions are matched in the order given, not strongest first'),
    ('score.py', 'return float(d / max(width(truth), 1e-9))', 'return float(d)', 'corner error is in pixels, not a fraction of the plate'),
    ('score.py', 'kept = [(s, q) for s, q in preds if s >= threshold]', 'kept = list(preds)', 'the threshold is ignored when counting'),
    ('score.py', 'np.nanpercentile(draws, [2.5, 97.5], axis=0)\n        return point', 'np.nanpercentile(draws, [25, 75], axis=0)\n        return point', 'the interval is the middle half'),
    ('blur.py', 'sigma = max(MIN_SIGMA, SIGMA_OF_HEIGHT * height(q))', 'sigma = MIN_SIGMA / 10', 'the blur is far too weak'),
    ('blur.py', 'keep = mask[b:d, a:c, None]', 'keep = np.ones((d - b, c - a, 1), bool)', 'everything around the plate is blurred too'),
    ('blur.py', 'mask = region(quads, rgb.shape, grow, as_box=as_box)', 'mask = region(quads, rgb.shape, grow, as_box=False)', 'the box option does nothing'),
    ('cli.py', 'if args.fail_if_none:', 'if False:', 'no plate is not reported as exit code 3'),
    ('cli.py', 'ImageOps.exif_transpose(im)', 'im', 'a photo stored on its side stays there'),
    ('cli.py', 'if not 0 < threshold <= 1 or size < 64 or grow < 0:', 'if False:', 'bad settings are let through'),
    ('cli.py', 'return 2 if e.code not in (0, None) else 0', 'return 0', 'a bad command line looks like success'),
    ('cli.py', 'out, _ = blur_plates(rgb, [q for _, q in plates], grow, as_box=args.box)', 'out, _ = blur_plates(rgb, [q for _, q in plates], 0.0, as_box=args.box)', 'the growth is not used'),
    ('net.py', 'neg_w = (1 - target) ** 4', 'neg_w = 1.0', 'cells near a plate are punished as hard as the rest'),
    ('net.py', 'err = (pred.float() - target).abs().sum(1)', 'err = (pred.float() - target).abs().sum(1) * 0', 'the corner offsets are not trained'),
]


def run_tests(package_parent: Path) -> bool:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(package_parent), str(ROOT / "tests"), str(ROOT / "tools")])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(ROOT / "tests"),
                           "--rootdir", str(package_parent), "-c", os.devnull],
                          cwd=package_parent, env=env, capture_output=True, text=True)
    return done.returncode == 0


def main() -> int:
    survivors = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clean = tmp / "clean"
        shutil.copytree(ROOT / "platecorners", clean / "platecorners", ignore=shutil.ignore_patterns("__pycache__"))
        if not run_tests(clean):
            print("the tests fail on the unbroken copy; nothing can be concluded")
            return 2
        for n, (name, find, put, what) in enumerate(MUTANTS, start=1):
            work = tmp / f"m{n}"
            shutil.copytree(clean / "platecorners", work / "platecorners", ignore=shutil.ignore_patterns("__pycache__"))
            path = work / "platecorners" / name
            text = path.read_text(encoding="utf-8")
            if text.count(find) != 1:
                print(f"{n:2d}. NOT APPLIED ({name}): the text to change was found {text.count(find)} times: {what}")
                survivors.append(what)
                continue
            path.write_text(text.replace(find, put), encoding="utf-8")
            caught = not run_tests(work)
            print(f"{n:2d}. {'caught  ' if caught else 'SURVIVED'} {name}: {what}", flush=True)
            if not caught:
                survivors.append(what)
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
