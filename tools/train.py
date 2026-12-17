"""Train the plate network on made-up multi-plate pictures (see platecorners/synth.py).

    python D:/github_work/gpu_run.py --name plate-corners-a -- python tools/train.py --name a --ccpd data/ccpd2020 --oi data/oi \
        --out weights --iters 12000 --batch 32 --canvas 640 384 --widths 8 240

Only the CCPD2020 `train` split and the Open Images `val` backgrounds marked `train` are used. The picture for step i is
a function of (seed, i), so a run that is stopped and resumed sees the same pictures.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import _data
from platecorners.net import PlateNet, focal_loss, offset_loss
from platecorners.synth import compose, make_targets

COUNTS = [0, 1, 2, 3, 4]
COUNT_P = [0.12, 0.38, 0.25, 0.15, 0.10]


def quiet_threads(_):
    cv2.setNumThreads(1)                                         # six workers already use the cores


class Pictures(Dataset):
    def __init__(self, sources, backgrounds, steps: int, canvas, widths, seed: int, start: int = 0):
        self.sources, self.paths, self.steps = sources, backgrounds, steps
        self.canvas, self.widths, self.seed, self.start = tuple(canvas), tuple(widths), seed, start
        self.cache: dict[int, np.ndarray] = {}

    def __len__(self):
        return self.steps

    def photo(self, i):
        if i not in self.cache:
            self.cache[i] = _data.read_rgb(self.paths[i])
            if len(self.cache) > 150:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.start + i])
        n = int(rng.choice(COUNTS, p=COUNT_P))
        free = int(rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))
        bg = [self.photo(int(rng.integers(len(self.paths))))]
        img, quads, _ = compose(rng, self.canvas, self.sources, bg, n, free, self.widths, augment=True)
        if rng.random() < 0.5:                                   # the test pictures are JPEG files
            ok, enc = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]
        heat, off, weight = make_targets(quads, img.shape[:2])
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))), torch.from_numpy(heat), torch.from_numpy(off), torch.from_numpy(weight)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ccpd", type=Path, required=True)
    ap.add_argument("--oi", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--canvas", type=int, nargs=2, default=[640, 384])
    ap.add_argument("--widths", type=float, nargs=2, default=[8, 240])
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sources, _, _ = _data.ccpd_sources(a.ccpd, "train")
    bgs = _data.backgrounds(a.oi, "val", "train")
    print(f"{len(sources)} CCPD train photos, {len(bgs)} backgrounds", flush=True)
    device = "cuda"
    net = PlateNet().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    state = a.out / f"{a.name}.state.pt"
    done, log = 0, []
    if state.exists():
        s = torch.load(state, map_location=device)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); done, log = s["done"], s["log"]
        print("resumed at", done, flush=True)
    warm = 300
    lr_at = lambda it: a.lr * min(1, (it + 1) / warm) * (0.5 * (1 + math.cos(math.pi * it / a.iters)) * 0.98 + 0.02)
    data = Pictures(sources, bgs, (a.iters - done) * a.batch, a.canvas, a.widths, a.seed, start=done * a.batch)
    loader = DataLoader(data, batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=True, persistent_workers=True, drop_last=True, worker_init_fn=quiet_threads)
    t0, acc = time.time(), np.zeros(2)
    net.train()
    for step, (img, heat, off, weight) in enumerate(loader, start=done):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        img = (img.to(device, non_blocking=True).float() / 255).contiguous(memory_format=torch.channels_last)
        heat, off, weight = heat.to(device), off.to(device), weight.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p_heat, p_off = net(img, raw=True)
        l_heat, l_off = focal_loss(p_heat, heat), offset_loss(p_off, off, weight)
        loss = l_heat + l_off
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        acc += [l_heat.item(), l_off.item()]
        if (step + 1) % 100 == 0:
            log.append({"step": step + 1, "heat": acc[0] / 100, "offset": acc[1] / 100, "seconds": time.time() - t0})
            print(log[-1], flush=True)
            acc[:] = 0
        if (step + 1) % 1000 == 0 or step + 1 == a.iters:
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "done": step + 1, "log": log}, state)
    torch.save({"net": net.state_dict(), "canvas": a.canvas, "widths": a.widths, "iters": a.iters, "batch": a.batch}, a.out / f"{a.name}.pt")
    (a.out / f"{a.name}.log.json").write_text(json.dumps(log), encoding="utf-8")
    print("done", time.time() - t0, "seconds", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
