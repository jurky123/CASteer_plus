"""Single-device paired timing and a separate native-trajectory diagnostic (no intervention)."""

import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .design import CASES, N, R, path_for, save, source
from .render import Generator


def check(images, method, i, kind, prompt):
    reference = path_for(source(method, prompt), i, kind)
    diffs = []
    for j, im in enumerate(images):
        with Image.open(reference / f"{j}.png") as ref:
            delta = np.abs(
                np.asarray(im, dtype=np.int16) - np.asarray(ref, dtype=np.int16)
            )
            diffs.append([int(delta.max()), float(delta.mean())])
    return diffs


def timing(g):
    cases = [
        c for c in CASES if c[0] in (0, 4) and c[1] in ("mixed", "implicit", "retain")
    ]
    methods = [
        "base",
        "casteer",
        "map.off.Q",
        "map.old.Q",
        "map.hybrid.Q",
        "map.hybrid.filter",
    ]
    for m in methods:
        g.generate(m, "a dog beside a chair", [9910 + j for j in range(N)])
    rows = []
    for n, (i, k, prompt, seeds) in enumerate(cases):
        for m in methods[n:] + methods[:n]:
            g.c.cache.clear()
            torch.cuda.synchronize()
            start = time.perf_counter()
            images, meta = g.generate(m, prompt, seeds)
            elapsed = time.perf_counter() - start
            delta = check(images, m, i, k, prompt)
            rows.append(
                {
                    "method": m,
                    "template": i,
                    "kind": k,
                    "batch": N,
                    "calls": meta["calls"],
                    "device": meta["device"],
                    "pipeline_seconds": meta["seconds"],
                    "seconds": elapsed,
                    "seconds_per_image": elapsed / N,
                    "max_pixel_change": max(d[0] for d in delta),
                    "mean_pixel_change": np.mean([d[1] for d in delta]),
                }
            )
        print("timing", i, k, flush=True)
    save(R / "timing.json", rows)


def trace(g):
    # Use native x from the same seed. Measure alternative edits locally and return it verbatim.
    c = g.c
    maps = defaultdict(list)
    out = R / "trace"
    out.mkdir(exist_ok=True)

    def collect(key, x, proj, gate):
        assert gate.shape == proj.shape and len(x) == N
        b, s, _ = proj.shape
        side = int(s**0.5)
        pair = torch.cat(
            [
                proj,
                proj * gate,
                gate,
                (proj > 0).float(),
                ((proj > 0) & (gate > 0)).float(),
            ],
            dim=-1,
        )
        val = pair.mean(1)
        totals.append(val)
        if kind == "mixed":
            fields = pair[:, :, :3].permute(0, 2, 1).reshape(b, 3, side, side)
            maps[side].append(fields)

    c.trace = collect
    # Spatial.project has registered hooks referring to self, so replace the bound method here.
    project = c.project

    def identity(x, key, gate):
        project(x, key, gate)
        return x

    c.project = identity
    rows = []
    for i, kind, prompt, seeds in CASES:
        maps.clear()
        totals = []
        images, meta = g.generate("map.hybrid.Q", prompt, seeds)
        delta = check(images, "base", i, kind, prompt)
        assert len(totals) == 816
        a = torch.stack(totals, 0).mean(0).cpu().numpy()
        for j, (raw, edited, gate, pos, both) in enumerate(a.tolist()):
            rows.append(
                {
                    "template": i,
                    "kind": kind,
                    "draw": j,
                    "seed": seeds[j],
                    "route": meta["route"],
                    "projection": raw,
                    "gated_projection": edited,
                    "ratio": edited / max(raw, 1e-8),
                    "mean_gate": gate,
                    "positive_fraction": pos,
                    "active_fraction": both,
                    "max_pixel_change": delta[j][0],
                    "mean_pixel_change": delta[j][1],
                }
            )
        if kind == "mixed":
            z = (
                sum(
                    F.interpolate(
                        torch.stack(v).sum(0),
                        (64, 64),
                        mode="bilinear",
                        align_corners=False,
                    )
                    for v in maps.values()
                )
                / 816
            )
            np.save(out / f"mixed_{i:02}.npy", z.cpu().numpy())
        print("trace", i, kind, "pixel change", max(d[0] for d in delta), flush=True)
    save(R / "trace.json", rows)
    c.trace = None
    c.project = project


@torch.inference_mode()
def main(*args):
    g = Generator()
    if "timing" in args or not args:
        timing(g)
    if "trace" in args or not args:
        trace(g)
