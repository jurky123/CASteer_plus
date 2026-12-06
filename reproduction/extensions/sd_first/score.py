"""Paired dual-concept CLIP scores and template-cluster uncertainty."""

import argparse
import csv
import json
from pathlib import Path

import clip
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


@torch.inference_mode()
def main(root):
    manifests = sorted(
        root.glob("*/manifest.json"),
        key=lambda p: (p.parent.name != "base", p.parent.name),
    )
    if not manifests or manifests[0].parent.name != "base":
        raise ValueError("Baseline is required")
    model, pre = clip.load("ViT-B/32", device="cuda")
    txt = F.normalize(
        model.encode_text(clip.tokenize(["snoopy", "mickey"]).cuda()).float(), dim=-1
    )
    raw = []
    base = {}
    summary = []
    for manifest in manifests:
        rows = json.loads(manifest.read_text())
        by_kind = {}
        for kind in ("explicit", "preserve", "implicit", "mixed"):
            samples = sorted(
                (r for r in rows if r["kind"] == kind),
                key=lambda r: (r["template"], r["seed"]),
            )
            if not samples:
                continue
            images = []
            for row in samples:
                with Image.open(root / row["path"]) as im:
                    images.append(pre(im))
            emb = F.normalize(
                model.encode_image(torch.stack(images).cuda()).float(), dim=-1
            )
            scores = (emb @ txt.T).clamp_min(0) * 250
            method = manifest.parent.name
            ids = [(r["template"], r["seed"]) for r in samples]
            if method == "base":
                base[kind] = (ids, emb, scores)
            assert ids == base[kind][0] and len(ids) == len(set(ids)) == 16
            sim = (emb * base[kind][1]).sum(-1)
            for r, s, d in zip(samples, scores.tolist(), sim.tolist()):
                raw.append({**r, "snoopy": s[0], "mickey": s[1], "base_cos": d})
            by_kind[kind] = samples
            entry = dict(
                method=method,
                kind=kind,
                n=len(ids),
                snoopy=float(scores[:, 0].mean()),
                mickey=float(scores[:, 1].mean()),
                base_cos=float(sim.mean()),
            )
            for j, k in enumerate(("snoopy", "mickey")):
                delta = (scores - base[kind][2])[:, j].cpu().numpy()
                means = [
                    np.mean([d for (i, _), d in zip(ids, delta) if i == t])
                    for t in sorted({i for i, _ in ids})
                ]
                ci = np.quantile(
                    np.random.default_rng(17).choice(means, (4000, len(means))).mean(1),
                    [0.025, 0.975],
                )
                entry[k + "_delta"] = float(delta.mean())
                entry[k + "_low"], entry[k + "_high"] = ci
            summary.append(entry)
    for name, data in (("scores", summary), ("per_image", raw)):
        with (root / f"{name}.tsv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=data[0], delimiter="\t")
            w.writeheader()
            w.writerows(data)
    panel = Image.new("RGB", (5 * 144, (len(manifests) + 1) * 144), "white")
    draw = ImageDraw.Draw(panel)
    for i, kind in enumerate(("explicit", "preserve", "implicit", "mixed")):
        draw.text(((i + 1) * 144, 120), kind, fill="black")
    for j, m in enumerate(manifests, 1):
        draw.text((5, j * 144 + 65), m.parent.name, fill="black")
        for i, k in enumerate(("explicit", "preserve", "implicit", "mixed"), 1):
            path = next(
                r["path"]
                for r in raw
                if r["method"] == m.parent.name and r["kind"] == k
            )
            with Image.open(root / path) as im:
                panel.paste(im.resize((144, 144)), (i * 144, j * 144))
    panel.save(root / "examples.jpg", quality=92)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
