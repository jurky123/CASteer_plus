"""Score matched image variations with OpenAI CLIP and template-cluster bootstraps."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import clip
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F


@torch.inference_mode()
def evaluate(root):
    rows = json.loads((root / "manifest.json").read_text())
    model, pre = clip.load("ViT-B/32", device="cuda")
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["concept"]].append(row)
    feats = {}
    summary = []
    details = []
    for (method, concept), items in groups.items():
        items.sort(key=lambda r: (r["template"], r["seed"]))
        chunks = []
        for i in range(0, len(items), 16):
            images = []
            for row in items[i : i + 16]:
                with Image.open(root / row["path"]) as im:
                    images.append(pre(im))
            chunks.append(
                F.normalize(
                    model.encode_image(torch.stack(images).cuda()).float(), dim=-1
                )
            )
        feats[method, concept] = torch.cat(chunks)
    for (method, concept), items in groups.items():
        f = feats[method, concept]
        b = feats["base", concept]
        assert [(r["template"], r["seed"]) for r in items] == [
            (r["template"], r["seed"]) for r in groups["base", concept]
        ]
        txt = F.normalize(
            model.encode_text(clip.tokenize([concept]).cuda()).float(), dim=-1
        )
        score = (f @ txt.T).clamp_min(0).flatten() * 250
        diff = score - (b @ txt.T).clamp_min(0).flatten() * 250
        sim = (b * f).sum(-1)
        cluster = defaultdict(list)
        for row, d, sc, dr in zip(items, diff.tolist(), score.tolist(), sim.tolist()):
            cluster[row["template"]].append(d)
            details.append({**row, "cs": sc, "cs_delta": d, "paired_image_cos": dr})
        means = np.array([np.mean(x) for x in cluster.values()])
        ci = np.quantile(
            np.random.default_rng(42).choice(means, (4000, len(means))).mean(1),
            [0.025, 0.975],
        )
        summary.append(
            dict(
                method=method,
                concept=concept,
                n=len(items),
                clip_score=float(score.mean()),
                delta=float(diff.mean()),
                ci_low=ci[0],
                ci_high=ci[1],
                paired_image_cos=float(sim.mean()),
            )
        )
    for name, data in [("scores", summary), ("per_image", details)]:
        with (root / f"{name}.tsv").open("w") as stream:
            w = csv.DictWriter(stream, fieldnames=list(data[0]), delimiter="\t")
            w.writeheader()
            w.writerows(data)
    methods = list(dict.fromkeys(r["method"] for r in rows))
    panel = Image.new("RGB", (140 * 5, 140 * len(methods)), "white")
    draw = ImageDraw.Draw(panel)
    for j, m in enumerate(methods):
        draw.text((5, j * 140 + 60), m, fill="black")
        for c, concept in enumerate(("snoopy", "mickey")):
            for i, row in enumerate(groups[m, concept][:2]):
                with Image.open(root / row["path"]) as im:
                    panel.paste(
                        im.convert("RGB").resize((140, 140)),
                        ((1 + 2 * c + i) * 140, j * 140),
                    )
    panel.save(root / "paired.jpg", quality=90)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+", type=Path)
    for root in p.parse_args().dirs:
        evaluate(root)
