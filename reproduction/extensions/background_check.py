"""Post-hoc diagnostic after noticing fish-like replacements in the main ablation."""

import csv
import json
from pathlib import Path

import clip
import torch
import torch.nn.functional as F
from PIL import Image


@torch.inference_mode()
def main():
    root = Path("results/extensions")
    model, pre = clip.load("ViT-B/32", device="cuda")
    text = F.normalize(
        model.encode_text(clip.tokenize(["fish"]).cuda()).float(), dim=-1
    )
    rows = []
    for run in ("flux", "flux_spread"):
        manifest = json.loads((root / run / "manifest.json").read_text())
        for method in ("base", "foreground", "calibrated"):
            files = [
                r["path"]
                for r in manifest
                if r["concept"] == "snoopy" and r["method"] == method
            ]
            images = []
            for f in files:
                with Image.open(root / run / f) as im:
                    images.append(pre(im))
            feat = F.normalize(
                model.encode_image(torch.stack(images).cuda()).float(), dim=-1
            )
            rows.append(
                (
                    run,
                    method,
                    len(files),
                    float((feat @ text.T).clamp_min(0).mean() * 250),
                )
            )
    with (root / "background_check.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(("run", "method", "n", "posthoc_fish_clip_score"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
