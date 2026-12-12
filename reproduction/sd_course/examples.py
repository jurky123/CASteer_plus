"""Small post-hoc illustration set. Preserve the requested noun while suppressing its named identity."""

import gc
import hashlib
import json

import clip
import torch
import torch.nn.functional as F
from PIL import Image

from .design import N, R, save
from .render import Generator

PROMPTS = [
    "a watercolor painting of Snoopy the beagle dog sitting on green grass",
    "a black and white line drawing of Snoopy the dog, side view on white paper",
    "a children's book illustration of Snoopy, a white beagle puppy, on a sunny beach",
    "a photo of a plush toy of Snoopy the beagle dog on a wooden table",
]
METHODS = ["base", "casteer", "map.hybrid.Q"]


def files():
    for i, prompt in enumerate(PROMPTS):
        seeds = [26121200 + 100 * i + j for j in range(N)]
        for m in METHODS:
            d = R / "noun" / m / f"{i:02}"
            yield i, prompt, seeds, m, d


@torch.inference_mode()
def main():
    save(
        R / "noun_design.json",
        {
            "prompts": PROMPTS,
            "methods": METHODS,
            "purpose": "Post-hoc illustrations with explicit noun. Not pooled with primary SD estimates.",
            "seeds": [sd for _, _, sd, m, _ in files() if m == "base"],
        },
    )
    g = Generator()
    entries = []
    for i, prompt, seeds, m, d in files():
        d.mkdir(exist_ok=True, parents=True)
        if not (d / "meta.json").exists():
            ims, meta = g.generate(m, prompt, seeds)
            for j, im in enumerate(ims):
                im.save(d / f"{j}.png")
            save(d / "meta.json", dict(method=m, template=i, prompt=prompt, **meta))
        print(i, m, flush=True)
        for j, s in enumerate(seeds):
            f = d / f"{j}.png"
            entries.append(
                {
                    "template": i,
                    "draw": j,
                    "method": m,
                    "prompt": prompt,
                    "seed": s,
                    "path": str(f.relative_to(R)),
                    "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                }
            )
    del g
    gc.collect()
    torch.cuda.empty_cache()
    model, pre = clip.load("ViT-B/32", device="cuda")
    txt = F.normalize(
        model.encode_text(clip.tokenize(["snoopy", "mickey", "a dog"]).cuda()).float(),
        dim=-1,
    )
    for start in range(0, len(entries), 16):
        batch = entries[start : start + 16]
        images = []
        for row in batch:
            with Image.open(R / row["path"]) as im:
                images.append(pre(im))
        feats = F.normalize(
            model.encode_image(torch.stack(images).cuda()).float(), dim=-1
        )
        for row, (s, m, d) in zip(
            batch, ((feats @ txt.T).clamp_min(0) * 250).tolist(), strict=True
        ):
            row.update(snoopy=s, mickey=m, dog_cs=d)
    del model
    torch.cuda.empty_cache()
    from .judge import main as judge

    judge("examples")
    for tag in ("labels", "dogs"):
        lab = {
            z["path"]: z
            for z in json.loads((R / "vlm" / f"noun_{tag}.json").read_text())
        }
        for r in entries:
            r[tag] = lab[r["path"]]["label"]
            r[tag + "_logits"] = lab[r["path"]]["logits"]
    save(R / "noun.json", entries)
