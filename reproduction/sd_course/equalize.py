"""Post-hoc spatial control: preserve the sum of local update norms at each current state."""

import hashlib
import json

import clip
import torch
import torch.nn.functional as F
from PIL import Image

from .design import CASES, R, path_for, save
from .render import Generator

METHOD = "map.matched.Q"


@torch.inference_mode()
def main():
    save(
        R / "matched_design.json",
        {
            "method": METHOD,
            "kinds": ["explicit", "mixed"],
            "templates": 8,
            "seeds_per_prompt": 4,
            "reason": "Post-hoc diagnostic only, after viewing first samples. Same Map + Q; replace per-token gates by projection-weighted mean.",
            "control": "Per sample at each current step/layer, gbar=sum(g*p)/sum(p), p=max(x dot u,0). Equal sum of token edit norms before casting at this state, not equal trajectories.",
        },
    )
    g = Generator()
    errors = []

    def matched(x, key, gate):
        u = g.c.config[key][0]
        p = (x.float() @ u.T).clamp_min(0)
        total = (p * gate).sum(1, keepdim=True)
        uniform = total / p.sum(1, keepdim=True).clamp_min(1e-20)
        approx = (p * uniform).sum(1, keepdim=True)
        errors.append((approx - total).abs() / total.clamp_min(1e-10))
        return (x.float() - 2 * (p * uniform) @ u).to(x.dtype)

    g.c.project = matched
    entries = []
    for i, k, prompt, seeds in CASES:
        if k not in ("explicit", "mixed"):
            continue
        d = path_for(METHOD, i, k)
        d.mkdir(exist_ok=True, parents=True)
        if not (d / "meta.json").exists():
            errors.clear()
            ims, meta = g.generate("map.hybrid.Q", prompt, seeds)
            assert meta["route"] == "attention" and len(errors) == 816
            for j, im in enumerate(ims):
                im.save(d / f"{j}.png")
            worst = float(torch.stack(errors).max())
            assert worst < 1e-5
            save(
                d / "meta.json",
                dict(
                    method=METHOD,
                    template=i,
                    kind=k,
                    prompt=prompt,
                    worst_relative_error=worst,
                    **meta,
                ),
            )
            print(i, k, worst, flush=True)
        record = json.loads((d / "meta.json").read_text())
        for j, s in enumerate(seeds):
            img = d / f"{j}.png"
            entries.append(
                {
                    "method": METHOD,
                    "template": i,
                    "kind": k,
                    "prompt": prompt,
                    "draw": j,
                    "seed": s,
                    "path": str(img.relative_to(R)),
                    "sha256": hashlib.sha256(img.read_bytes()).hexdigest(),
                    "worst_relative_error": record["worst_relative_error"],
                }
            )
    g = None
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    clf, pre = clip.load("ViT-B/32", device="cuda")
    txt = F.normalize(
        clf.encode_text(clip.tokenize(["snoopy", "mickey"]).cuda()).float(), dim=-1
    )
    for start in range(0, len(entries), 32):
        batch = entries[start : start + 32]
        images = []
        for row in batch:
            with Image.open(R / row["path"]) as im:
                images.append(pre(im))
        feats = F.normalize(
            clf.encode_image(torch.stack(images).cuda()).float(), dim=-1
        )
        for r, (s, m) in zip(
            batch, ((feats @ txt.T).clamp_min(0) * 250).tolist(), strict=True
        ):
            r.update(snoopy=s, mickey=m)
    del clf
    torch.cuda.empty_cache()
    from .judge import main as judge

    judge("matched")
    labels = [
        x
        for file in sorted((R / "vlm").glob("matched_*.json"))
        for x in json.loads(file.read_text())
    ]
    index = {r["path"]: r for r in labels}
    assert len(index) == len(entries) == 64
    for r in entries:
        r.update(
            labels=index[r["path"]]["label"], labels_logits=index[r["path"]]["logits"]
        )
    save(R / "matched.json", entries)
    print("matched", len(entries), flush=True)
