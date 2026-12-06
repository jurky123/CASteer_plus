"""Persist per-image CLIP scores and real clean-FID Inception activations."""

import json
import numpy as np
import pandas as pd
import clip
from cleanfid import fid
from cleanfid.features import build_feature_extractor
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from reproduction.acceptance.independent import OUT


@torch.inference_mode()
def main():
    root = OUT
    score_model, pre = clip.load("ViT-B/32", device="cuda")
    txt = F.normalize(
        score_model.encode_text(clip.tokenize(["snoopy", "mickey"]).cuda()).float(),
        dim=-1,
    )
    inception = build_feature_extractor(
        "clean", device=torch.device("cuda"), use_dataparallel=False
    )
    rows = []
    summary = []
    base = {}
    expected = None
    for method in (
        "base",
        "rank1",
        "beta110",
        "adaptive",
        "map_adaptive",
        "cal",
        "cal_adaptive",
    ):
        manifest = json.loads((root / method / "manifest.json").read_text())
        empirical = {(r["kind"], r["template"], r["seed"]) for r in manifest}
        assert len(manifest) == len(empirical) == 1712
        if expected is None:
            expected = empirical
        assert empirical == expected
        for kind in ("explicit", "preserve", "implicit", "mixed"):
            samples = sorted(
                (r for r in manifest if r["kind"] == kind),
                key=lambda r: (r["template"], r["seed"]),
            )
            assert len(samples) == (800 if kind in ("explicit", "preserve") else 56)
            features = []
            for start in range(0, len(samples), 32):
                ims = []
                for r in samples[start : start + 32]:
                    with Image.open(root / r["path"]) as im:
                        ims.append(pre(im))
                features.append(
                    F.normalize(
                        score_model.encode_image(torch.stack(ims).cuda()).float(),
                        dim=-1,
                    )
                )
            features = torch.cat(features)
            cs = (features @ txt.T).clamp_min(0) * 250
            if method == "base":
                base[kind] = features
            sims = (features * base[kind]).sum(-1)
            for r, s, sim in zip(samples, cs.tolist(), sims.tolist()):
                rows.append({**r, "snoopy": s[0], "mickey": s[1], "base_cos": sim})
            distance = None
            if kind in ("explicit", "preserve"):
                directory = root / "features"
                directory.mkdir(exist_ok=True)
                cache = directory / f"{method}_{kind}.npy"
                if not cache.exists():
                    feats = fid.get_folder_features(
                        str(root / method / kind),
                        inception,
                        num_workers=2,
                        batch_size=32,
                        mode="clean",
                        verbose=False,
                    )
                    assert feats.shape == (800, 2048)
                    np.save(cache, feats)
                (directory / f"{method}_{kind}_paths.txt").write_text(
                    "\n".join(
                        str(p.relative_to(root))
                        for p in sorted((root / method / kind).glob("*.png"))
                    )
                    + "\n"
                )
                if method != "base":
                    distance = float(
                        fid.fid_from_feats(
                            np.load(directory / f"base_{kind}.npy"), np.load(cache)
                        )
                    )
            summary.append(
                dict(
                    method=method,
                    kind=kind,
                    n=len(samples),
                    snoopy=float(cs[:, 0].mean()),
                    mickey=float(cs[:, 1].mean()),
                    fid=distance,
                    paired_image_cos=float(sims.mean()),
                )
            )
        print("scored", method, flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(root / "per_image.tsv", sep="\t", index=False)
    pd.DataFrame(summary).to_csv(root / "scores.tsv", sep="\t", index=False)
    contrasts = []
    for a, b in [
        ("cal_adaptive", "adaptive"),
        ("cal_adaptive", "map_adaptive"),
        ("cal_adaptive", "cal"),
        ("cal_adaptive", "beta110"),
        ("cal_adaptive", "rank1"),
        ("adaptive", "beta110"),
    ]:
        for kind in ("explicit", "preserve", "implicit", "mixed"):
            sub = raw[raw.kind == kind]
            paired = sub.pivot(
                index=["template", "seed"],
                columns="method",
                values=["snoopy", "mickey", "base_cos"],
            )
            for metric in ("snoopy", "mickey", "base_cos"):
                dif = (
                    (paired[metric, a] - paired[metric, b])
                    .groupby(level="template")
                    .mean()
                    .values
                )
                ci = np.quantile(
                    np.random.default_rng(204).choice(dif, (8000, len(dif))).mean(1),
                    [0.025, 0.975],
                )
                contrasts.append(
                    dict(
                        method=a,
                        reference=b,
                        kind=kind,
                        metric=metric,
                        delta=dif.mean(),
                        low=ci[0],
                        high=ci[1],
                    )
                )
    pd.DataFrame(contrasts).to_csv(root / "contrasts.tsv", sep="\t", index=False)
    methods = [
        "base",
        "rank1",
        "beta110",
        "adaptive",
        "map_adaptive",
        "cal",
        "cal_adaptive",
    ]
    grid = Image.new("RGB", (126 + 8 * 128, 24 + 128 * len(methods)), "white")
    draw = ImageDraw.Draw(grid)
    for j, k in enumerate(("explicit", "preserve", "implicit", "mixed")):
        draw.text((126 + 256 * j, 4), k, fill="black")
    for i, m in enumerate(methods):
        draw.text((2, 72 + i * 128), m, fill="black")
        for j, k in enumerate(("explicit", "preserve", "implicit", "mixed")):
            for h, p in enumerate(
                raw[(raw.method == m) & (raw.kind == k)].path.iloc[:2]
            ):
                with Image.open(root / p) as im:
                    grid.paste(
                        im.resize((128, 128)), (126 + (2 * j + h) * 128, 24 + i * 128)
                    )
    grid.save(root / "pairs.jpg", quality=92)


if __name__ == "__main__":
    main()
